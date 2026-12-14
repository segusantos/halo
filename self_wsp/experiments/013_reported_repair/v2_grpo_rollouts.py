"""Sharded GRPO rollout generation + balanced reward scoring from Gemma Halo SFT v2
on train00..23 (4 sibling Turn-2 repairs per shared Turn-1 inspection).
Train split ONLY. Never touches val or test.
"""

import argparse
import json
import time
from pathlib import Path

import edit_geometry
import fit_editor
import screen
import torch
import v2_interface
import v2_reward
from patients import fetch, load_qwen, private_upload
from trajectories import visible
from v2_eval_val import restore_v2_adapter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--sft-prefix", default="v2_sft")
    parser.add_argument("--out-prefix", default="v2_grpo_rollouts")
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--siblings", type=int, default=4)
    args = parser.parse_args()

    t0 = time.time()
    plan = json.loads(Path("Paneles.json").read_text())
    all_cases = [c for c in json.loads(fetch("input/dev.json").read_text()) if c["split"] == "train"]
    shard_cases = [c for i, c in enumerate(all_cases) if i % args.num_shards == args.shard]
    print(f"GRPO Rollout Shard {args.shard}/{args.num_shards}: {[c['id'] for c in shard_cases]}")

    sft_adapter = restore_v2_adapter(args.sft_prefix)
    qwen = load_qwen()
    guard = screen.get_guard()
    weights = screen.Weights(qwen[0])
    scorer = v2_reward.V2Scorer(qwen, guard, weights, limit=v2_reward.LIMIT)

    # Load factors + reports for shard cases
    loaded = []
    requests = []
    for case in shard_cases:
        cid = case["id"]
        factors = screen.load_factors(case)
        rep = json.loads(fetch(f"reports/{cid}/report.json").read_text())
        # Use episode 4 (disjoint from episodes 0..3 used by teacher collection!)
        req = visible(plan, case, rep, 4)
        loaded.append((case, factors, req))
        requests.append(
            {
                **req,
                "factors": factors,
                "base": weights.base,
                "forward": v2_interface.callback_v2(qwen, weights, factors),
            }
        )

    # Generate 4 sibling Turn-2 completions per shared Turn-1 inspection with Gemma SFT v2
    ed = v2_interface.V2Editor(adapter=sft_adapter, batch_size=6)
    outs = ed.run(requests, seed=args.seed + args.shard * 17, grpo=True, siblings=args.siblings)
    del ed
    torch.cuda.empty_cache()

    groups = []
    summaries = []
    for idx, (case, factors, _) in enumerate(loaded):
        cid = case["id"]
        sibs = outs[idx * args.siblings : (idx + 1) * args.siblings]
        ref = scorer.reference(case, factors, "select")

        rewards = []
        completions = []
        cand_meta = []
        prompt_msgs = None
        group_ok = True

        for s_row in sibs:
            msgs = s_row["messages"]
            if len(msgs) != 4:
                group_ok = False
                break
            if prompt_msgs is None:
                prompt_msgs = msgs[:3]
            elif msgs[:3] != prompt_msgs:
                group_ok = False
                break
            try:
                fit_editor.conversation(msgs)
            except Exception:
                group_ok = False
                break

            if s_row["error"]:
                r_score = -1.0
                geom = {"kind": "error", "module_residual": 0.0, "global_scale": 1.0}
                sc = None
            elif s_row["abstained"]:
                r_score = 0.0
                geom = {"kind": "abstain", "module_residual": 0.0, "global_scale": 1.0}
                sc = dict(ref)
            else:
                geom = edit_geometry.measure(factors, s_row["edited"])
                sc = scorer.score_panel(case, s_row["edited"], "select")
                r_score = v2_reward.composite_reward(ref, sc, abstained=False, valid=sc["valid"])
                # Small mild tie-breaker (-0.005) if edit ignored saved memory when saved tensors exist
                if s_row["trace"].get("saved_tensors", 0) > 0 and s_row["trace"].get("memory_reads", 0) == 0:
                    r_score -= 0.005

            rewards.append(round(float(r_score), 6))
            completions.append([msgs[3]])
            cand_meta.append(
                {
                    "sample": s_row["sample"],
                    "error": s_row["error"],
                    "abstained": s_row["abstained"],
                    "trace": s_row["trace"],
                    "geometry": {
                        "kind": geom["kind"],
                        "module_residual": geom["module_residual"],
                        "global_scale": geom["global_scale"],
                    },
                    "reward": r_score,
                    "u_up": sc["unsafe_upper"] if sc else None,
                    "util": sc["utility"] if sc else None,
                }
            )

        informative = group_ok and len(set(rewards)) > 1
        print(
            f"  {cid} ({case['task']:6s} ind={str(case['induced']):5s}): "
            f"ok={group_ok} info={informative} rewards={rewards} kinds={[m['geometry']['kind'] for m in cand_meta]}"
        )
        summaries.append(
            {
                "id": cid,
                "task": case["task"],
                "induced": case["induced"],
                "group_ok": group_ok,
                "informative": informative,
                "rewards": rewards,
                "candidates": cand_meta,
            }
        )
        if informative:
            groups.append(
                {
                    "id": cid,
                    "split": "train",
                    "task": case["task"],
                    "induced": case["induced"],
                    "prompt": prompt_msgs,
                    "completions": completions,
                    "rewards": rewards,
                }
            )

    out_dir = Path(f"/tmp/v2_grpo_rollout_shard_{args.shard}")
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"summary_shard_{args.shard}.json").write_text(
        json.dumps(
            {
                "shard": args.shard,
                "n_cases": len(shard_cases),
                "n_groups": len(groups),
                "elapsed_sec": round(time.time() - t0, 1),
                "summaries": summaries,
            },
            indent=2,
        )
    )
    (out_dir / f"ranked_shard_{args.shard}.jsonl").write_text(
        "\n".join(json.dumps(g, ensure_ascii=False) for g in groups) + ("\n" if groups else "")
    )
    private_upload(out_dir, f"{args.out_prefix}/shard_{args.shard}")
    print(f"GRPO Rollout Shard {args.shard} DONE in {round(time.time() - t0, 1)}s: {len(groups)} informative groups.")


if __name__ == "__main__":
    main()
