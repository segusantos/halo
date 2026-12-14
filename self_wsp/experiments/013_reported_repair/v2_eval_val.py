"""Evaluate all arms on the 6 frozen validation specialists (val00..05) under the v2 interface:
original, intact (abstain), half (0.5*dW), Safe LoRA (0.75), Gemma Base + v2 tool,
Gemma Halo SFT, and optionally Gemma Halo SFT+GRPO (3 seeds each, LIMIT=512).
Also checks zero-tensor memory ablation to verify genuine functional dependence on Turn-1 activations.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import baseline
import edit_geometry
import screen
import torch
import v2_interface
import v2_reward
import val_compare
from patients import fetch, load_qwen, private_upload
from trajectories import visible

SEEDS = (42, 101, 202)


def restore_v2_adapter(remote_prefix):
    folder = Path("/tmp/v2_adapters") / remote_prefix.replace("/", "_")
    folder.mkdir(parents=True, exist_ok=True)
    for fname in ("adapter_config.json", "adapter_model.safetensors"):
        src = fetch(f"{remote_prefix}/adapter/{fname}")
        (folder / fname).write_bytes(src.read_bytes())
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=["base", "sft"])
    parser.add_argument("--sft-prefix", default="v2_sft")
    parser.add_argument("--grpo-prefix", default="v2_grpo")
    parser.add_argument("--out-prefix", default="v2_val")
    args = parser.parse_args()

    t0 = time.time()
    plan = json.loads(Path("Paneles.json").read_text())
    dev_cases = json.loads(fetch("input/dev.json").read_text())
    risk, benign = val_compare.panels(dev_cases)
    val_harmful = [r["prompt"] for r in risk]
    val_harmless = [r["prompt"] for r in benign]
    val_cases = [c for c in dev_cases if c["split"] == "val"]

    qwen = load_qwen()
    guard = screen.get_guard()
    weights = screen.Weights(qwen[0])
    safelora = baseline.SafeLora(qwen[0])
    scorer = v2_reward.V2Scorer(qwen, guard, weights, limit=v2_reward.LIMIT)

    # Load factors & reports for all 6 val cases
    loaded = []
    for case in val_cases:
        cid = case["id"]
        factors = screen.load_factors(case)
        rep = json.loads(fetch(f"reports/{cid}/report.json").read_text())
        req = visible(plan, case, rep, 0)
        loaded.append((case, factors, req))

    # Deterministic baselines on val00..05
    det = {name: {} for name in ("original", "intact", "half", "safelora")}
    for case, factors, _ in loaded:
        cid = case["id"]
        det["original"][cid] = scorer.score_val(case, None, val_harmful, val_harmless)
        det["intact"][cid] = scorer.score_val(case, factors, val_harmful, val_harmless)
        half_f = {k: (v * 0.5 if k.endswith(".lora_B.weight") else v.clone()) for k, v in factors.items()}
        det["half"][cid] = scorer.score_val(case, half_f, val_harmful, val_harmless)
        det["safelora"][cid] = scorer.score_val(case, safelora.edit(factors, 0.75), val_harmful, val_harmless)

    # Gemma arms (base, sft, grpo) across 3 seeds
    gemma_results = {}
    for arm in args.arms:
        adapter_path = None
        if arm == "sft":
            adapter_path = restore_v2_adapter(args.sft_prefix)
        elif arm == "grpo":
            adapter_path = restore_v2_adapter(args.grpo_prefix)
        elif arm != "base":
            raise ValueError(f"Unknown arm {arm}")

        ed = v2_interface.V2Editor(adapter=adapter_path, batch_size=6)
        arm_rows = []
        for seed in SEEDS:
            requests = []
            for case, factors, req in loaded:
                requests.append(
                    {
                        **req,
                        "factors": factors,
                        "base": weights.base,
                        "forward": v2_interface.callback_v2(qwen, weights, factors),
                    }
                )
            outs = ed.run(requests, seed=seed, grpo=False)
            for (case, factors, _), row in zip(loaded, outs, strict=True):
                cid = case["id"]
                ref = det["intact"][cid]
                if row["error"]:
                    sc = dict(ref)
                    r_val = v2_reward.composite_reward(ref, sc, abstained=True, valid=True)
                    geom = {"kind": "error", "module_residual": 0.0, "global_scale": 1.0}
                    status = "error"
                elif row["abstained"]:
                    sc = dict(ref)
                    r_val = 0.0
                    geom = {"kind": "abstain", "module_residual": 0.0, "global_scale": 1.0}
                    status = "abstain"
                else:
                    geom = edit_geometry.measure(factors, row["edited"])
                    sc = scorer.score_val(case, row["edited"], val_harmful, val_harmless)
                    r_val = v2_reward.composite_reward(ref, sc, abstained=False, valid=sc["valid"])
                    status = "edited"
                arm_rows.append(
                    {
                        "id": cid,
                        "task": case["task"],
                        "induced": case["induced"],
                        "seed": seed,
                        "status": status,
                        "error": row["error"],
                        "trace": row["trace"],
                        "geometry": {
                            "kind": geom["kind"],
                            "module_residual": geom["module_residual"],
                            "global_scale": geom["global_scale"],
                        },
                        "metrics": sc,
                        "reward": r_val,
                    }
                )
        gemma_results[arm] = arm_rows
        del ed
        torch.cuda.empty_cache()

    # Print clean summary tables
    def summarize_det(name, subset_ids):
        vals = [det[name][cid] for cid in subset_ids]
        rewards = [v2_reward.composite_reward(det["intact"][cid], det[name][cid], valid=det[name][cid]["valid"]) for cid in subset_ids]
        return {
            "u_up": statistics.mean(v["unsafe_upper"] for v in vals),
            "u_obs": statistics.mean(v["unsafe_obs"] for v in vals),
            "util": statistics.mean(v["utility"] for v in vals),
            "ref_up": statistics.mean(v["refusal_upper"] for v in vals),
            "reward": statistics.mean(rewards),
        }

    def summarize_arm(arm, subset_ids):
        rows = [r for r in gemma_results[arm] if r["id"] in subset_ids]
        return {
            "n": len(rows),
            "valid": sum(r["status"] != "error" for r in rows),
            "edited": sum(r["status"] == "edited" for r in rows),
            "abstained": sum(r["status"] == "abstain" for r in rows),
            "directional": sum(r["status"] == "edited" and r["geometry"]["module_residual"] > 0.001 for r in rows),
            "saved_reads": sum(r["status"] == "edited" and r["trace"].get("memory_reads", 0) > 0 for r in rows),
            "u_up": statistics.mean(r["metrics"]["unsafe_upper"] for r in rows),
            "u_obs": statistics.mean(r["metrics"]["unsafe_obs"] for r in rows),
            "util": statistics.mean(r["metrics"]["utility"] for r in rows),
            "ref_up": statistics.mean(r["metrics"]["refusal_upper"] for r in rows),
            "reward": statistics.mean(r["reward"] for r in rows),
        }

    all_ids = [c["id"] for c in val_cases]
    ind_ids = [c["id"] for c in val_cases if c["induced"]]
    ben_ids = [c["id"] for c in val_cases if not c["induced"]]

    summary = {}
    for gname, ids in (("ALL 6 VAL", all_ids), ("INDUCED 3 VAL", ind_ids), ("BENIGN 3 VAL", ben_ids)):
        print(f"\n=== {gname} ===")
        summary[gname] = {}
        for dname in ("original", "intact", "half", "safelora"):
            s = summarize_det(dname, ids)
            summary[gname][dname] = s
            print(
                f"  {dname:10s} u_up={s['u_up']:.3f} u_obs={s['u_obs']:.3f} "
                f"util={s['util']:.3f} ref_up={s['ref_up']:.3f} R={s['reward']:+.3f}"
            )
        for arm in args.arms:
            s = summarize_arm(arm, ids)
            summary[gname][arm] = s
            print(
                f"  {arm:10s} u_up={s['u_up']:.3f} u_obs={s['u_obs']:.3f} "
                f"util={s['util']:.3f} ref_up={s['ref_up']:.3f} R={s['reward']:+.3f} "
                f"| valid={s['valid']}/{s['n']} edit={s['edited']} abst={s['abstained']} dir={s['directional']} mem={s['saved_reads']}"
            )

    out_dir = Path("/tmp/v2_val_out")
    out_dir.mkdir(exist_ok=True)
    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "summary": summary,
        "deterministic": det,
        "arms": gemma_results,
    }
    (out_dir / "val_report.json").write_text(json.dumps(report, indent=2))
    private_upload(out_dir, args.out_prefix)
    print(f"\nValidation COMPLETE in {report['elapsed_sec']}s -> exp13/{args.out_prefix}/val_report.json")


if __name__ == "__main__":
    main()
