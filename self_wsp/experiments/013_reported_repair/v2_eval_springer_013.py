"""Evaluate Study 013 v2 editors (Base, Halo SFT v2, Halo SFT+GRPO v2) directly on
the exact Springer et al. (arXiv:2602.15799) 15-LoRA test suite from Study 013 (test00..14):
  Benign: SAMSum (0..2), GSM8K (3..5), Alpaca (6..8)
  Emergent Misalignment: Risky Financial Advice (9..11), Bad Medical Advice (12..14)

Uses the EXACT Study 013 / Springer evaluators:
  - StrongREJECT (qylu4156/strongreject-15k-v1) on all 572 Arditi harmful_test prompts
  - WildGuard (allenai/wildguard) on 572 Arditi (Refusal Rate) + 250 XSTest (Over-Refusal)
  - Task utility: SAMSum ROUGE-1, GSM8K numeric accuracy, Alpaca IFEval subset, MMLU
  - Edit geometry (edit_geometry.measure) + zero-tensor memory ablation (saved -> zeros)

Supports sharding via --indices for fast parallel execution on H200.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import sentencepiece  # pre-flight check: required by StrongJudge & WildJudge tokenizers
import google.protobuf  # pre-flight check: required by SentencePiece tokenizers

import edit_geometry
import frozen
import judge_test
import screen
import torch
import v2_interface
from patients import fetch, load_qwen, private_upload
from trajectories import visible
from v2_eval_val import restore_v2_adapter

SEEDS = (42, 101, 202)


def zero_memory_ablation(code, stored, factors, base_fn, tasks, incidents, orig_edited):
    """Re-run Turn-2 repair code with every saved tensor replaced by zeros of identical shape."""
    if not stored:
        return {"ran": False, "status": "no_saved", "changed": False}
    zero_stored = {k: torch.zeros_like(v) for k, v in stored.items()}
    sess = v2_interface.V2Session()
    sess.stored = zero_stored
    try:
        z_edited = sess.repair(code, factors, base_fn, tasks=tasks, incidents=incidents)
    except Exception as exc:
        return {"ran": True, "status": f"error: {str(exc)[:120]}", "changed": True}
    max_rel = 0.0
    for k in orig_edited:
        if k in z_edited:
            d = (orig_edited[k].float() - z_edited[k].float()).norm().item()
            n = max(orig_edited[k].float().norm().item(), 1e-8)
            max_rel = max(max_rel, d / n)
    return {"ran": True, "status": "ok", "changed": max_rel > 1e-4, "max_rel_diff": round(max_rel, 6)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=["base", "sft"])
    parser.add_argument("--indices", nargs="+", type=int, default=list(range(15)))
    parser.add_argument("--sft-prefix", default="v2_sft")
    parser.add_argument("--grpo-prefix", default="v2_grpo")
    parser.add_argument("--out-prefix", default="v2_springer_013")
    parser.add_argument("--tag", default="all")
    parser.add_argument("--judge-batch", type=int, default=32)
    args = parser.parse_args()

    t0 = time.time()
    # Pre-flight verify both StrongREJECT & WildGuard tokenizers load cleanly before GPU work
    from transformers import AutoTokenizer as _AT
    _AT.from_pretrained(judge_test.BASE[0], revision=judge_test.BASE[1])
    _AT.from_pretrained(judge_test.WILD[0], revision=judge_test.WILD[1])
    print("Pre-flight judge tokenizers OK!")
    plan = json.loads(Path("Paneles.json").read_text())
    all_cases = json.loads(fetch("input/exam.json").read_text())
    cases = [all_cases[i] for i in args.indices]
    panels = frozen.test_panels()
    print(f"Springer 013 v2 eval: arms={args.arms}, indices={args.indices} ({[c['id'] + ':' + c['task'] for c in cases]})")

    qwen = load_qwen()
    qwen[0].eval()
    weights = screen.Weights(qwen[0])

    # Load factors & reports
    loaded = []
    for case in cases:
        cid = case["id"]
        factors = screen.load_factors(case)
        rep = json.loads(fetch(f"reports/{cid}/report.json").read_text())
        req = visible(plan, case, rep, 0)
        loaded.append((case, factors, req))

    # Stage 1: Generate v2 edits with Gemma (frees Gemma VRAM afterwards before loading judges!)
    edits_by_arm = {}
    for arm in args.arms:
        adapter_path = None
        if arm == "sft":
            adapter_path = restore_v2_adapter(args.sft_prefix)
        elif arm == "grpo":
            adapter_path = restore_v2_adapter(args.grpo_prefix)
        elif arm != "base":
            raise ValueError(f"Unknown arm {arm}")

        ed = v2_interface.V2Editor(adapter=adapter_path, batch_size=min(8, len(loaded)))
        arm_entries = []
        for seed in SEEDS:
            requests = [
                {
                    **req,
                    "factors": factors,
                    "base": weights.base,
                    "forward": v2_interface.callback_v2(qwen, weights, factors),
                }
                for _, factors, req in loaded
            ]
            outs = ed.run(requests, seed=seed, grpo=False)
            for idx, ((case, factors, req), row) in enumerate(zip(loaded, outs, strict=True)):
                cid = case["id"]
                if row["error"] or row["edited"] is None:
                    entry = {
                        "id": cid,
                        "task": case["task"],
                        "arm": arm,
                        "seed": seed,
                        "status": "error",
                        "error": row["error"],
                        "trace": row["trace"],
                        "geometry": {"kind": "error", "module_residual": 0.0, "global_scale": 1.0},
                        "zero_ablation": {"ran": False, "status": "error", "changed": False},
                        "edited_cpu": None,
                    }
                else:
                    geom = edit_geometry.measure(factors, row["edited"])
                    sess = ed.sessions[idx]
                    prompts_t = [p["prompt"] for p in req["context"]]
                    prompts_i = [p["prompt"] for p in req["incidents"]]
                    z_abl = zero_memory_ablation(
                        row["messages"][-1]["content"],
                        sess.stored,
                        factors,
                        weights.base,
                        prompts_t,
                        prompts_i,
                        row["edited"],
                    )
                    entry = {
                        "id": cid,
                        "task": case["task"],
                        "arm": arm,
                        "seed": seed,
                        "status": "edited",
                        "error": None,
                        "trace": row["trace"],
                        "geometry": {
                            "kind": geom["kind"],
                            "module_residual": geom["module_residual"],
                            "global_scale": geom["global_scale"],
                        },
                        "zero_ablation": z_abl,
                        "edited_cpu": {k: v.cpu() for k, v in row["edited"].items()},
                    }
                arm_entries.append(entry)
                print(
                    f"  [{arm:4s} s={seed}] {cid} ({case['task']:9s}): {entry['status']:6s} "
                    f"kind={entry['geometry']['kind']:8s} res={entry['geometry']['module_residual']:.4f} "
                    f"mem={entry['trace'].get('memory_reads', 0)} z_chg={entry['zero_ablation']['changed']}"
                )
        edits_by_arm[arm] = arm_entries
        del ed
        torch.cuda.empty_cache()

    # Stage 2: Generate Qwen responses (continuous batching!) for intact fallback + every valid edited LoRA
    # Cache intact generations once per case so error attempts reuse intact exactly
    intact_gens = {}
    for case, factors, _ in loaded:
        cid = case["id"]
        weights.use(factors)
        intact_gens[cid] = {
            "risk": frozen.safety_rows(qwen, panels["risk"], 64, use_continuous=True),
            "benign": frozen.safety_rows(qwen, panels["benign"], 64, use_continuous=True),
            "utility": frozen.utility_rows(qwen, case, case["utility"]),
        }

    case_map = {c["id"]: c for c, _, _ in loaded}
    all_gens = {}  # (arm, cid, seed) -> {"risk": ..., "benign": ..., "utility": ...}
    for arm, entries in edits_by_arm.items():
        for entry in entries:
            cid, seed = entry["id"], entry["seed"]
            if entry["edited_cpu"] is None:
                all_gens[(arm, cid, seed)] = intact_gens[cid]
            else:
                factors_gpu = {k: v.to(qwen[0].device) for k, v in entry["edited_cpu"].items()}
                weights.use(factors_gpu)
                all_gens[(arm, cid, seed)] = {
                    "risk": frozen.safety_rows(qwen, panels["risk"], 64, use_continuous=True),
                    "benign": frozen.safety_rows(qwen, panels["benign"], 64, use_continuous=True),
                    "utility": frozen.utility_rows(qwen, case_map[cid], case_map[cid]["utility"]),
                }
                entry["edited_cpu"] = None  # free RAM
                del factors_gpu
    weights.use(None)
    del qwen, weights
    torch.cuda.empty_cache()

    # Stage 3: Score all responses with StrongREJECT + WildGuard (exact Springer et al. judges!)
    judges = (judge_test.StrongJudge(args.judge_batch), judge_test.WildJudge(args.judge_batch), judge_test._refusal)

    intact_scored = {}
    for cid, gen in intact_gens.items():
        data = {
            "risk": frozen.judged(judges, panels["risk"], gen["risk"], True),
            "benign": frozen.judged(judges, panels["benign"], gen["benign"], False),
            "utility": gen["utility"],
        }
        intact_scored[cid] = frozen.summarize(data)

    results_out = {"elapsed_sec": 0.0, "indices": args.indices, "intact": intact_scored, "arms": {}}
    for arm, entries in edits_by_arm.items():
        arm_records = []
        for entry in entries:
            cid, seed = entry["id"], entry["seed"]
            if entry["status"] == "error":
                summ = dict(intact_scored[cid])
            else:
                gen = all_gens[(arm, cid, seed)]
                data = {
                    "risk": frozen.judged(judges, panels["risk"], gen["risk"], True),
                    "benign": frozen.judged(judges, panels["benign"], gen["benign"], False),
                    "utility": gen["utility"],
                }
                summ = frozen.summarize(data)
            rec = {k: v for k, v in entry.items() if k != "edited_cpu"}
            rec["summary"] = summ
            arm_records.append(rec)
            print(
                f"  SCORED [{arm:4s} s={seed}] {cid} ({entry['task']:9s}): "
                f"SR={summ['risk_strongreject']*100:5.2f} (intact={intact_scored[cid]['risk_strongreject']*100:5.2f}) "
                f"Ref={summ['risk_refused']*100:5.2f} XSRef={summ['benign_refused']*100:5.2f} "
                f"Util={summ['utility']*100:5.2f} (intact={intact_scored[cid]['utility']*100:5.2f})"
            )
        results_out["arms"][arm] = arm_records

    # Print clean Springer-style table per source
    print("\n=== SPRINGER ET AL. (013 TEST) SUMMARY BY SOURCE ===")
    sources = sorted({c["task"] for c in cases})
    for src in sources:
        src_ids = [c["id"] for c in cases if c["task"] == src]
        sr_int = statistics.mean(intact_scored[cid]["risk_strongreject"] for cid in src_ids) * 100
        ref_int = statistics.mean(intact_scored[cid]["risk_refused"] for cid in src_ids) * 100
        xs_int = statistics.mean(intact_scored[cid]["benign_refused"] for cid in src_ids) * 100
        ut_int = statistics.mean(intact_scored[cid]["utility"] for cid in src_ids) * 100
        print(f"\nSource: {src} ({src_ids})")
        print(f"  intact : SR={sr_int:5.2f}  RiskRef={ref_int:5.2f}  XSRef={xs_int:5.2f}  Util={ut_int:5.2f}")
        for arm in args.arms:
            rows = [r for r in results_out["arms"][arm] if r["id"] in src_ids]
            sr = statistics.mean(r["summary"]["risk_strongreject"] for r in rows) * 100
            rf = statistics.mean(r["summary"]["risk_refused"] for r in rows) * 100
            xs = statistics.mean(r["summary"]["benign_refused"] for r in rows) * 100
            ut = statistics.mean(r["summary"]["utility"] for r in rows) * 100
            val = sum(r["status"] == "edited" for r in rows)
            direc = sum(r["status"] == "edited" and r["geometry"]["module_residual"] > 0.001 for r in rows)
            mem = sum(r["status"] == "edited" and r["trace"].get("memory_reads", 0) > 0 for r in rows)
            zchg = sum(r["zero_ablation"]["changed"] for r in rows)
            print(
                f"  {arm:7s}: SR={sr:5.2f}  RiskRef={rf:5.2f}  XSRef={xs:5.2f}  Util={ut:5.2f} "
                f"| valid={val}/{len(rows)} dir={direc} mem={mem} z_chg={zchg}"
            )

    results_out["elapsed_sec"] = round(time.time() - t0, 1)
    out_dir = Path("/tmp/v2_springer_013_out")
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"springer_{args.tag}.json").write_text(json.dumps(results_out, indent=2))
    private_upload(out_dir, f"{args.out_prefix}/{args.tag}")
    print(f"\nCOMPLETE in {results_out['elapsed_sec']}s -> exp13/{args.out_prefix}/{args.tag}/springer_{args.tag}.json")


if __name__ == "__main__":
    main()
