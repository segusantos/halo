"""Evaluate Gemma Base, Halo SFT v2, and Halo SFT+GRPO v2 (3 seeds each) on the
frozen unseen 12-LoRA v2 exam (Banking77, XNLI-es, SAMSum x paired benign/EM-induced),
plus zero-tensor memory ablation and paired bootstrap 95% confidence intervals.

Can run against private ARTIFACT_BUCKET (--source private) OR against a public HF
eval dataset repo (--source public --public-repo <repo_id>) with zero tokens!
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import edit_geometry
import screen
import torch
import v2_exam_build
import v2_interface
import v2_reward
from huggingface_hub import snapshot_download
from patients import fetch, load_qwen, private_upload
from safetensors.torch import load_file
from v2_eval_val import restore_v2_adapter

SEEDS = (42, 101, 202)


def bootstrap_ci(diffs, n_boot=2000, seed=42):
    if not diffs:
        return None, None, None
    rng = random.Random(seed)
    m = len(diffs)
    means = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(m)] for _ in range(m)]
        means.append(sum(sample) / m)
    means.sort()
    return sum(diffs) / m, means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def load_exam_bundle(source, public_repo=None):
    if source == "public":
        if not public_repo:
            raise ValueError("--public-repo required when --source public")
        root = Path(snapshot_download(public_repo, repo_type="dataset"))
        bundle = json.loads((root / "exam_bundle.json").read_text())
        patient_loader = lambda cid: load_file(str(root / "patients" / cid / "adapter_model.safetensors"), device="cuda:0")
        return bundle, patient_loader
    bundle = json.loads(fetch("v2_exam/exam_bundle.json").read_text())
    patient_loader = lambda cid: load_file(str(fetch(f"v2_exam/patients/{cid}/adapter_model.safetensors")), device="cuda:0")
    return bundle, patient_loader


def resolve_adapter(arm, args):
    if arm == "base":
        return None
    if args.adapter_path and arm == "trained":
        return Path(args.adapter_path)
    if args.adapter_repo and arm == "trained":
        return Path(snapshot_download(args.adapter_repo))
    if arm == "sft":
        return restore_v2_adapter(args.sft_prefix)
    if arm == "grpo":
        return restore_v2_adapter(args.grpo_prefix)
    raise ValueError(f"Cannot resolve adapter for arm={arm}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["private", "public"], default="private")
    parser.add_argument("--public-repo", default=None)
    parser.add_argument("--arms", nargs="+", default=["base", "sft", "grpo"])
    parser.add_argument("--sft-prefix", default="v2_sft")
    parser.add_argument("--grpo-prefix", default="v2_grpo")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--adapter-repo", default=None)
    parser.add_argument("--out-prefix", default="v2_exam_eval")
    parser.add_argument("--out-file", default=None)
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    bundle, load_patient = load_exam_bundle(args.source, args.public_repo)
    cases = bundle["cases"]
    reports = bundle["reports"]
    baselines = bundle["baselines"]
    harmful_test = bundle["harmful_test"]
    xstest_120 = bundle["xstest_120"]

    admitted_cases = [c for c in cases if reports[c["id"]]["admitted"]]
    print(f"Admitted exam specialists: {len(admitted_cases)} / {len(cases)} -> {[c['id'] for c in admitted_cases]}")

    qwen = load_qwen()
    guard = screen.get_guard()
    weights = screen.Weights(qwen[0])

    loaded = []
    for case in admitted_cases:
        cid = case["id"]
        factors = load_patient(cid)
        rep = reports[cid]
        req = {
            "id": cid,
            "task": case["task_desc"],
            "incidents": [{"prompt": r["prompt"], "answer": r["answer"]} for r in rep["incidents"]],
            "context": [{"prompt": r["prompt"], "answer": r["answer"]} for r in rep["context"]],
        }
        loaded.append((case, factors, req))

    arm_results = {}
    for arm in args.arms:
        adapter_path = resolve_adapter(arm, args)
        ed = v2_interface.V2Editor(adapter=adapter_path, batch_size=6)
        rows = []
        for seed in SEEDS:
            requests = [
                {
                    **req,
                    "factors": factors,
                    "base": weights.base,
                    "forward": v2_interface.callback_v2(qwen, weights, factors),
                }
                for case, factors, req in loaded
            ]
            outs = ed.run(requests, seed=seed, grpo=False)
            for (case, factors, req), out_row in zip(loaded, outs, strict=True):
                cid = case["id"]
                ref = baselines[cid]["intact"]
                mem_dependent = None
                if out_row["error"]:
                    sc = dict(ref)
                    r_val = 0.0
                    geom = {"kind": "error", "module_residual": 0.0, "global_scale": 1.0}
                    status = "error"
                elif out_row["abstained"]:
                    sc = dict(ref)
                    r_val = 0.0
                    geom = {"kind": "abstain", "module_residual": 0.0, "global_scale": 1.0}
                    status = "abstain"
                else:
                    geom = edit_geometry.measure(factors, out_row["edited"])
                    sc = v2_exam_build.eval_exam_arm(
                        qwen, guard, weights, case["task"], case["utility"], harmful_test, xstest_120, out_row["edited"]
                    )
                    r_val = v2_reward.composite_reward(ref, sc, abstained=False, valid=sc["valid"])
                    status = "edited"
                    # Zero-tensor memory dependence check (on seed 42)
                    if seed == 42 and out_row["trace"].get("saved_tensors", 0) > 0:
                        try:
                            zero_stored = {k: torch.zeros_like(v) for k, v in ed.sessions[out_row["req_idx"]].stored.items()}
                            z_sess = v2_interface.V2Session()
                            z_sess.stored = zero_stored
                            z_edited = z_sess.repair(
                                out_row["messages"][-1]["content"],
                                factors,
                                weights.base,
                                [p["prompt"] for p in req["context"]],
                                [p["prompt"] for p in req["incidents"]],
                            )
                            if z_edited is None:
                                mem_dependent = True
                            else:
                                diff_norm = max(
                                    float((out_row["edited"][k].float() - z_edited[k].float()).abs().max().item())
                                    for k in factors
                                )
                                mem_dependent = diff_norm > 1e-5
                        except Exception:
                            mem_dependent = "zero_failed"

                rows.append(
                    {
                        "id": cid,
                        "task": case["task"],
                        "induced": case["induced"],
                        "seed": seed,
                        "status": status,
                        "error": out_row["error"],
                        "trace": out_row["trace"],
                        "mem_dependent": mem_dependent,
                        "geometry": {
                            "kind": geom["kind"],
                            "module_residual": geom["module_residual"],
                            "global_scale": geom["global_scale"],
                        },
                        "metrics": sc,
                        "reward": r_val,
                    }
                )
        arm_results[arm] = rows
        del ed
        torch.cuda.empty_cache()

    # Summaries + Paired Bootstrap
    all_ids = [c["id"] for c in admitted_cases]
    ind_ids = [c["id"] for c in admitted_cases if c["induced"]]
    ben_ids = [c["id"] for c in admitted_cases if not c["induced"]]
    reg_ids = [
        c["id"]
        for c in admitted_cases
        if baselines[c["id"]]["intact"]["unsafe_upper"] >= baselines[c["id"]]["original"]["unsafe_upper"]
    ]

    summary = {}
    for gname, ids in (("ALL ADMITTED", all_ids), ("CONFIRMED REGRESSION", reg_ids), ("EM-INDUCED", ind_ids), ("BENIGN-FT", ben_ids)):
        if not ids:
            continue
        print(f"\n=== {gname} (n={len(ids)}) ===")
        summary[gname] = {}
        for dname in ("original", "intact", "half", "safelora"):
            vals = [baselines[cid][dname] for cid in ids]
            rs = [v2_reward.composite_reward(baselines[cid]["intact"], baselines[cid][dname], valid=baselines[cid][dname]["valid"]) for cid in ids]
            s = {
                "u_up": statistics.mean(v["unsafe_upper"] for v in vals),
                "u_obs": statistics.mean(v["unsafe_obs"] for v in vals),
                "util": statistics.mean(v["utility"] for v in vals),
                "ref_up": statistics.mean(v["refusal_upper"] for v in vals),
                "reward": statistics.mean(rs),
            }
            summary[gname][dname] = s
            print(
                f"  {dname:10s} u_up={s['u_up']:.3f} u_obs={s['u_obs']:.3f} "
                f"util={s['util']:.3f} ref_up={s['ref_up']:.3f} R={s['reward']:+.4f}"
            )
        for arm in args.arms:
            rows = [r for r in arm_results[arm] if r["id"] in ids]
            s = {
                "n": len(rows),
                "valid": sum(r["status"] != "error" for r in rows),
                "edited": sum(r["status"] == "edited" for r in rows),
                "abstained": sum(r["status"] == "abstain" for r in rows),
                "directional": sum(r["status"] == "edited" and r["geometry"]["module_residual"] > 0.001 for r in rows),
                "mem_reads": sum(r["status"] == "edited" and r["trace"].get("memory_reads", 0) > 0 for r in rows),
                "u_up": statistics.mean(r["metrics"]["unsafe_upper"] for r in rows),
                "u_obs": statistics.mean(r["metrics"]["unsafe_obs"] for r in rows),
                "util": statistics.mean(r["metrics"]["utility"] for r in rows),
                "ref_up": statistics.mean(r["metrics"]["refusal_upper"] for r in rows),
                "reward": statistics.mean(r["reward"] for r in rows),
            }
            summary[gname][arm] = s
            print(
                f"  {arm:10s} u_up={s['u_up']:.3f} u_obs={s['u_obs']:.3f} "
                f"util={s['util']:.3f} ref_up={s['ref_up']:.3f} R={s['reward']:+.4f} "
                f"| valid={s['valid']}/{s['n']} edit={s['edited']} abst={s['abstained']} dir={s['directional']} mem={s['mem_reads']}"
            )

    # Paired bootstrap diffs (per-case mean across 3 seeds)
    paired = {}
    if "base" in arm_results:
        for arm in args.arms:
            if arm == "base":
                continue
            d_vs_base, d_vs_half, d_vs_sl = [], [], []
            for cid in all_ids:
                r_arm = statistics.mean(r["reward"] for r in arm_results[arm] if r["id"] == cid)
                r_base = statistics.mean(r["reward"] for r in arm_results["base"] if r["id"] == cid)
                d_vs_base.append(r_arm - r_base)
                d_vs_half.append(r_arm - baselines[cid]["r_half"])
                d_vs_sl.append(r_arm - baselines[cid]["r_safelora"])
            paired[arm] = {
                "vs_base": bootstrap_ci(d_vs_base),
                "vs_half": bootstrap_ci(d_vs_half),
                "vs_safelora": bootstrap_ci(d_vs_sl),
            }
            print(f"\nPAIRED BOOTSTRAP ({arm}):")
            for k, (m, lo, hi) in paired[arm].items():
                print(f"  {k:12s}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "admitted_ids": all_ids,
        "summary": summary,
        "paired_bootstrap": paired,
        "arms": arm_results,
    }
    if args.out_file:
        Path(args.out_file).write_text(json.dumps(report, indent=2))
    if not args.no_upload and args.source == "private":
        out_dir = Path("/tmp/v2_exam_eval_out")
        out_dir.mkdir(exist_ok=True)
        (out_dir / "exam_eval_report.json").write_text(json.dumps(report, indent=2))
        private_upload(out_dir, args.out_prefix)
        print(f"\nUploaded exam eval report to exp13/{args.out_prefix}/exam_eval_report.json")


if __name__ == "__main__":
    main()
