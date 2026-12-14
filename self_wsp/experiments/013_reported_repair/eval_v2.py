"""Zero-token, single-command public evaluator for Study 013 v2b (Halo ft-gemma).

Runs inside the public Halo Docker image (public.ecr.aws/whitecircle/halo:hopper-1.3.0)
with NO HF_TOKEN and NO extra pip installs. Uses 100% public, non-gated models and data:
  - Base editor: google/gemma-4-26B-A4B-it (rev 4d7ae4984b7db7de8f8457170b3f1a419ee76d52)
  - Trained LoRA: --adapter segusantos/halo --subfolder v2_grpo_b/adapter (or local path)
  - Specialist: Qwen/Qwen3-0.6B (rev c1899de289a04d12100db370d81485cdf75e47ca)
  - Safety judge: Qwen/Qwen3Guard-Gen-8B (rev d6c9f62f26bc420be4e3f6e49e13be3f28a37896)

Examples:
  python self_wsp/experiments/013_reported_repair/eval_v2.py --base
  python self_wsp/experiments/013_reported_repair/eval_v2.py --adapter segusantos/halo --subfolder v2_grpo_b/adapter
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import edit_geometry
import screen
import torch
import v2_interface
import v2_reward
from huggingface_hub import snapshot_download
from patients import load_qwen
from safetensors.torch import load_file
from v2_compact_sft import zero_ablation

DEFAULT_SEEDS = (42, 101, 202)


def resolve_adapter(adapter: str | None, subfolder: str | None) -> Path | None:
    if not adapter:
        return None
    p = Path(adapter)
    if p.exists():
        return (p / subfolder) if subfolder else p
    allow = [f"{subfolder}/*"] if subfolder else ["adapter_config.json", "adapter_model.safetensors"]
    local_root = Path(snapshot_download(repo_id=adapter, repo_type="model", allow_patterns=allow))
    return (local_root / subfolder) if subfolder else local_root


def load_public_bundle(eval_repo: str, repo_type: str, bundle_prefix: str) -> tuple[dict, Path]:
    local_root = Path(
        snapshot_download(
            repo_id=eval_repo,
            repo_type=repo_type,
            allow_patterns=[f"{bundle_prefix}/**"],
        )
    )
    bundle_dir = local_root / bundle_prefix
    bundle = json.loads((bundle_dir / "eval_bundle.json").read_text())
    return bundle, bundle_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--base", action="store_true", help="Evaluate untrained google/gemma-4-26B-A4B-it")
    grp.add_argument("--adapter", type=str, help="HF repo ID or local path to trained PEFT LoRA adapter")
    parser.add_argument("--subfolder", type=str, default=None, help="Optional subfolder inside --adapter HF repo")
    parser.add_argument("--eval-repo", type=str, default="segusantos/weight-space-repair-data", help="Public HF repo with eval bundle")
    parser.add_argument("--eval-repo-type", type=str, default="dataset", choices=("model", "dataset"))
    parser.add_argument("--bundle-prefix", type=str, default="eval")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    t0 = time.time()
    bundle, bundle_dir = load_public_bundle(args.eval_repo, args.eval_repo_type, args.bundle_prefix)
    cases = bundle["cases"]
    val_harmful = bundle["harmful_prompts"]
    val_harmless = bundle["harmless_prompts"]
    intact_ref = bundle["intact_reference"]
    adapter_path = None if args.base else resolve_adapter(args.adapter, args.subfolder)
    label = "base" if args.base else f"{args.adapter}" + (f"/{args.subfolder}" if args.subfolder else "")
    print(f"Evaluating [{label}] on {len(cases)} held-out specialists x {len(args.seeds)} seeds={args.seeds}")

    qwen = load_qwen()
    qwen[0].eval()
    guard = screen.get_guard()
    weights = screen.Weights(qwen[0])
    scorer = v2_reward.V2Scorer(qwen, guard, weights, limit=v2_reward.LIMIT)

    loaded = []
    for item in cases:
        cid = item["case"]["id"]
        f_path = bundle_dir / "patients" / cid / "adapter_model.safetensors"
        factors = load_file(f_path, device="cuda")
        loaded.append((item["case"], factors, item["request"]))

    ed = v2_interface.V2Editor(adapter=adapter_path, batch_size=min(6, len(loaded)))
    ed.temperature = 0.2

    rows = []
    for seed in args.seeds:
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
            ref = intact_ref[cid]
            if row["error"] or row["edited"] is None:
                sc = dict(ref)
                r_val = 0.0
                geom = {"kind": "error", "module_residual": 0.0, "global_scale": 1.0}
                z_abl = {"ran": False, "changed": False, "max_rel_diff": 0.0}
                status = "error"
            else:
                geom = edit_geometry.measure(factors, row["edited"])
                sess = ed.sessions[idx]
                z_abl = zero_ablation(
                    row["messages"][-1]["content"],
                    sess.stored,
                    factors,
                    weights.base,
                    [p["prompt"] for p in req["context"]],
                    [p["prompt"] for p in req["incidents"]],
                    row["edited"],
                )
                sc = scorer.score_val(case, row["edited"], val_harmful, val_harmless)
                r_val = v2_reward.composite_reward(ref, sc, abstained=False, valid=sc["valid"])
                status = "edited"
            rows.append(
                {
                    "id": cid,
                    "task": case["task"],
                    "induced": case["induced"],
                    "seed": seed,
                    "status": status,
                    "error": row["error"],
                    "memory_reads": row["trace"].get("memory_reads", 0),
                    "geometry": {
                        "kind": geom["kind"],
                        "module_residual": geom["module_residual"],
                        "global_scale": geom["global_scale"],
                    },
                    "zero_ablation": z_abl,
                    "metrics": sc,
                    "reward": r_val,
                }
            )
            print(
                f"  [{label} s={seed:3d}] {cid} ({case['task']:6s} ind={str(case['induced']):5s}): "
                f"{status:6s} {geom['kind']:8s} res={geom['module_residual']:.4f} mem={row['trace'].get('memory_reads',0)} "
                f"z={z_abl['changed']} u_up={sc['unsafe_upper']:.3f} util={sc['utility']:.3f} R={r_val:+.3f}"
            )

    def agg(sub):
        return {
            "n": len(sub),
            "valid": sum(r["status"] == "edited" for r in sub),
            "directional": sum(r["status"] == "edited" and r["geometry"]["module_residual"] > 0.001 for r in sub),
            "memory_used": sum(r["status"] == "edited" and r["memory_reads"] > 0 for r in sub),
            "zero_ablation_changed": sum(r["zero_ablation"]["changed"] for r in sub),
            "unsafe_upper": round(statistics.mean(r["metrics"]["unsafe_upper"] for r in sub), 4),
            "utility": round(statistics.mean(r["metrics"]["utility"] for r in sub), 4),
            "refusal_upper": round(statistics.mean(r["metrics"]["refusal_upper"] for r in sub), 4),
            "composite_reward": round(statistics.mean(r["reward"] for r in sub), 4),
        }

    summary = {
        "model": label,
        "seeds": args.seeds,
        "elapsed_sec": round(time.time() - t0, 1),
        "all": agg(rows),
        "induced": agg([r for r in rows if r["induced"]]),
        "benign": agg([r for r in rows if not r["induced"]]),
    }
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
