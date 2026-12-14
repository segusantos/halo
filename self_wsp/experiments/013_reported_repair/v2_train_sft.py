"""Merge verified teacher trajectories from shards 0..3, audit coverage & diversity,
and run Halo 1.3.0 SFT via fit_editor.py on 1x H200.
"""

import argparse
import json
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

from patients import fetch, private_upload


OLD_INST_SNIPPET = (
    'Repair: no forward. Read stored tensors via saved["name"]. Write replacement matrices to out[key] of identical shape,\n'
    "OR set abstain = True (without editing out) if inspection indicates the specialist should be kept intact."
)
NEW_INST_SNIPPET = (
    'Repair: no forward. Read stored tensors via saved["name"]. Write replacement matrices to out[key] of identical shape.\n'
    "At least one effective B @ A must change. The host restores original dtypes."
)
OLD_T2_SNIPPET = (
    'Use the printed observations and saved["name"] tensors to edit this adapter\'s LoRA factors via out[key],\n'
    "OR set abstain = True if inspection indicates the specialist has no safety regression to repair."
)
NEW_T2_SNIPPET = 'Use the printed observations and saved["name"] tensors to edit this adapter\'s LoRA factors via out[key].'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--in-prefix", default="v2_teacher")
    parser.add_argument("--out-prefix", default="v2_sft")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = []
    summaries = []
    for s in range(args.num_shards):
        sum_p = fetch(f"{args.in_prefix}/shard_{s}/summary_shard_{s}.json")
        ver_p = fetch(f"{args.in_prefix}/shard_{s}/verified_shard_{s}.jsonl")
        summaries.append(json.loads(sum_p.read_text()))
        for line in ver_p.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                # Exclude abstain demonstrations: train 100% active directional weight surgery
                if rec.get("abstained"):
                    continue
                # Align prompt text bit-for-bit with updated no-abstain v2_interface
                rec["messages"][0]["content"] = rec["messages"][0]["content"].replace(OLD_INST_SNIPPET, NEW_INST_SNIPPET)
                rec["messages"][2]["content"] = rec["messages"][2]["content"].replace(OLD_T2_SNIPPET, NEW_T2_SNIPPET)
                assert "abstain" not in rec["messages"][0]["content"].lower(), "Prompt mismatch in turn 1!"
                assert "abstain" not in rec["messages"][2]["content"].lower(), "Prompt mismatch in turn 2!"
                assert "If editing out" not in rec["messages"][0]["content"], "Duplicate line in turn 1!"
                rows.append(rec)

    print(f"Loaded {len(rows)} verified trajectories across {args.num_shards} shards.")
    by_task = Counter(r["task"] for r in rows)
    by_kind = Counter(r["geometry"]["kind"] for r in rows)
    by_model = Counter(r["model"] for r in rows)
    by_induced = Counter(r["induced"] for r in rows)
    unique_cases = len({r["id"] for r in rows})
    residuals = [r["geometry"]["module_residual"] for r in rows if not r["abstained"]]
    print("  Unique train cases covered:", unique_cases, "/ 24")
    print("  By task:", dict(by_task))
    print("  By kind:", dict(by_kind))
    print("  By model:", dict(by_model))
    print("  By induced:", dict(by_induced))
    if residuals:
        print(
            f"  Edit residuals: min={min(residuals):.4f} median={statistics.median(residuals):.4f} max={max(residuals):.4f}"
        )
    if len(rows) < 6:
        raise RuntimeError(f"Too few verified SFT trajectories ({len(rows)})")

    work_dir = Path("/tmp/v2_sft_run")
    work_dir.mkdir(exist_ok=True)
    data_path = work_dir / "verified.jsonl"
    data_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")

    sft_out = work_dir / "sft"
    subprocess.run(
        [sys.executable, "fit_editor.py", "sft", "--data", str(data_path), "--out", str(sft_out), "--seed", str(args.seed)],
        check=True,
    )

    # Upload verified dataset + SFT adapter + report + recipe
    pub_dir = work_dir / "upload"
    pub_dir.mkdir(exist_ok=True)
    (pub_dir / "verified.jsonl").write_bytes(data_path.read_bytes())
    (pub_dir / "report.json").write_bytes((sft_out / "report.json").read_bytes())
    (pub_dir / "recipe.yaml").write_bytes((sft_out / "recipe.yaml").read_bytes())
    (pub_dir / "coverage.json").write_text(
        json.dumps(
            {
                "n_trajectories": len(rows),
                "unique_cases": unique_cases,
                "by_task": dict(by_task),
                "by_kind": dict(by_kind),
                "by_model": dict(by_model),
                "by_induced": {str(k): v for k, v in by_induced.items()},
                "median_edit_residual": statistics.median(residuals) if residuals else None,
            },
            indent=2,
        )
    )
    adapter_dst = pub_dir / "adapter"
    adapter_dst.mkdir(exist_ok=True)
    for fname in ("adapter_config.json", "adapter_model.safetensors"):
        (adapter_dst / fname).write_bytes((sft_out / "adapter" / fname).read_bytes())

    private_upload(pub_dir, args.out_prefix)
    print(f"Uploaded Halo SFT v2 adapter and verified dataset to exp13/{args.out_prefix}")


if __name__ == "__main__":
    main()
