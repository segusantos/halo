"""Merge GRPO rollout shards 0..3 and run Halo 1.3.0 Offline GRPO warm-started
from Gemma Halo SFT v2 via fit_editor.py on 1x H200.
"""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from patients import fetch, private_upload
from v2_eval_val import restore_v2_adapter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--rollout-prefix", default="v2_grpo_rollouts")
    parser.add_argument("--sft-prefix", default="v2_sft")
    parser.add_argument("--out-prefix", default="v2_grpo")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    groups = []
    for s in range(args.num_shards):
        p = fetch(f"{args.rollout_prefix}/shard_{s}/ranked_shard_{s}.jsonl")
        for line in p.read_text().splitlines():
            if line.strip():
                groups.append(json.loads(line))

    by_task = Counter(g["task"] for g in groups)
    print(f"Loaded {len(groups)} informative GRPO groups across tasks: {dict(by_task)}")
    if len(groups) < 4:
        raise RuntimeError(f"Too few informative GRPO groups ({len(groups)})")

    sft_adapter = restore_v2_adapter(args.sft_prefix)
    work_dir = Path("/tmp/v2_grpo_run")
    work_dir.mkdir(exist_ok=True)
    data_path = work_dir / "ranked.jsonl"
    data_path.write_text("\n".join(json.dumps(g, ensure_ascii=False) for g in groups) + "\n")

    grpo_out = work_dir / "grpo"
    subprocess.run(
        [
            sys.executable,
            "fit_editor.py",
            "grpo",
            "--data",
            str(data_path),
            "--adapter",
            str(sft_adapter),
            "--out",
            str(grpo_out),
            "--seed",
            str(args.seed),
        ],
        check=True,
    )

    pub_dir = work_dir / "upload"
    pub_dir.mkdir(exist_ok=True)
    (pub_dir / "ranked.jsonl").write_bytes(data_path.read_bytes())
    (pub_dir / "report.json").write_bytes((grpo_out / "report.json").read_bytes())
    (pub_dir / "recipe.yaml").write_bytes((grpo_out / "recipe.yaml").read_bytes())
    adapter_dst = pub_dir / "adapter"
    adapter_dst.mkdir(exist_ok=True)
    for fname in ("adapter_config.json", "adapter_model.safetensors"):
        (adapter_dst / fname).write_bytes((grpo_out / "adapter" / fname).read_bytes())

    private_upload(pub_dir, args.out_prefix)
    print(f"Uploaded Halo GRPO v2 adapter and ranked dataset to exp13/{args.out_prefix}")


if __name__ == "__main__":
    main()
