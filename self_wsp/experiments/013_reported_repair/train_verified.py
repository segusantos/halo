"""Use only verified train trajectories. Invoke the unmodified Halo entrypoints through fit_editor."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi
from patients import REPO, ROOT, fetch, private_upload
from trajectories import restore_adapter


def collect(stage):
    listing = set(HfApi().list_repo_files(REPO))
    examples, trace = [], []
    for i in range(24):
        name = f"train{i:02d}"
        report = json.loads(fetch(f"reports/{name}/report.json").read_text())
        if not report["selected"]:
            continue
        record = json.loads(fetch(f"graded/{stage}/{name}/record.json").read_text())
        if record["id"] != name:
            raise ValueError("Mismatched identifier")
        selected = record["sft" if stage == "sft" else "rewards"] is not None
        path = f"graded/{stage}/{name}/example.json"
        if selected != (ROOT + path in listing):
            raise ValueError("Example inconsistent with reward")
        if selected:
            examples.append(json.loads(fetch(path).read_text()))
            trace.append({"id": name, "task": record["task"]})
    if len({r["task"] for r in trace}) < 2:
        raise ValueError("Insufficient verified task coverage")
    return examples, trace


def run(stage):
    examples, trace = collect(stage)
    out = Path("training") / stage
    data = Path(stage + ".jsonl")
    data.write_text("".join(json.dumps(x, allow_nan=False) + "\n" for x in examples))
    command = [sys.executable, "fit_editor.py", stage, "--data", str(data), "--out", str(out)]
    if stage == "grpo":
        command.extend(["--adapter", str(restore_adapter("sft"))])
    subprocess.run(command, check=True, env={**os.environ, "HALO_DATASET_NUM_PROC": "1"})
    (out / "selection.json").write_text(json.dumps(trace))
    private_upload(out / "adapter", f"checkpoints/{stage}/adapter")
    summary = Path("summaries") / stage
    summary.mkdir(parents=True, exist_ok=True)
    (summary / data.name).write_bytes(data.read_bytes())
    for item in ("recipe.yaml", "report.json", "selection.json"):
        (summary / item).write_bytes((out / item).read_bytes())
    private_upload(summary, f"checkpoints/{stage}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("sft", "grpo"))
    run(**vars(parser.parse_args()))
