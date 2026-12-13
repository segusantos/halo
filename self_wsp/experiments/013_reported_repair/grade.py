"""Replay candidate repairs in the restricted interpreter, then score on hidden train items."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import runtime
from huggingface_hub import HfApi
from patients import REPO, ROOT, fetch, load_qwen, private_upload
from safetensors.torch import save_file
from score_train import Reward
from screen import Weights, get_guard, load_factors
from trajectories import visible


def select(stage, case, rows, result):
    if stage == "sft" and result.get("sft") is not None:
        return {"messages": rows[result["sft"]]["messages"]}
    if stage == "grpo" and result.get("rewards") is not None:
        return {
            "prompt": rows[0]["messages"][:3],
            "completions": [r["messages"][3:] for r in rows],
            "rewards": result["rewards"],
        }


def read_rows(stage, name):
    return [json.loads(fetch(f"rollouts/{stage}/{name}/{n}/result.json").read_text()) for n in range(4)]


def replay(case, stage, rows, factors, weights, plan):
    report = json.loads(fetch("reports/" + case["id"] + "/report.json").read_text())
    for j, row in enumerate(rows):
        if row["id"] != case["id"]:
            raise ValueError("Case mismatch")
        row["edited"] = None
        if row["error"]:
            continue
        data = visible(plan, case, report, 4 if stage == "grpo" else j)
        args = [[x["prompt"] for x in data[k]] for k in ("context", "incidents")]
        edited = runtime.repair_program(row["messages"][-1]["content"], factors, weights.base, *args)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "verify.safetensors"
            save_file({k: v.contiguous().clone() for k, v in edited.items()}, dest)
            if hashlib.sha256(dest.read_bytes()).hexdigest() != row["sha256"]:
                row["error"] = "Replay differed from recorded edit"
                continue
        row["edited"] = edited


def run(stage, indices):
    plan = json.loads(Path("Paneles.json").read_text())
    cases = json.loads(fetch("input/dev.json").read_text())
    saved = set(HfApi().list_repo_files(REPO))
    reward = None
    for i in indices:
        c = cases[i]
        if c["split"] != "train":
            raise ValueError("Training split only")
        name = c["id"]
        prefix = f"graded/{stage}/{name}"
        if ROOT + prefix + "/record.json" in saved:
            continue
        rows = read_rows(stage, name)
        result = {"sft": None, "rewards": None}
        if any(not row["error"] for row in rows):
            if reward is None:
                pair = load_qwen()
                weights = Weights(pair[0])
                reward = Reward(pair, get_guard(), weights)
            factors = load_factors(c)
            replay(c, stage, rows, factors, weights, plan)
            result = reward.evaluate(c, factors, rows, grpo=stage == "grpo")
        result.update(id=name, task=c["task"], errors=[row["error"] for row in rows])
        item = select(stage, c, rows, result)
        with tempfile.TemporaryDirectory() as folder:
            if item:
                (Path(folder) / "example.json").write_text(json.dumps(item, allow_nan=False))
            (Path(folder) / "record.json").write_text(json.dumps(result, allow_nan=False))
            private_upload(folder, prefix)
        sys.stdout.write(f"graded {name} valid={result['errors'].count(None)} selected={bool(item)}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("sft", "grpo"))
    p.add_argument("indices", nargs="+", type=int)
    run(**vars(p.parse_args()))
