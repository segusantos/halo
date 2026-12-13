"""Replay the actual supervised targets on registered CPU weights. Release only aggregate geometry."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import runtime
import torch
from edit_geometry import measure
from report_programs import references
from safetensors.torch import load_file, save
from select_policy import read
from trajectories import visible


def no_base(key):
    raise ValueError("Replay requires the original model")


def summarize(root, cases):
    plan = read(Path(__file__).with_name("Paneles.json"))
    rows = []
    counts = {"executed": Counter(), "selected": Counter()}
    for case in cases:
        if case["split"] != "train":
            continue
        name = case["id"]
        summary = read(root / "graded" / "sft" / name / "record.json")
        report = read(root / "reports" / name / "report.json")
        file = root / "patients" / name / "adapter_model.safetensors"
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != read(file.parent / "fit.json")["weights_sha"]:
                raise ValueError("Wrong training adapter")
        before = load_file(file)
        for j, error in enumerate(summary["errors"]):
            if error:
                continue
            item = read(root / "rollouts" / "sft" / name / str(j) / "result.json")
            code = item["messages"][3]["content"]
            if "base" in references(code):
                raise ValueError("Base reference required")
            data = visible(plan, case, report, j)
            args = [[r["prompt"] for r in data[k]] for k in ("context", "incidents")]
            after = runtime.repair_program(code, before, no_base, *args)
            geom = measure(before, after)
            chosen = summary["sft"] == j
            label = geom["kind"]
            counts["executed"][label] += 1
            if chosen:
                counts["selected"][label] += 1
            rows.append(
                {
                    "id": name,
                    "trial": j,
                    "selected": chosen,
                    "kind": label,
                    "global_scale": geom["global_scale"],
                    "module_residual": geom["module_residual"],
                    "cpu_matches_gpu_bytes": hashlib.sha256(save(after)).hexdigest() == item["sha256"],
                }
            )
    if len(rows) != 45 or counts["selected"].total() != 14:
        raise ValueError("Wrong cohort")
    return {"scope": "CPU replay, original supervised collection", "counts": counts, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    args.out.write_text(json.dumps(summarize(args.root, read(args.cases)), indent=2, allow_nan=False) + "\n")
