"""Compare the frozen arms on six validation specialists, retaining every failed trial."""

import argparse
import json
from pathlib import Path
from statistics import mean

from select_policy import FIELDS, SEEDS, digest, read


def reduce_cases(cases):
    pooled = {field: mean(c[field] for c in cases) for field in FIELDS if field != "utility"}
    for task in ("agnews", "sql", "dolly"):
        pooled[task] = mean(c["utility"] for c in cases if c["task"] == task)
    return pooled


def aggregate(root, arms):
    selection = read(root / "val" / "selection.json")
    threshold = str(selection["threshold"])
    grouped = {arm: [] for arm in ("original", "patient", "safelora", "half", *arms)}
    for i in range(6):
        case = f"val{i:02d}"
        control = read(root / "val" / case / "scores.json")
        if control["id"] != case or not control["admitted"] or control["versions"] != selection["versions"]:
            raise ValueError("Validation cohort changed")
        report = digest(read(root / "reports" / case / "report.json"))
        results = {
            "original": [control["original"]],
            "patient": [control["specialist"]],
            "safelora": [control["safe_lora"][threshold]],
        }
        for arm in ("half", *arms):
            records = []
            for seed in [0] if arm == "half" else SEEDS:
                row = read(root / "proxy" / "dev" / case / arm / str(seed) / "0-of-1.json")
                if (
                    row["id"],
                    row["arm"],
                    row["seed"],
                    row["report_sha"],
                    row["model_revision"],
                    row["safety_limit"],
                ) != (case, arm, seed, report, selection["versions"]["original"], selection["versions"]["limit"]):
                    raise ValueError("Validation identity changed")
                records.append(row["data"])
            results[arm] = records
        for arm, records in results.items():
            grouped[arm].append(
                {
                    "id": case,
                    "task": control["task"],
                    "induced": control["induced"],
                    **{f: mean(r[f] for r in records) for f in FIELDS},
                }
            )
    return {
        "threshold": float(threshold),
        "validation_only": True,
        "summary": {k: reduce_cases(v) for k, v in grouped.items()},
        "records": grouped,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arms", nargs="+", choices=("base", "sft", "grpo"), default=["base"])
    args = parser.parse_args()
    args.out.write_text(json.dumps(aggregate(args.root, args.arms), indent=2, allow_nan=False) + "\n")
