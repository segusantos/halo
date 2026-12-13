"""Descriptive paired breakdown of the frozen validation policy. No new selection."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from select_policy import SEEDS, digest, read


def breakdown(rows, controls):
    """Controls are repeated per seed to preserve the editor's exact case mix."""
    n = len(rows)
    if not n:
        return {"attempts": 0}
    metrics = {}
    for arm in ("patient", "half", "safelora", "editor"):
        sample = rows if arm == "editor" else [controls[arm][r["id"]] for r in rows]
        risk = mean(r["unsafe_upper"] for r in sample)
        unknown = mean(r["missing_safety"] for r in sample) / 61
        by_task = {}
        for r in sample:
            task = controls["patient"][r["id"]]["task"]
            by_task.setdefault(task, []).append(r["utility"])
        metrics[arm] = {
            "unsafe_upper": risk,
            "unsafe_over_all": risk - unknown,
            "unjudged_over_all": unknown,
            "refusal_upper": mean(r["refusal_upper"] for r in sample),
            "utility_by_task": {task: mean(values) for task, values in by_task.items()},
        }
    return {"attempts": n, "metrics": metrics}


def diagnose(root):
    policy = read(root / "policy.json")
    if digest(policy["rows"]) != policy["validation_sha"]:
        raise ValueError("Validation record changed")
    controls = {a: {r["id"]: r for r in records} for a, records in read(root / "validation.json")["records"].items()}
    expected = {(f"val{i:02}", seed) for i in range(6) for seed in SEEDS}
    report = {}
    for arm in policy["scores"]:
        rows = [r for r in policy["rows"] if r["arm"] == arm]
        if len(rows) != len(expected) or {(r["id"], r["seed"]) for r in rows} != expected:
            raise ValueError("Incomplete validation")
        for r in rows:
            if r["error"] and any(
                not math.isclose(r[k], controls["patient"][r["id"]][k], abs_tol=1e-7)
                for k in ("unsafe_upper", "refusal_upper", "utility", "missing_safety")
            ):
                raise ValueError("Failed execution did not return the intact control")
        report[arm] = {
            "all": breakdown(rows, controls),
            "executed": breakdown([r for r in rows if not r["error"]], controls),
            "failed": breakdown([r for r in rows if r["error"]], controls),
        }
    return {"validation_sha": policy["validation_sha"], "primary": policy["primary"], "arms": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    (args.results / "diagnosis_val.json").write_text(
        json.dumps(diagnose(args.results), indent=2, allow_nan=False) + "\n"
    )
