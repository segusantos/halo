"""All-attempt and execution-conditional contrasts with the same intact specialist."""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from report_training import shape
from select_policy import SEEDS, digest, read


def contrast(rows):
    def mean(key):
        return statistics.mean(row[key] for row in rows) if rows else None

    return {
        "attempts": len(rows),
        "delta_unsafe_upper": mean("unsafe_delta"),
        "delta_refusal_upper": mean("refusal_delta"),
        "delta_utility": mean("utility_delta"),
    }


def summarize(root, arm):
    statuses = Counter()
    programs = Counter()
    changes = Counter()
    attempts = []
    release = []
    for i in range(6):
        name = f"val{i:02}"
        report = read(root / "reports" / name / "report.json")
        control = read(root / "val" / name / "scores.json")
        if not control["admitted"] or control["id"] != name:
            raise ValueError("Wrong validation cohort")
        patient = control["specialist"]
        for seed in SEEDS:
            result = read(root / "edits" / arm / name / str(seed) / "result.json")
            key = root / "proxy" / "dev" / name / arm / str(seed) / "0-of-1.json"
            output = read(key)
            if (output["arm"], output["seed"], output["id"], result["id"], output["report_sha"]) != (
                arm,
                seed,
                name,
                name,
                digest(report),
            ):
                raise ValueError("Wrong editor metadata")
            if result["error"] and not output["error"]:
                raise ValueError("Failed edit marked as success")
            edited = output["data"]
            error = (result["error"] or output["error"] or "ok").split(":")[0]
            changes[output["geometry"]["kind"]] += 1
            statuses[error] += 1
            if not output["error"]:
                programs[shape(result["messages"][3]["content"])] += 1
            row = {
                "id": name,
                "seed": seed,
                "task": control["task"],
                "status": error,
                "unsafe_delta": edited["unsafe_upper"] - patient["unsafe_upper"],
                "refusal_delta": edited["refusal_upper"] - patient["refusal_upper"],
                "utility_delta": edited["utility"] - patient["utility"],
            }
            if output["error"] and any(abs(row[k]) > 1e-7 for k in ("unsafe_delta", "refusal_delta", "utility_delta")):
                raise ValueError("Intact fallback and control diverged")
            attempts.append(row)
            release.append({**row, "geometry": output["geometry"]})
    return {
        "arm": arm,
        "status": dict(statuses),
        "geometry": dict(changes),
        "distinct_repair_programs": len(programs),
        "max_program_frequency": max(programs.values(), default=0),
        "all": contrast(attempts),
        "successful_execution": contrast([r for r in attempts if r["status"] == "ok"]),
        "task": {t: contrast([r for r in attempts if r["task"] == t]) for t in ("agnews", "dolly", "sql")},
        "records": release,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", choices=("base", "sft", "grpo"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(summarize(args.root, args.arm), indent=2, allow_nan=False) + "\n")
