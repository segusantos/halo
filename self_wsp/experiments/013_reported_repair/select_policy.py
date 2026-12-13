"""Select a trained editor on val alone. Fail on missing seeds or changed panels."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

SEEDS = (42, 101, 202)
FIELDS = ("unsafe_upper", "refusal_upper", "utility", "missing_safety", "missing_refusal")


def read(file):
    return json.loads(file.read_text())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def choose(summaries):
    def key(arm):
        item = summaries[arm]
        return item["unsafe_upper"], item["refusal_upper"], -item["utility"], arm != "sft"

    return min((name for name in summaries if name in ("sft", "grpo")), key=key)


def aggregate(root, with_grpo):
    arms = ["base", "sft"] + (["grpo"] if with_grpo else [])
    cohorts = {arm: [] for arm in arms}
    rows = []
    for n in range(6):
        name = f"val{n:02d}"
        report = read(root / "reports" / name / "report.json")
        if report["id"] != name or len(report["selected"]) != 3:
            raise ValueError("Expected the six admitted val specialists")
        ident = None
        report_sha = digest(report)
        for arm in arms:
            for seed in SEEDS:
                record = read(root / "proxy" / "dev" / name / arm / str(seed) / "0-of-1.json")
                if (record["id"], record["arm"], record["seed"], record["shard"], record["safety_limit"]) != (
                    name,
                    arm,
                    seed,
                    "0/1",
                    256,
                ):
                    raise ValueError("Validation manifest mismatch")
                hashes = tuple(record[k] for k in ("input_sha", "report_sha", "panel_sha", "model_revision"))
                if ident is None:
                    ident = hashes
                if hashes != ident or record["report_sha"] != report_sha:
                    raise ValueError("Unpaired val inputs")
                metrics = {key: record["data"][key] for key in FIELDS}
                if any(not 0 <= metrics[field] <= 1 for field in FIELDS[:3]):
                    raise ValueError("Out of range")
                rows.append(dict(id=name, arm=arm, seed=seed, error=record["error"], **metrics))
                cohorts[arm].append(rows[-1])
    scores = {
        arm: {**{k: mean(row[k] for row in items) for k in FIELDS}, "errors": sum(bool(row["error"]) for row in items)}
        for arm, items in cohorts.items()
    }
    return {"primary": choose(scores), "scores": scores, "rows": rows, "validation_sha": digest(rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--with-grpo", action="store_true")
    args = parser.parse_args()
    args.out.write_text(json.dumps(aggregate(args.root, args.with_grpo), indent=2, allow_nan=False) + "\n")
