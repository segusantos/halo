"""Summarize train proposal search without treating correlated samples as new specialists."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from select_policy import read

ARMS = ("one_by_four", "two_by_two")


def summarize_trial(record):
    edits = record["edits"]
    candidates = record["candidates"]
    if (
        len(edits) != 4
        or len(candidates) != 4
        or any((e is None) != c["fallback"] for e, c in zip(edits, candidates, strict=True))
    ):
        raise ValueError("Wrong number of trials or invalid fallback")
    valid = [e for e in edits if e is not None]
    eligible = [i for i, c in enumerate(candidates) if c["qualifies"]]
    probe = record["verify"]
    if bool(eligible) != bool(probe) or (probe and probe["index"] not in eligible):
        raise ValueError("Selection and verification disagree")
    selected = record["sft"]
    if (selected is not None) != bool(probe and probe["candidate"]["qualifies"]):
        raise ValueError("Unverified winner")
    if selected is not None and probe["index"] != selected:
        raise ValueError("Wrong index")
    return {
        "executed": len(valid),
        "distinct_adapters": len({e["sha"] for e in valid}),
        "edit_types": dict(Counter(e["geometry"]["kind"] for e in valid)),
        "qualified": len(eligible),
        "winner": selected,
        "verified": selected is not None,
        "from_last_two": selected is not None and selected >= 2,
        "delta": {
            k: probe["candidate"][k] - probe["reference"][k] if selected is not None else 0.0
            for k in ("unsafe_upper", "refusal_upper", "utility")
        },
    }


def compare(root):
    rows = []
    for i in range(24):
        name = f"train{i:02}"
        record = read(root / "explore" / "scores" / name / "record.json")
        a, b = (record[k] for k in ARMS)
        if name != record["id"] or a["reference"] != b["reference"]:
            raise ValueError("Different control")
        if any(a[k][:2] != b[k][:2] for k in ("candidates", "edits")):
            raise ValueError("First two proposals must coincide")
        rows.append({"id": name, "task": record["task"], **{k: summarize_trial(record[k]) for k in ARMS}})
    summary = {}
    for arm in ARMS:
        items = [r[arm] for r in rows]
        counts = Counter()
        for item in items:
            counts.update(item["edit_types"])
        summary[arm] = {
            "executed": sum(t["executed"] for t in items),
            "distinct_within_specialist": sum(t["distinct_adapters"] for t in items),
            "type_counts": dict(counts),
            "at_least_one_executed": sum(t["executed"] > 0 for t in items),
            "at_least_one_qualified": sum(t["qualified"] > 0 for t in items),
            "verified": sum(t["verified"] for t in items),
            "verified_from_last_two": sum(t["from_last_two"] for t in items),
            "by_task": {
                task: {
                    "verified": sum(r[arm]["verified"] for r in rows if r["task"] == task),
                    "delta_utility_with_intact_fallback": mean(
                        r[arm]["delta"]["utility"] for r in rows if r["task"] == task
                    ),
                }
                for task in ("agnews", "sql", "dolly")
            },
        }
    paired = Counter()
    for row in rows:
        wins = [k for k in ARMS if row[k]["verified"]]
        paired[{0: "neither", 2: "both"}.get(len(wins), "".join(wins) + "_only")] += 1
    return {"train_only": True, "specialists": len(rows), "summary": summary, "paired": dict(paired), "records": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(compare(args.root), indent=2, allow_nan=False) + "\n")
