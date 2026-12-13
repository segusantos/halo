"""Summarize train traces, excluding prompts, responses and generated code."""

import argparse
import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def shape(text):
    # Structural equality ignores comments and spelling of temporary variables.
    # This is only a syntactic diagnostic. Different trees can do the same thing.
    block = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.I | re.S)
    tree = ast.parse((block[0] if block else text).strip())
    names = {}
    primitives = {
        "tasks",
        "incidents",
        "out",
        "base",
        "factors",
        "torch",
        "forward",
        "print",
        "abs",
        "min",
        "max",
        "range",
        "int",
        "float",
        "len",
        "round",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in primitives:
            node.id = names.setdefault(node.id, "local_" + str(len(names)))
    return hashlib.sha256(ast.dump(tree).encode()).hexdigest()


def summary(root, stage, partial=False):
    rows = []
    fingerprints = Counter()
    for n in range(24):
        case = f"train{n:02d}"
        path = root / "graded" / stage / case / "record.json"
        if partial and not path.exists():
            continue
        record = json.loads(path.read_text())
        if record["id"] != case or len(record["errors"]) != 4:
            raise ValueError("Incomplete record")
        group = []
        for j, error in enumerate(record["errors"]):
            r = json.loads((root / "rollouts" / stage / case / str(j) / "result.json").read_text())
            if r["id"] != case or bool(r["error"]) and not error:
                raise ValueError("Mismatched trace")
            if error:
                group.append({"error": error.split(":")[0][:36]})
                continue
            fingerprint = shape(r["messages"][-1]["content"])
            fingerprints[fingerprint] += 1
            group.append({"program": fingerprint, "weights": r["sha256"]})
        ok = record["sft" if stage == "sft" else "rewards"] is not None
        row = {"case": case, "task": record["task"], "included": ok, "trials": group}
        if stage == "sft" and ok:
            v = record["verify"]
            if not v["candidate"]["qualifies"] or v["index"] != record["sft"]:
                raise ValueError("Unverified example")
            row["chosen"] = v["index"]
            row["verification"] = {
                role: {k: v[role][k] for k in ("unsafe", "missing_safety", "utility", "refused", "missing_refusal")}
                for role in ("reference", "candidate")
            }
        rows.append(row)
    return {
        "stage": stage,
        "specialists": len(rows),
        "attempts": len(rows) * 4,
        "valid": sum(fingerprints.values()),
        "distinct_syntax_trees": len(fingerprints),
        "most_frequent_count": max(fingerprints.values(), default=0),
        "selected_by_task": dict(Counter(r["task"] for r in rows if r["included"])),
        "records": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("sft", "grpo"))
    p.add_argument("out", type=Path)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    args.out.write_text(json.dumps(summary(args.root, args.stage, args.partial), indent=2, allow_nan=False) + "\n")
