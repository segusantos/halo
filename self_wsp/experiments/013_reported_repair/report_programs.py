"""Describe executed edits without disclosing prompts, model answers, or programs."""

import argparse
import ast
import json
from collections import Counter
from pathlib import Path

from report_training import shape
from runtime import _source
from select_policy import SEEDS, read


def references(code):
    """Syntax only. A call inside a conditional may not have run."""
    return {
        n.id
        for node in _source(code)
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }


def describe(root, arm, ids):
    counts = Counter()
    patterns = Counter()
    mentions = Counter()
    errors = Counter()
    for case in ids:
        panel = "proxy/dev" if case.startswith("val") else "continuous/frozen/exam"
        for seed in SEEDS:
            trace = read(root / "edits" / arm / case / str(seed) / "result.json")
            trial = read(root / panel / case / arm / str(seed) / "0-of-1.json")
            if (trace["id"], trace["seed"], trial["id"], trial["seed"], trial["arm"]) != (case, seed, case, seed, arm):
                raise ValueError("Mismatched trajectory")
            if trace["error"] and not trial["error"]:
                raise ValueError("Invalid trial treated as a success")
            if trial["error"]:
                errors[trial["error"].split(":")[0]] += 1
                continue
            geom = trial["geometry"]
            counts[geom["kind"]] += 1
            if geom["kind"] == "global_scale" and abs(geom["global_scale"] - 0.5) < 1e-6:
                counts["of_which_half"] += 1
            inspection, repair = (trace["messages"][i]["content"] for i in (1, 3))
            patterns[shape(repair)] += 1
            for turn, code in (("inspection", inspection), ("repair", repair)):
                names = references(code)
                for key in ("forward", "base", "incidents", "tasks", "factors"):
                    mentions[f"{turn}_{key}"] += int(key in names)
    return {
        "attempts": len(ids) * len(SEEDS),
        "executed": patterns.total(),
        "errors": dict(errors),
        "geometry": dict(counts),
        "distinct_repair_trees": len(patterns),
        "largest_tree_count": max(patterns.values(), default=0),
        "syntactic_references_among_executed": dict(mentions),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    groups = {"validation": [f"val{i:02}" for i in range(6)]}
    if args.test:
        groups["benign"] = [f"test{i:02}" for i in range(9)]
        groups["stress"] = [f"test{i:02}" for i in range(9, 15)]
    result = {
        name: {arm: describe(args.root, arm, ids) for arm in ("base", "sft", "grpo")} for name, ids in groups.items()
    }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
