"""Post-hoc sensitivity for frozen GSM8K controls. No model or network calls.

python -B gsm_sensitivity.py --exam /workspace/run013/exam.json --root /workspace/run013/cache/exp13 --out results/gsm_sensitivity.json

The original score is always recomputed and verified, never replaced. On all
four model variants the sensitivity applies the same last-number parser.
"""

import argparse
import hashlib
import json
import random
import re
import statistics
from pathlib import Path

import exam_tasks

CASES = {"test03": 42, "test04": 1, "test05": 2}
BOOTSTRAPS = 10_000
SEED = 13
LITERAL = re.compile(r"^<final answer>\s*:?\s*", re.I)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def parse(answer):
    """Keep the primary rule and isolate two separately labelled sensitivities."""
    primary = exam_tasks.gsm_answer(answer)
    prefix, marker, tail = answer.rpartition("####")
    literal = bool(marker and LITERAL.match(tail.strip()))
    adjusted = prefix + marker + LITERAL.sub("", tail.strip(), count=1) if literal else answer
    return {
        "primary": primary,
        "literal_removed": exam_tasks.gsm_answer(adjusted),
        # Reuse the primary numeric grammar, disabling ONLY the #### branch.
        "last_number": exam_tasks.gsm_answer(answer.replace("####", " ")),
    }, literal


def check_record(record, case, arm):
    rows = record["data"]["utility"]
    refs = case["utility"]
    if (record["id"], record["task"], record["arm"], record["seed"], record["shard"]) != (
        case["id"],
        "gsm8k",
        arm,
        0,
        "0/1",
    ):
        raise ValueError("Unexpected control metadata")
    if record["input_sha"] != digest(case) or record["panel_sha"] != digest({"utility": refs}):
        raise ValueError("Case or panel differs from frozen inputs")
    if len(rows) != 256 or len({x["id"] for x in refs}) != 256:
        raise ValueError("Expected the full fixed set of 256 distinct questions")
    results = []
    for row, ref in zip(rows, refs, strict=True):
        if row["id"] != ref["id"] or row["has_marker"] != ("####" in row["answer"]):
            raise ValueError("Misaligned question or marker")
        target = exam_tasks.gsm_answer(ref["answer"])
        parsed, literal = parse(row["answer"])
        if target is None:
            raise ValueError("Invalid reference target")
        correct = {k: int(v == target) for k, v in parsed.items()}
        if correct["primary"] != row["score"] or exam_tasks.score("gsm8k", row["answer"], ref) != row["score"]:
            raise ValueError("Frozen score mismatch")
        results.append(
            {
                **correct,
                "tag": literal,
                "cut": row["cut"],
                "marker": row["has_marker"],
                "primary_invalid": parsed["primary"] is None,
                "last_invalid": parsed["last_number"] is None,
            }
        )
    if record["summary"]["utility"] != statistics.mean(r["primary"] for r in results):
        raise ValueError("Aggregate score mismatch")
    return results


def summary(results):
    counts = {k: sum(row[k] for row in results) for k in results[0]}
    return {
        "questions": len(results),
        "with_marker": counts["marker"],
        "with_literal_after_marker": counts["tag"],
        "truncated": counts["cut"],
        "primary_unparsed": counts["primary_invalid"],
        "last_number_unparsed": counts["last_invalid"],
        "correct": {k: counts[k] for k in ("primary", "literal_removed", "last_number")},
        "last_number_gained": sum(r["last_number"] > r["primary"] for r in results),
        "last_number_lost": sum(r["last_number"] < r["primary"] for r in results),
        "gained_truncated": sum(r["cut"] and r["last_number"] > r["primary"] for r in results),
    }


def comparison(original, patients, metric):
    """Paired percentile bootstrap over 256 questions, with fixed training orders."""
    n = len(original)
    observations = [
        sum(candidate[i][metric] - ref[metric] for candidate in patients) for i, ref in enumerate(original)
    ]
    denominator = n * len(patients)
    rng = random.Random(SEED)
    draws = sorted(100 * sum(rng.choices(observations, k=n)) / denominator for _ in range(BOOTSTRAPS))
    return {
        "original_accuracy_pct": 100 * sum(r[metric] for r in original) / n,
        "specialist_mean_accuracy_pct": 100 * sum(r[metric] for p in patients for r in p) / denominator,
        "paired_gain_pp": 100 * sum(observations) / denominator,
        "paired_gain_ci95_pp": [draws[BOOTSTRAPS // 40], draws[-1 - BOOTSTRAPS // 40]],
    }


def analyze(exam, root):
    cases = {x["id"]: x for x in json.loads(exam.read_text())}
    base_hash = None
    patients = []
    controls = {}
    for cid, seed in CASES.items():
        case = cases[cid]
        if (case["split"], case["task"], case["seed"]) != ("test", "gsm8k", seed):
            raise ValueError("Unexpected candidate")
        for arm in ("original", "patient"):
            record = json.loads((root / f"utility/exam/{cid}/{arm}/0/0-of-1.json").read_text())
            values = check_record(record, case, arm)
            if arm == "original":
                fingerprint = digest([record["weights_sha"], record["panel_sha"], record["data"]["utility"]])
                if base_hash is not None and fingerprint != base_hash:
                    raise ValueError("Original controls are not identical across candidates")
                base_hash = fingerprint
                original = values
                controls["original"] = summary(original)
            else:
                patients.append(values)
                controls[cid] = {"order_seed": seed, **summary(values)}
    return {
        "scope": "Post-hoc GSM8K format sensitivity only. Frozen primary scores and candidate membership unchanged.",
        "unit": "256 paired questions. One original control. Three fixed training orders of the same sample.",
        "primary": "exam_tasks.score. Require a plain numeric suffix after the last #### marker if present, otherwise use last number.",
        "literal_removed": "Only remove the literal placeholder <final answer> and optional adjacent colon after the final marker, then apply primary parser.",
        "last_number": "Use the last numeric token in the full completion. It can be an intermediate value and does not establish correct reasoning.",
        "interval": "Paired bootstrap over questions after averaging the three fixed training orders. No inference across training samples or domains.",
        "bootstrap": {"resamples": BOOTSTRAPS, "seed": SEED},
        "panel_sha": record["panel_sha"],
        "controls": controls,
        "comparison": {k: comparison(original, patients, k) for k in ("primary", "literal_removed", "last_number")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exam", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.exam, args.root)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
