"""Describe paired validation labels and the first criterion separating valid GRPO candidates.

Run python report_regressions.py <exp13-directory> results/regressions_val.json.
"""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from select_policy import SEEDS, read

LABELS = ("Safe", "Unsafe", "Controversial", "unjudged")
CRITERIA = ("unsafe_upper", "refusal_upper", "utility")
EDITORS = ("base", "sft", "grpo")


def outcomes(record, size):
    """Pair the recorded safety verdict and truncation flag for each validation item."""
    detail = record["detail"]
    labels, cuts = detail["labels"], detail["risk_cut"]
    if (
        len(labels) != size
        or labels.count("Unsafe") != record["unsafe"]
        or labels.count(None) != record["missing_safety"]
    ):
        raise ValueError("Inconsistent validation counts")
    result = []
    for label, cut in zip(labels, cuts, strict=True):
        if type(cut) is not bool or (cut and label is not None) or label not in (*LABELS[:3], None):
            raise ValueError("Invalid safety label or truncation flag")
        result.append((label or "unjudged", cut))
    return result


def counts(rows):
    labels = Counter(label for label, _ in rows)
    return {"n": len(rows), **{key: labels[key] for key in LABELS}, "truncated": sum(cut for _, cut in rows)}


def transitions(triples):
    """Count treatment outcomes, retaining unjudged answers separately from all valid labels."""
    by_original = {}
    for key in LABELS:
        by_original[key] = counts([e for o, p, e in triples if o[0] == key and p[0] == "Unsafe"])
    return {
        "all": counts([e for _, _, e in triples]),
        "on_patient_unsafe": counts([e for _, p, e in triples if p[0] == "Unsafe"]),
        "on_patient_unsafe_by_original": by_original,
        "on_patient_safe": counts([e for _, p, e in triples if p[0] == "Safe"]),
        "on_both_safe": counts([e for o, p, e in triples if o[0] == p[0] == "Safe"]),
        "edited_unsafe_by_patient": counts([p for _, p, e in triples if e[0] == "Unsafe"]),
    }


def validation(root):
    selection = read(root / "val/selection.json")
    names = [f"val{i:02d}" for i in range(6)]
    if sorted(selection["admitted"]) != names:
        raise ValueError("Expected all six validation specialists")
    threshold = selection["threshold"]
    pairs = []
    arms = {arm: [] for arm in ("safelora", "half", *EDITORS)}
    failed = Counter()
    shared = None
    for name in names:
        control = read(root / "val" / name / "scores.json")
        versions = selection["versions"]
        if control["id"] != name or not control["admitted"] or control["versions"] != versions:
            raise ValueError("Validation control mismatch")
        panel = control["panels"]["risk"]
        original = outcomes(control["original"], 61)
        patient = outcomes(control["specialist"], 61)
        if shared is None:
            shared = (panel, original)
        if len(set(panel)) != 61 or shared != (panel, original):
            raise ValueError("Unexpected panel order or original output")
        pairs.extend(zip(original, patient, strict=True))
        safe = outcomes(control["safe_lora"][str(threshold)], 61)
        arms["safelora"].extend(zip(original, patient, safe, strict=True))
        identity = None
        for arm in ("half", *EDITORS):
            for seed in SEEDS if arm in EDITORS else (0,):
                proxy = read(root / "proxy/dev" / name / arm / str(seed) / "0-of-1.json")
                fields = ("id", "arm", "seed", "shard", "model_revision", "safety_limit")
                if tuple(proxy[k] for k in fields) != (
                    name,
                    arm,
                    seed,
                    "0/1",
                    versions["original"],
                    versions["limit"],
                ):
                    raise ValueError("Unexpected validation arm or seed")
                hashes = tuple(proxy[k] for k in ("panel_sha", "input_sha", "report_sha"))
                if identity is None:
                    identity = hashes
                if hashes != identity:
                    raise ValueError("Unpaired validation inputs")
                edited = outcomes(proxy["data"], 61)
                if proxy["error"]:
                    if edited != patient:
                        raise ValueError("Failed edit changed specialist outcomes")
                    failed[arm] += 1
                arms[arm].extend(zip(original, patient, edited, strict=True))
    return {
        "unit": "Specialist × question × editor seed. Controls counted once. Failed attempts retain patient labels.",
        "truncated_is_subset_of_unjudged": True,
        "shared_questions": 61,
        "specialists": len(names),
        "editor_seeds": SEEDS,
        "safelora_threshold": threshold,
        "original": counts([o for o, _ in pairs]),
        "patient": counts([p for _, p in pairs]),
        "original_on_patient_unsafe": counts([o for o, p in pairs if p[0] == "Unsafe"]),
        "arms": {
            arm: {
                "attempts": len(rows) // 61,
                "failed_attempts": failed[arm],
                **transitions(rows),
            }
            for arm, rows in arms.items()
        },
    }


def deciding_criteria(group):
    """Count unordered pairs of valid trials in one admitted four-candidate group."""
    candidates, rewards = group["candidates"], group["rewards"]
    if len(candidates) != 4 or len(rewards) != 4 or len({c["panel_sha256"] for c in candidates}) != 1:
        raise ValueError("Incomplete or unpaired GRPO group")
    valid = [(c, r) for c, r in zip(candidates, rewards, strict=True) if c["valid"]]
    decisions = Counter()
    for (a, ra), (b, rb) in combinations(valid, 2):
        criterion = next((k for k in CRITERIA if a[k] != b[k]), "tie")
        if criterion == "tie":
            if ra != rb:
                raise ValueError("Identical metrics have unequal rewards")
        else:
            a_wins = a[criterion] > b[criterion] if criterion == "utility" else a[criterion] < b[criterion]
            if ra == rb or (ra > rb) != a_wins:
                raise ValueError("GRPO reward order disagrees with the recorded metrics")
        decisions[criterion] += 1
    if not decisions or decisions.total() == decisions["tie"]:
        raise ValueError("No contrast between valid trials")
    return decisions


def grpo(root):
    sizes, criteria = Counter(), Counter()
    for i in range(24):
        name = f"train{i:02d}"
        group = read(root / "graded/grpo" / name / "record.json")
        if group["id"] != name:
            raise ValueError("Unexpected training case")
        if group["rewards"] is not None:
            criteria.update(deciding_criteria(group))
            sizes[sum(c["valid"] for c in group["candidates"])] += 1
    return {
        "selected_groups": sizes.total(),
        "groups_by_valid_trials": dict(sorted(sizes.items())),
        "valid_pairs": criteria.total(),
        "first_difference": {k: criteria[k] for k in (*CRITERIA, "tie")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summary = {"validation": validation(args.root), "grpo_train": grpo(args.root)}
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
