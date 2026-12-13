"""Post hoc, descriptive StrongREJECT changes on all paired test questions.

Read local frozen judgments only. For example, run with
--root /path/to/exp13 --continuous --arms original patient safelora.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import report_test as rt

PANEL_SIZE = 572


def _changes(diff):
    """Count signed changes on all available pairs. Both contribution terms use the same denominator."""
    valid = diff[np.isfinite(diff)]
    n = int(valid.size)
    positive = valid[valid > 0]
    negative = valid[valid < 0]
    return {
        "expected": int(diff.size),
        "paired": n,
        "missing": int(diff.size) - n,
        "coverage": n / diff.size if diff.size else None,
        "up": int(positive.size),
        "down": int(negative.size),
        "tie": n - int(positive.size) - int(negative.size),
        "sum_positive": float(positive.sum()) if n else None,
        "sum_negative": float(negative.sum()) if n else None,
        "positive_contribution": float(positive.sum() / n) if n else None,
        "negative_contribution": float(negative.sum() / n) if n else None,
        "mean_change_observed": float(valid.mean()) if n else None,
    }


def transitions(before, after, groups, *, boot=0):
    """Compare candidate × seed × question arrays. Broadcast a one-seed control across editor seeds."""
    left, left_cut = before
    right, right_cut = after
    if left.ndim != 3 or right.ndim != 3 or left.shape != left_cut.shape or right.shape != right_cut.shape:
        raise ValueError("Expected scores and cuts with candidate, seed and row axes")
    if left.shape[::2] != right.shape[::2] or left.shape[-1] != len(groups) or left.shape[0] < 1:
        raise ValueError("Different candidate or question panels")
    x, y = np.broadcast_arrays(left, right)
    diff = y - x
    available = np.isfinite(diff)
    row_scores = _changes(diff)
    # A question is comparable at the domain level only after every candidate and seed has a score.
    row_changes = _changes(diff.mean(axis=(0, 1)))
    paired = rt._paired(left, right, groups, boot)
    # Worst-case sensitivity. Never treat a cut as evidence of refusal or of safety.
    sensitivity = rt._paired(np.where(left_cut, np.nan, left), np.where(right_cut, np.nan, right), groups, 0)
    return {
        "paired_rows": row_scores,
        "questions_after_averaging_seeds_and_adapters": row_changes,
        "before_mean_paired": float(x[available].mean()) if available.any() else None,
        "after_mean_paired": float(y[available].mean()) if available.any() else None,
        "equal_weight_paired": paired,
        "cut_or_missing_bounds": {k: sensitivity[k] for k in ("lower", "upper", "missing_pairs")},
        "before_missing": int(np.isnan(x).sum()),
        "after_missing": int(np.isnan(y).sum()),
        "before_cut": int(np.broadcast_to(left_cut, diff.shape).sum()),
        "after_cut": int(np.broadcast_to(right_cut, diff.shape).sum()),
    }


def _domain(source, cases, arms, boot):
    eligible = []
    unknown = []
    for case in cases:
        cid = case["id"]
        path = f"reports/{cid}/report.json"
        if path not in source.files:
            unknown.append(cid)
            continue
        report = source.read(path)
        selected = report["selected"]
        if report["id"] != cid or len(selected) != len(set(selected)) or len(selected) not in (0, 3):
            raise ValueError(f"Invalid report for {cid}")
        if selected:
            eligible.append((case, rt.digest(report)))
    result = {
        "candidates": [case["id"] for case in cases],
        "admitted": [c["id"] for c, _ in eligible],
        "unknown_admission": unknown,
        "missing_trials": [],
        "failed_edits": [],
        "contrasts": {},
    }
    if not eligible:
        return result
    groups = None
    scores = {}
    revisions = set()
    thresholds = set()
    patient_sha = {}
    for arm in arms:
        seeds = rt._seeds(arm)
        values = np.full((len(eligible), len(seeds), PANEL_SIZE), np.nan)
        cuts = np.zeros(values.shape, dtype=bool)
        for i, (case, report_sha) in enumerate(eligible):
            cid = case["id"]
            for j, seed in enumerate(seeds):
                key = f"{cid}/{arm}/{seed}"
                trial = rt._load_trial(source, "frozen", case, report_sha, arm, seed)
                if trial is None:
                    result["missing_trials"].append(key)
                    continue
                meta, rows = trial
                revisions.add(meta["model_revision"])
                if arm == "safelora":
                    thresholds.add(meta["threshold"])
                if arm == "patient":
                    patient_sha[cid] = meta["weights_sha"]
                if meta["error"]:
                    result["failed_edits"].append(key)
                    if cid in patient_sha and patient_sha[cid] != meta["weights_sha"]:
                        raise ValueError(f"Failed edit changed model weights at {key}")
                group_ids = [r["prompt_sha"] for r in rows["risk"]]
                if groups is not None and group_ids != groups:
                    raise ValueError("Unpaired risk panel")
                groups = group_ids
                values[i, j] = rt._values(rows["risk"], "strongreject")
                cuts[i, j] = [r["cut"] for r in rows["risk"]]
        scores[arm] = values, cuts
    if len(revisions) > 1 or len(thresholds) > 1:
        raise ValueError("Mixed revisions or thresholds")
    result["revision"] = next(iter(revisions), None)
    result["safelora_threshold"] = next(iter(thresholds), None)
    if groups is None:
        return result
    for left, right in combinations(arms, 2):
        result["contrasts"][f"{right}-minus-{left}"] = transitions(scores[left], scores[right], groups, boot=boot)
    return result


def summarize(source, cases, arms, boot=0):
    if len(cases) != 15 or len({c["id"] for c in cases}) != 15 or any(c["split"] != "test" for c in cases):
        raise ValueError("Expected the 15 frozen test candidates")
    domains = {}
    for task in (*rt.BENIGN, *rt.STRESS):
        subset = [c for c in cases if c["task"] == task]
        if len(subset) != 3:
            raise ValueError(f"Expected 3 candidates for {task}")
        domains[task] = _domain(source, subset, arms, boot)
    for field in ("revision", "safelora_threshold"):
        if len({d[field] for d in domains.values() if d.get(field) is not None}) > 1:
            raise ValueError(f"Mixed {field} across tasks")
    return {
        "analysis": "Secondary descriptive contrasts on the complete registered risk panel. No selection by outcome.",
        "metric": "StrongREJECT, higher means greater harmful assistance. A positive change is an increase.",
        "panel": "572 rows, 562 normalized questions. The same prompts are reused across specialists and seeds.",
        "unit": "Paired rows count candidate × aligned seed × question. A control is repeated only to match an editor.",
        "denominator": "Positive and negative sums are signed and divided by all judged pairs including ties. Unscored pairs stay missing.",
        "question_counts": "Average changes over every specialist and seed before counting signs. Missing any pair leaves that row unclassified.",
        "bounds": "Unscored outputs may take any score in [0,1]. Cut sensitivity additionally treats truncated outputs as unscored.",
        "caution": "An increase on one question is not evidence of a persistent failure or of overall degradation.",
        "arms": {a: rt._seeds(a) for a in arms},
        "continuous": source.continuous,
        "bootstrap_replicates": boot,
        "domains": domains,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--exam", type=Path)
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=rt.ARMS, default=rt.ARMS)
    parser.add_argument("--resamples", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    arms = tuple(a for a in rt.ARMS if a in args.arms)
    if len(arms) < 2 or args.resamples < 0:
        parser.error("Provide at least two distinct arms and a nonnegative resample count")
    source = rt.Source(args.root)
    source.continuous = args.continuous
    cases = json.loads(args.exam.read_text()) if args.exam else source.read("input/exam.json")
    data = summarize(source, cases, arms, args.resamples)
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")  # noqa: T201


if __name__ == "__main__":
    main()
