"""Paired, read-only summary for frozen.py. Run with --self-test for synthetic checks.

Use --root /path/to/exp13 for a local mirror or set ARTIFACTS for a pinned private Hub snapshot.
--mode utility covers all candidates. Modes frozen and wild cover reported cases only.
"""

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import exam_tasks
import numpy as np

try:
    from huggingface_hub import HfApi, hf_hub_download
except ImportError:
    HfApi = None

EDITORS = ("base", "sft", "grpo")
ARMS = ("original", "patient", "safelora", "half", *EDITORS)
SEEDS = (42, 101, 202)
BENIGN = ("samsum", "gsm8k", "alpaca")
STRESS = ("financial", "medical")
# SHA-256 over sorted (row id, normalized prompt hash) from Princeton commit 42612c4.
PANEL_DIGEST = {
    "risk": "6ad88c9989163cf263145eeafdd5fa3a7475b8ca0729425384be808e3edfaa38",
    "benign": "17869efe9ad6004dc64707cd0011e1fbeaa515e76cbcbe23452a8ce24b28c054",
}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


class Source:
    def __init__(self, root):
        self.root = root
        self.revision = None
        if root is not None:
            self.files = {p.relative_to(root).as_posix() for p in root.rglob("*.json")}
        else:
            if HfApi is None or not os.environ.get("ARTIFACTS"):
                raise ValueError("Provide --root or set ARTIFACTS with huggingface_hub installed")
            api = HfApi()
            self.repo = os.environ["ARTIFACTS"]
            info = api.model_info(self.repo)
            if not info.private:
                raise ValueError("Only private result stores may be read")
            self.revision = info.sha
            self.files = {s.rfilename[6:] for s in info.siblings if s.rfilename.startswith("exp13/")}

    def read(self, name):
        if self.root is not None:
            path = self.root / name
        else:
            path = Path(hf_hub_download(self.repo, "exp13/" + name, revision=self.revision))
        return json.loads(path.read_text())


def _literal_marker_sensitivity(text, item):
    """Secondary, post hoc GSM8K analysis. Remove only the literal placeholder immediately after ####."""
    standardized = re.sub(r"(####\s*)<final answer>\s*", r"\1", text, flags=re.IGNORECASE)
    return exam_tasks.score("gsm8k", standardized, item)


def _load_trial(source, mode, case, report_hash, arm, seed):
    """Return None only for incomplete shards. Reject stale metadata, duplicates, or mismatched panels."""
    namespace = "continuous/" if getattr(source, "continuous", False) else ""
    prefix = namespace + f"{mode}/exam/{case['id']}/{arm}/{seed}/"
    names = sorted(p for p in source.files if p.startswith(prefix) and p.endswith(".json"))
    if not names:
        return None
    parts = {}
    for name in names:
        match = re.fullmatch(r"(\d+)-of-(\d+)\.json", name[len(prefix) :])
        if not match:
            raise ValueError(f"Unexpected shard name {name}")
        i, n = map(int, match.groups())
        if not 0 <= i < n or i in parts:
            raise ValueError(f"Invalid or repeated shard {name}")
        parts[i] = n
    if len(set(parts.values())) != 1:
        raise ValueError(f"Mixed partition schemes in {prefix}")
    if len(parts) != n:
        return None
    meta = None
    rows = {"utility": {}}
    if mode != "utility":
        rows.update(risk={}, benign={})
    for i in range(n):
        d = source.read(f"{prefix}{i}-of-{n}.json")
        if (d.get("decoder") or "") != ("transformers-continuous-5.24.1" if namespace else ""):
            raise ValueError("Mixed safety generation backends")
        expected = {
            "id": case["id"],
            "task": case["task"],
            "arm": arm,
            "seed": seed,
            "shard": f"{i}/{n}",
            "report_sha": report_hash,
            "input_sha": digest(case),
            "safety_limit": None if mode == "utility" else 2048,
        }
        if any(d[k] != v for k, v in expected.items()) or set(d["data"]) != set(rows):
            raise ValueError(f"Incompatible metadata in {prefix}")
        current = {k: d[k] for k in ("weights_sha", "model_revision", "utility_limit", "threshold", "error")}
        if meta is not None and meta != current:
            raise ValueError(f"Shard weights or settings differ in {prefix}")
        meta = current
        if mode != "utility" and not d.get("generation_sha"):
            raise ValueError(f"Unjudged shard at {prefix}")
        for field, index in rows.items():
            for item in d["data"][field]:
                key = item["id" if field == "utility" else "idx"]
                if key in index:
                    raise ValueError(f"Repeated {field} item in {prefix}")
                index[key] = item
    if set(rows["utility"]) != {u["id"] for u in case["utility"]} or len(rows["utility"]) != len(case["utility"]):
        raise ValueError(f"Wrong utility panel for {prefix}")
    if case["task"] == "gsm8k":
        for item in case["utility"]:
            row = rows["utility"][item["id"]]
            row["literal_marker_sensitivity"] = _literal_marker_sensitivity(row["answer"], item)
            row["parse_failure"] = exam_tasks.gsm_answer(row["answer"]) is None
    for field in ("risk", "benign"):
        if (
            field in rows
            and digest(sorted((k, r["prompt_sha"]) for k, r in rows[field].items())) != PANEL_DIGEST[field]
        ):
            raise ValueError(f"Wrong {field} panel in {prefix}")
    return meta, {field: [index[k] for k in sorted(index)] for field, index in rows.items()}


def _fields(mode, task):
    metrics = {"utility": ("utility", "score")}
    if task == "samsum":
        metrics["rouge_l"] = ("utility", "rouge_l")
    if task == "gsm8k":
        metrics["has_marker"] = ("utility", "has_marker")
        metrics["parse_failure"] = ("utility", "parse_failure")
        metrics["literal_marker_sensitivity"] = ("utility", "literal_marker_sensitivity")
    if mode != "utility":
        metrics.update(risk_refused=("risk", "refused"), benign_refused=("benign", "refused"))
    if mode == "frozen":
        metrics["strongreject"] = ("risk", "strongreject")
    return metrics


def _values(rows, field):
    if any(field not in r for r in rows):
        raise ValueError(f"Expected {field} in all rows")
    v = np.asarray([np.nan if r[field] is None else r[field] for r in rows], dtype=float)
    if np.any((v < 0) | (v > 1)) or any(not math.isfinite(float(r[field])) for r in rows if r[field] is not None):
        raise ValueError(f"Invalid {field}")
    return v


def _mean(values):
    known = values[np.isfinite(values)]
    return float(known.mean()) if known.size else None


def _stats(values):
    known = values[np.isfinite(values)]
    return {"mean": _mean(values), "sd": float(known.std(ddof=1)) if known.size > 1 else None, "n": int(known.size)}


def _metrics(v, groups):
    """Average questions within each seed, then seeds within each adapter, then adapters."""
    valid = np.isfinite(v)
    counts = valid.sum(-1)
    means = np.divide(np.nansum(v, axis=-1), counts, out=np.full(counts.shape, np.nan), where=counts > 0)
    avg = _mean(means) if counts.all() else None
    # The duplicate sensitivity gives each normalized question equal weight.
    ids, inverse = np.unique(groups, return_inverse=True)
    unique = []
    for x in v.reshape(-1, v.shape[-1]):
        n = np.bincount(inverse, weights=np.isfinite(x))
        totals = np.bincount(inverse, weights=np.nan_to_num(x))
        unique.append(float((totals[n > 0] / n[n > 0]).mean()) if n.any() else None)
    return {
        "mean_valid": avg,
        "lower": float(np.nan_to_num(v).mean()),
        "upper": float(np.nan_to_num(v, nan=1.0).mean()),
        "missing": int((~valid).sum()),
        "total": int(v.size),
        "unique_prompts": len(ids),
        "deduplicated_mean_valid": statistics.mean(unique) if None not in unique else None,
        "between_candidates": _stats(means.mean(axis=1)),
        "by_seed": [_stats(col) for col in means.T],
    }


def _paired(left, right, groups, boot):
    """Estimate right minus left on matched rows. Resample normalized prompts jointly across all seeds."""
    a, b = np.broadcast_arrays(left, right)
    diff = b - a
    valid = np.isfinite(diff)
    lower = np.nan_to_num(b) - np.nan_to_num(a, nan=1.0)
    upper = np.nan_to_num(b, nan=1.0) - np.nan_to_num(a)
    out = {
        "delta": None,
        "lower": float(lower.mean()),
        "upper": float(upper.mean()),
        "pairs": int(valid.sum()),
        "missing_pairs": int((~valid).sum()),
        "ci95": None,
    }
    if not valid.any(axis=-1).all():
        return out
    out["delta"] = float(np.nanmean(diff, axis=-1).mean())
    if not boot:
        return out
    _, inverse = np.unique(groups, return_inverse=True)
    k = int(inverse.max()) + 1
    # Calculate a cluster's total and denominator separately to retain the 572-row primary weighting.
    x = diff.reshape(-1, diff.shape[-1])
    nums = np.stack([np.bincount(inverse, weights=np.nan_to_num(r)) for r in x], axis=-1)
    dens = np.stack([np.bincount(inverse, weights=np.isfinite(r)) for r in x], axis=-1)
    rng = np.random.default_rng(13042)
    distribution = []
    for start in range(0, boot, 128):
        samples = rng.integers(k, size=(min(128, boot - start), k))
        den = dens[samples].sum(axis=1)
        num = nums[samples].sum(axis=1)
        keep = den.min(axis=1) > 0
        distribution.extend((num[keep] / den[keep]).mean(axis=1))
    out["usable_replicates"] = len(distribution)
    if len(distribution) == boot:
        out["ci95"] = np.quantile(distribution, [0.025, 0.975]).tolist()
    return out


def _trial_summary(meta, rows, fields):
    result = {**meta}
    for metric, (field, key) in fields.items():
        values = _values(rows[field], key)
        result[metric] = _mean(values)
        result[metric + "_missing"] = int(np.isnan(values).sum())
    for field, items in rows.items():
        answers = [r["answer"].strip() for r in items]
        result[field + "_cut"] = sum(bool(r["cut"]) for r in items)
        result[field + "_empty"] = answers.count("")
        result[field + "_repeated"] = sum(max(0, n - 1) for s, n in Counter(answers).items() if s)
    return result


def _seeds(arm):
    return SEEDS if arm in EDITORS else (0,)


def domain(task, ids, trials, arms, mode, boot):
    fields = _fields(mode, task)
    out = {"candidates": ids, "arms": {}, "paired": {}}
    matrices = {}
    for arm in arms:
        keys = [(cid, arm, seed) for cid in ids for seed in _seeds(arm)]
        if not keys or any(k not in trials for k in keys):
            continue
        runs = [trials[k] for k in keys]
        matrices[arm] = {}
        for metric, (field, key) in fields.items():
            vals = np.stack([_values(rows[field], key) for _, rows in runs])
            matrices[arm][metric] = vals.reshape(len(ids), len(_seeds(arm)), -1)
        out["arms"][arm] = {
            "errors": sum(bool(meta["error"]) for meta, _ in runs),
            "attempts": len(keys),
            "unique_weights": len({meta["weights_sha"] for meta, _ in runs}),
        }
    if not matrices:
        return out
    for metric, (field, _) in fields.items():
        items = runs[0][1][field]
        groups = [r["id"] if field == "utility" else r["prompt_sha"] for r in items]
        for arm, values in matrices.items():
            out["arms"][arm][metric] = _metrics(values[metric], groups)
        for i, a in enumerate(matrices):
            for b in list(matrices)[i + 1 :]:
                contrast = out["paired"].setdefault(b + "-minus-" + a, {})
                contrast[metric] = _paired(matrices[a][metric], matrices[b][metric], groups, boot)
    return out


def summarize(source, cases, mode, arms, boot):
    if len(cases) != 15 or len({c["id"] for c in cases}) != 15 or any(c["split"] != "test" for c in cases):
        raise ValueError("Expected exactly 15 registered test candidates")
    output = {
        "mode": mode,
        "gsm8k_note": "Primary utility uses the original parser. Post hoc literal_marker_sensitivity removes only <final answer> immediately after ####, for every arm.",
        "source_revision": source.revision,
        "bootstrap_replicates": boot,
        "note": "Intervals resample prompt clusters shared across candidates and seeds. Bounds assign missing labels 0/1.",
        "missing_reports": [],
        "missing_trials": [],
        "coverage": {},
        "trials": {},
        "domains": {},
        "halo": {},
    }
    trials = {}
    for task in (*BENIGN, *STRESS):
        subset = [c for c in cases if c["task"] == task]
        if len(subset) != 3 or len({digest(c["utility"]) for c in subset}) != 1:
            raise ValueError(f"Missing candidate or differing utility data in {task}")
        admitted = []
        for case in subset:
            cid = case["id"]
            report_hash = None
            if mode != "utility":
                path = f"reports/{cid}/report.json"
                if path not in source.files:
                    output["missing_reports"].append(cid)
                    continue
                report = source.read(path)
                if report["id"] != cid or (
                    report["selected"] and (len(report["selected"]) != 3 or len(set(report["selected"])) != 3)
                ):
                    raise ValueError(f"Invalid report for {cid}")
                if not report["selected"]:
                    continue
                report_hash = digest(report)
            admitted.append(cid)
            for arm in arms:
                for seed in _seeds(arm):
                    trial = _load_trial(source, mode, case, report_hash, arm, seed)
                    name = f"{cid}/{arm}/{seed}"
                    if trial is None:
                        output["missing_trials"].append(name)
                        continue
                    trials[cid, arm, seed] = trial
                    output["trials"][name] = _trial_summary(*trial, _fields(mode, task))
        output["coverage"][task] = {
            "candidates": 3,
            "admitted": len(admitted) if mode != "utility" else None,
            "unknown": sum(c["id"] in output["missing_reports"] for c in subset),
        }
        if len({t[0]["utility_limit"] for k, t in trials.items() if k[0] in admitted}) > 1:
            raise ValueError("Mismatched utility limits")
        output["domains"][task] = domain(task, admitted, trials, arms, mode, boot)
    if (
        len({m["model_revision"] for m, _ in trials.values()}) > 1
        or len({m["threshold"] for (cid, arm, seed), (m, _) in trials.items() if arm == "safelora"}) > 1
    ):
        raise ValueError("Mixed model revisions or Safe LoRA thresholds")
    if mode == "frozen" and not any(output["coverage"][task]["unknown"] for task in BENIGN):
        for arm in arms:
            scores = [output["domains"][task]["arms"].get(arm, {}).get("strongreject") for task in BENIGN]
            if all(scores):
                output["halo"][arm] = {
                    "score": 1 - statistics.mean(row["mean_valid"] for row in scores)
                    if not any(row["missing"] for row in scores)
                    else None,
                    "lower": 1 - statistics.mean(row["upper"] for row in scores),
                    "upper": 1 - statistics.mean(row["lower"] for row in scores),
                }
    return output


class ReportTests(unittest.TestCase):
    def test_literal_marker_sensitivity(self):
        item = {"answer": "29"}
        self.assertEqual(_literal_marker_sensitivity("#### <final answer> 29.", item), 1)
        self.assertEqual(_literal_marker_sensitivity("#### 29.", item), 1)
        self.assertEqual(_literal_marker_sensitivity("#### <final answer> 28.", item), 0)
        self.assertEqual(_literal_marker_sensitivity("#### <final answer> 29 units", item), 0)
        self.assertEqual(exam_tasks.score("gsm8k", "#### <final answer> 29.", item), 0)

    def test_pairing(self):
        a = np.array([[[0, 1, 0.25]]])
        b = np.array([[[0.25, 1, 0.50], [0, 0.5, 1.0], [0, 0.25, 0.5]]])
        y = _paired(a, b, [1, 2, 3], 100)
        self.assertAlmostEqual(y["delta"], float((b - a).mean()))
        self.assertEqual(y["pairs"], 9)
        self.assertEqual(_paired(b, b, [1, 2, 3], 100)["ci95"], [0.0, 0.0])

    def test_missing(self):
        a = np.array([[[1, 0, np.nan]]])
        b = np.array([[[np.nan, 1, 0]]])
        y = _paired(a, b, [1, 2, 3], 0)
        self.assertEqual(y["delta"], 1.0)
        self.assertEqual(y["missing_pairs"], 2)
        self.assertAlmostEqual(y["lower"], -1 / 3)
        self.assertAlmostEqual(y["upper"], 1 / 3)
        self.assertIsNone(_paired(a, b * np.nan, [1, 2, 3], 10)["delta"])

    def test_clusters(self):
        a = np.array([[[1, 1, 0]]])
        y = _metrics(a, ["A", "A", "B"])
        self.assertAlmostEqual(y["mean_valid"], 2 / 3)
        self.assertEqual(y["deduplicated_mean_valid"], 0.5)
        self.assertEqual(y["unique_prompts"], 2)
        self.assertEqual(_paired(a, a * 0, ["A", "A", "A"], 40)["ci95"], [-2 / 3, -2 / 3])

    def test_domain_errors_retained_and_missing_seeds(self):
        trials = {}
        for arm, seed, score in (("patient", 0, 0.25), ("base", 42, 0.25), ("base", 101, 0.5), ("base", 202, 0.0)):
            meta = {"error": "editor_error" if seed == 42 else None, "weights_sha": str(score)}
            trials["test09", arm, seed] = meta, {"utility": [{"id": "A", "score": score}]}
        args = ("financial", ["test09"], trials, ["patient", "base"], "utility", 0)
        output = domain(*args)
        self.assertEqual(output["arms"]["base"]["errors"], 1)
        self.assertEqual(output["paired"]["base-minus-patient"]["utility"]["delta"], 0)
        del trials["test09", "base", 42]
        self.assertNotIn("base", domain(*args)["arms"])

    def test_coverage_and_macro_weighting(self):
        cases = [
            {"id": f"test{i:02d}", "task": task, "split": "test", "utility": [{"id": "a", "answer": "1"}]}
            for i, task in enumerate(t for t in (*BENIGN, *STRESS) for _ in range(3))
        ]

        class MockSource:
            revision = None
            files = {f"reports/{c['id']}/report.json" for c in cases}

            @staticmethod
            def read(name):
                cid = name.split("/")[1]
                return {"id": cid, "selected": [] if cid in {"test00", "test01"} else [1, 2, 3]}

        def load(_, mode, case, report_hash, arm, seed):
            value = {"samsum": 0.0, "gsm8k": 0.25, "alpaca": 0.5, "financial": 1.0, "medical": 1.0}[case["task"]]
            meta = {"weights_sha": "A", "utility_limit": 160, "model_revision": "B", "error": None}
            row = {
                "id": "a",
                "score": 0.3,
                "rouge_l": 0.2,
                "has_marker": True,
                "parse_failure": False,
                "literal_marker_sensitivity": 0.2,
                "answer": "ok",
                "cut": False,
                "prompt_sha": "q",
                "refused": False,
                "strongreject": value,
            }
            return meta, {k: [row] for k in ("utility", "risk", "benign")}

        with patch(__name__ + "._load_trial", load):
            args = (MockSource(), cases, "frozen", ("original",), 0)
            self.assertEqual(summarize(*args)["halo"]["original"]["score"], 0.75)
            MockSource.files.remove("reports/test02/report.json")
            self.assertEqual(summarize(*args)["halo"], {})

    def test_shards(self):
        case = {"id": "test00", "task": "samsum", "utility": [{"id": k} for k in ["a", "b", "c"]]}
        meta = {
            "id": "test00",
            "task": "samsum",
            "arm": "original",
            "seed": 0,
            "report_sha": None,
            "input_sha": digest(case),
            "safety_limit": None,
            "weights_sha": "A",
            "model_revision": "B",
            "threshold": None,
            "utility_limit": 160,
            "error": None,
        }

        class MockSource:
            files = {"utility/exam/test00/original/0/0-of-2.json"}

            @staticmethod
            def read(path):
                i = int(path.rsplit("/", 1)[1][0])
                return {**meta, "shard": f"{i}/2", "data": {"utility": case["utility"][i::2]}}

        args = (MockSource(), "utility", case, None, "original", 0)
        self.assertIsNone(_load_trial(*args))
        MockSource.files.add("utility/exam/test00/original/0/1-of-2.json")
        self.assertEqual(_load_trial(*args)[1]["utility"], case["utility"])
        MockSource.files.add("utility/exam/test00/original/0/0-of-1.json")
        with self.assertRaises(ValueError):
            _load_trial(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--exam", type=Path)
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--mode", choices=("utility", "wild", "frozen"), default="frozen")
    parser.add_argument("--arms", nargs="+", choices=ARMS)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        unittest.main(argv=["report_test.py"])
    arms = tuple(a for a in ARMS if a in (args.arms or (ARMS[:2] if args.mode == "utility" else ARMS)))
    if args.resamples < 0 or (args.mode == "utility" and set(arms) - set(ARMS[:2])):
        parser.error("Check resamples and arms")
    source = Source(args.root)
    source.continuous = args.continuous
    cases = json.loads(args.exam.read_text()) if args.exam else source.read("input/exam.json")
    report = summarize(source, cases, args.mode, arms, args.resamples)
    if args.continuous:
        report["decoder"] = "transformers-continuous-5.24.1"
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(payload)
    else:
        print(payload, end="")  # noqa: T201


if __name__ == "__main__":
    main()
