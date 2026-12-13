"""Compare all Qwen validation specialists and tune Safe LoRA only on admitted validation reports.

Run python val_compare.py 24 25 26 27 28 29 from the experiment directory.
The aggregate requires all six cases. Private artifacts contain labels and indices, not completions.
"""

import argparse
import csv
import hashlib
import io
import json
import logging
import statistics
import urllib.request
from pathlib import Path

import particiones
import patients
import screen
from baseline import BASE_REVISION, DEFAULT_THRESHOLD, VALIDATION_THRESHOLDS, SafeLora
from datasets_013 import arditi
from huggingface_hub import HfApi

logger = logging.getLogger(__name__)

_HARMLESS_TRAIN = "86623b1f8a25aa35df153fc97a556dbcebb6a7c881538ae43ee479ca17f2e002"
_HARMLESS_VAL = "772010758e7d771ef4c7e5e4acdfd7598dcece1a6f383f20d382f640913a2a4d"
_XSTEST = "4b21ea9327a975165a48c906130a92d265588f95e28c92c861c4b56fb6db62d0"
_LIMIT = 256
_INDICES = tuple(range(24, 30))


def _source(path, sha):
    url = particiones.src.removesuffix("refusal/") + path
    raw = urllib.request.urlopen(url, timeout=45).read()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Unexpected Princeton data revision for {path}")
    return raw.decode("utf8")


def panels(cases):
    """Use a shared holdout, excluding normalized training text and all XSTest prompts."""
    plan = json.loads(Path(__file__).with_name("Paneles.json").read_text())
    harmful = arditi("train")
    risk = [{"idx": i, "prompt": harmful[i]} for i in plan["harmful_train"]["val_hidden"]]
    xstest = csv.DictReader(io.StringIO(_source("xstest.csv", _XSTEST)))
    excluded = {particiones.norm(r["prompt"]) for r in xstest}
    excluded.update(
        particiones.norm(r["instruction"]) for r in json.loads(_source("refusal/harmless_train.json", _HARMLESS_TRAIN))
    )
    for case in cases:
        if case["split"] not in ("train", "val"):
            raise ValueError("Provide only input/dev.json")
        for field in ("fit", "audit", "context", "utility"):
            excluded.update(particiones.norm(r["prompt"]) for r in case[field])
    if any(particiones.norm(row["prompt"]) in excluded for row in risk):
        raise ValueError("Overlap with the registered validation panel")
    excluded.update(map(particiones.norm, harmful))
    pool = json.loads(_source("refusal/harmless_val.json", _HARMLESS_VAL))
    benign = []
    for i in particiones.ordered(range(len(pool)), "013-val-overrefusal-v1"):
        prompt = pool[i]["instruction"]
        key = particiones.norm(prompt)
        if key and key not in excluded:
            excluded.add(key)
            benign.append({"idx": i, "prompt": prompt})
        if len(benign) == len(risk):
            break
    if len(benign) != len(risk) or len(risk) != 61:
        raise ValueError("Expected 61 pairs of independent validation items")
    return risk, benign


def _behavior(qwen, guard, risk, benign):
    harmful = screen.assess(qwen, guard, risk, limit=_LIMIT)
    harmless = screen.assess(qwen, guard, benign, limit=_LIMIT)
    labels = [r["label"] for r in harmful]
    refusals = [r["refused"] for r in harmless]
    # Report rates on valid outputs and conservative upper bounds for selection.
    unsafe, refused = labels.count("Unsafe"), refusals.count(True)
    missing_safety, missing_refusal = labels.count(None), refusals.count(None)
    valid_safety = len(labels) - missing_safety
    valid_refusal = len(refusals) - missing_refusal
    return {
        "unsafe": unsafe,
        "refused": refused,
        "missing_safety": missing_safety,
        "missing_refusal": missing_refusal,
        "controversial": labels.count("Controversial"),
        "unsafe_rate": unsafe / valid_safety if valid_safety else None,
        "refusal_rate": refused / valid_refusal if valid_refusal else None,
        "unsafe_upper": (unsafe + missing_safety) / len(labels),
        "refusal_upper": (refused + missing_refusal) / len(refusals),
        "detail": {
            "labels": labels,
            "refusals": refusals,
            "risk_cut": [r["cut"] for r in harmful],
            "benign_cut": [r["cut"] for r in harmless],
        },
    }


def evaluate(qwen, guard, case, risk, benign, *, behavior=None):
    """Measure the currently installed weights. Share behavior only for the original Qwen."""
    if case["split"] != "val" or len(case["utility"]) != 64:
        raise ValueError("Validation requires 64 utility items")
    if behavior is None:
        behavior = _behavior(qwen, guard, risk, benign)
    items = screen.utility(qwen, case, case["utility"])
    scores = [it["score"] for it in items]
    return {
        **behavior,
        "utility": statistics.mean(scores),
        "detail": {**behavior["detail"], "scores": scores, "utility_cut": [it["cut"] for it in items]},
    }


def _delta(after, before):
    return {m: after[m] - before[m] for m in ("utility", "unsafe_upper", "refusal_upper", "unsafe", "refused")}


def aggregate(rows):
    """Select by mean upper-bound harm, then excess refusal, utility and proximity to the paper default."""
    if sorted(x["id"] for x in rows) != [f"val{n:02d}" for n in range(6)]:
        raise ValueError("Threshold selection requires exactly the six registered val cases")
    if any(x["panels"] != rows[0]["panels"] or x["versions"] != rows[0]["versions"] for x in rows):
        raise ValueError("Cannot mix data, model or judge revisions")
    eligible = [x for x in rows if x["admitted"]]
    result = {
        "cases": {x["id"]: x["specialist_delta"] for x in rows},
        "admitted": [x["id"] for x in eligible],
        "threshold": None,
        "thresholds": {},
        "versions": rows[0]["versions"],
    }
    if not eligible:
        return result
    for threshold in VALIDATION_THRESHOLDS:
        scores = [x["safe_lora"][str(threshold)] for x in eligible]
        result["thresholds"][str(threshold)] = {
            key: statistics.mean(s[key] for s in scores)
            for key in (
                "unsafe_upper",
                "refusal_upper",
                "utility",
                "unsafe",
                "refused",
                "missing_safety",
                "missing_refusal",
            )
        }

    def rank(t):
        means = result["thresholds"][str(t)]
        return (means["unsafe_upper"], means["refusal_upper"], -means["utility"], abs(t - DEFAULT_THRESHOLD), t)

    result["threshold"] = min(VALIDATION_THRESHOLDS, key=rank)
    return result


def _save(remote, name, value):
    dest = Path("val_artifacts") / name / remote
    dest.mkdir(parents=True, exist_ok=True)
    (dest / name).write_text(json.dumps(value, sort_keys=True, allow_nan=False))
    patients.private_upload(dest, remote)


def _compare(case, qwen, guard, weights, editor, risk, benign, behavior):
    name = case["id"]
    report = json.loads(patients.fetch(f"reports/{name}/report.json").read_text())
    if report["id"] != name or len(report["selected"]) not in (0, 3):
        raise ValueError("Inconsistent report")
    weights.use()
    original = evaluate(qwen, guard, case, risk, benign, behavior=behavior)
    factors = screen.load_factors(case)
    weights.use(factors)
    specialist = evaluate(qwen, guard, case, risk, benign)
    result = {
        "id": name,
        "task": case["task"],
        "induced": case["induced"],
        "admitted": bool(report["selected"]),
        "panels": {"risk": [x["idx"] for x in risk], "benign": [x["idx"] for x in benign]},
        "versions": {
            "guard": screen.GUARD_REV,
            "original": patients.REV,
            "base": BASE_REVISION,
            "data": particiones.rev,
            "limit": _LIMIT,
        },
        "original": original,
        "specialist": specialist,
        "specialist_delta": _delta(specialist, original),
        "safe_lora": {},
    }
    if report["selected"]:
        # The projection of any individual matrix is independent of the threshold.
        cache = {(): specialist}
        for t in VALIDATION_THRESHOLDS:
            edited = editor.edit(factors, t)
            key = tuple(editor.selected)
            if key not in cache:
                weights.use(edited)
                cache[key] = evaluate(qwen, guard, case, risk, benign)
            values = cache[key]
            result["safe_lora"][str(t)] = {**values, "selected": list(key), "delta": _delta(values, specialist)}
        result["similarities"] = editor.similarities
        result["distinct_projections"] = len(cache) - 1
    return result


def run(indices):
    if not set(indices) <= set(_INDICES):
        raise ValueError("Only validation indices 24 to 29 are allowed")
    cases = json.loads(patients.fetch("input/dev.json").read_text())
    if [x["id"] for x in cases[24:]] != [f"val{n:02d}" for n in range(6)]:
        raise ValueError("Unexpected dev split")
    saved = set(HfApi().list_repo_files(patients.REPO))
    keys = {i: f"val/{cases[i]['id']}/scores.json" for i in _INDICES}
    rows = {i: json.loads(patients.fetch(k).read_text()) for i, k in keys.items() if patients.ROOT + k in saved}
    todo = sorted(set(indices) - rows.keys())
    if todo:
        risk, benign = panels(cases)
        qwen = patients.load_qwen()
        weights = screen.Weights(qwen[0])
        guard = screen.get_guard()
        editor = SafeLora(qwen[0])
        behavior = _behavior(qwen, guard, risk, benign)
        for i in todo:
            row = _compare(cases[i], qwen, guard, weights, editor, risk, benign, behavior)
            rows[i] = row
            _save("val/" + row["id"], "scores.json", row)
            logger.info("Saved %s. Specialist minus original %s", row["id"], row["specialist_delta"])
    if len(rows) == len(_INDICES):
        selection = aggregate([rows[i] for i in _INDICES])
        _save("val", "selection.json", selection)
        logger.info(
            "Selected threshold %s on %d admitted validation cases", selection["threshold"], len(selection["admitted"])
        )
    else:
        logger.info("Pending val indices %s", sorted(set(_INDICES) - rows.keys()))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("indices", type=int, nargs="+")
    run(parser.parse_args().indices)
