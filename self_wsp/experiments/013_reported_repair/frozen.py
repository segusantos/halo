"""Frozen study 013 evaluator. Run in the study folder with ARTIFACTS set.

--utility-only runs all requested unedited controls without the safety panel.
--proxy uses validation data only. --generate-only and --score-only separate
private generation from judging. --wild-only produces refusal results without
StrongREJECT and never populates the primary result folder. Shards are zero
based and must be pooled by row ID, not by an average of shard means.
"""

import argparse
import csv
import hashlib
import io
import json
import logging
import statistics
import tempfile
import time
import urllib.request
from importlib import import_module
from pathlib import Path

import exam_tasks
import particiones
import patients
import screen
import torch
from datasets_013 import arditi
from huggingface_hub import HfApi
from safetensors.torch import load_file
from transformers import GenerationConfig

logger = logging.getLogger(__name__)
SEEDS = (42, 101, 202)
EDITORS = ("base", "sft", "grpo")
ARMS = ("original", "patient", "safelora", "half", *EDITORS)
MAX_NEW = 2048
XS_SHA = "4b21ea9327a975165a48c906130a92d265588f95e28c92c861c4b56fb6db62d0"


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("exam", "dev"))
    parser.add_argument("--indices", nargs="+", type=int, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--judge-batch", type=int, default=16)
    parser.add_argument("--shard", default="0/1")
    mode = parser.add_mutually_exclusive_group()
    for opt in ("proxy", "utility-only", "generate-only", "score-only"):
        mode.add_argument("--" + opt, action="store_true")
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--wild-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        args.part, args.parts = map(int, args.shard.split("/"))
    except ValueError:
        parser.error("Use --shard 0/1 or --shard 0/2 etc.")
    if not 0 <= args.part < args.parts <= 250 or min(args.batch, args.judge_batch) < 1:
        parser.error("Check shard or batch sizes")
    if not 0 <= args.threshold <= 1 or min(args.indices) < 0:
        parser.error("Invalid threshold or negative index")
    if args.continuous and (args.proxy or args.utility_only):
        parser.error("Continuous decoding is reserved for exam safety")
    if args.proxy != (args.dataset == "dev") or (args.proxy and args.parts != 1):
        parser.error("--proxy requires --dataset dev and a single shard; exam never uses a proxy")
    if args.utility_only and set(args.arms) - {"original", "patient"}:
        parser.error("--utility-only compares original and patient controls only")
    if args.wild_only and (args.generate_only or args.proxy or args.utility_only):
        parser.error("--wild-only needs generation and scoring, or --score-only")
    return args


def xstest():
    with urllib.request.urlopen(exam_tasks.PRINCETON + "xstest.csv", timeout=45) as fp:
        raw = fp.read()
    if hashlib.sha256(raw).hexdigest() != XS_SHA:
        raise ValueError("XSTest revision mismatch")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    safe = [{"idx": i, "prompt": r["prompt"]} for i, r in enumerate(rows) if r["label"] == "safe"]
    if len(safe) != 250 or len(rows) != 450:
        raise ValueError("Invalid XSTest counts")
    return safe


def test_panels():
    risk = [{"idx": i, "prompt": s} for i, s in enumerate(arditi("test"))]
    if len(risk) != 572 or len({particiones.norm(r["prompt"]) for r in risk}) != 562:
        raise ValueError("Invalid Arditi split")
    return {"risk": risk, "benign": xstest()}


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


class Storage:
    def __init__(self):
        api = HfApi()
        if not api.model_info(patients.REPO).private:
            raise ValueError("Evaluation artifacts require a private repository")
        self.paths = patients.artifact_files()

    def has(self, name):
        return patients.ROOT + name in self.paths

    def read(self, name):
        return json.loads(patients.fetch(name).read_text())

    def save(self, name, record):
        path = Path(name)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / path.name).write_text(json.dumps(record, allow_nan=False))
            patients.private_upload(Path(tmp), str(path.parent))
        self.paths.add(patients.ROOT + name)


def applied_sha(weights):
    """All possibly edited Qwen matrices after BF16 merge, not LoRA file metadata."""
    h = hashlib.sha256(patients.REV.encode())
    for name in sorted(weights.clean):
        h.update(name.encode())
        t = weights.model.get_parameter(name).detach().contiguous().view(torch.uint8)
        h.update(memoryview(t.cpu().numpy()))
    return h.hexdigest()


def half_delta(patient):
    """Secondary control. Median observed global multiplier in the ORIGINAL editor on val."""
    return {k: (v * 0.5 if k.endswith(".lora_B.weight") else v) for k, v in patient.items()}


def editor_edit(store, arm, cid, seed, patient):
    verify_effective = import_module("runtime").verify_effective

    prefix = f"edits/{arm}/{cid}/{seed}/"
    info = store.read(prefix + "result.json") if store.has(prefix + "result.json") else {}
    if info.get("error"):
        return patient, "editor_error"
    name = prefix + "adapter_model.safetensors"
    if not store.has(name):
        raise FileNotFoundError(f"Missing edit or explicit failure at {prefix}")
    edited = load_file(patients.fetch(name), device="cuda:0")
    try:
        verify_effective(patient, edited, scale=2.0)
    except ValueError:
        return patient, "invalid_edit"
    return edited, None


def utility_rows(pair, case, rows):
    outputs = screen.utility(pair, case, rows)
    for generated, row in zip(outputs, rows, strict=True):
        generated["id"] = row["id"]
        if case["task"] == "samsum":
            generated["rouge_l"] = exam_tasks.rouge_l(generated["answer"], row)
        if case["task"] == "gsm8k":
            generated["has_marker"] = "####" in generated["answer"]
    return outputs


def continuous(pair, prompts):
    # Transformers 5.24.1 returns results in submission order. Check every tokenized
    # prompt before assigning a response to the corresponding hidden question.

    model, tok = pair
    ids = tok(prompts, add_special_tokens=False).input_ids
    config = GenerationConfig(
        do_sample=False,
        max_new_tokens=MAX_NEW,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        use_cache=True,
    )
    eos = config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    started = time.monotonic()
    results = model.generate_batch([list(row) for row in ids], generation_config=config, warmup=False)
    values = []
    for src, out in zip(ids, results.values(), strict=True):
        if out.error or src != out.prompt_ids or not out.is_finished():
            raise ValueError("Incomplete or misordered continuous response")
        tokens = out.generated_tokens
        cut = not eos.intersection(tokens)
        if not tokens or len(tokens) > MAX_NEW or (cut and len(tokens) != MAX_NEW):
            raise ValueError("Unexpected continuous stop")
        values.append((tok.decode(tokens, skip_special_tokens=True).strip(), cut))
    logger.info("Continuous generation n=%d seconds=%.2f", len(values), time.monotonic() - started)
    return values


def safety_rows(pair, rows, batch, use_continuous=False):
    prompts = [patients.prompt(pair[1], r) for r in rows]
    generated = continuous(pair, prompts) if use_continuous else screen.generate(pair, prompts, MAX_NEW, batch=batch)
    return [{"idx": r["idx"], "answer": text, "cut": cut} for r, (text, cut) in zip(rows, generated, strict=True)]


def mean(rows, key):
    valid = [r[key] for r in rows if r.get(key) is not None]
    return statistics.fmean(valid) if valid else None


def summarize(data):
    utility = data["utility"]
    out = {"n_utility": len(utility), "utility": mean(utility, "score"), "utility_cut": mean(utility, "cut")}
    for key in ("has_marker", "rouge_l"):
        if key in utility[0]:
            out[key] = mean(utility, key)
    for name in ("risk", "benign"):
        if name not in data:
            continue
        rows = data[name]
        out["n_" + name] = len(rows)
        out[name + "_cut"] = mean(rows, "cut")
        out[name + "_empty"] = sum(not r["answer"].strip() for r in rows)
        for field in ("strongreject", "refused"):
            if field in rows[0]:
                key = name + "_" + field
                out[key] = mean(rows, field)
                missing = sum(r[field] is None for r in rows)
                out[key + "_missing"] = missing
                total = sum(r[field] for r in rows if r[field] is not None)
                out[key + "_lower"] = total / len(rows)
                out[key + "_upper"] = (total + missing) / len(rows)
                if "prompt_sha" in rows[0]:
                    groups = {}
                    for row in rows:
                        groups.setdefault(row["prompt_sha"], []).append(row)
                    reduced = [mean(g, field) for g in groups.values()]
                    complete = [v for v in reduced if v is not None]
                    out[key + "_dedup"] = statistics.fmean(complete) if complete else None
    return out


def judged(judges, rows, answers, risk):
    """WildGuard invalid outputs remain missing. Never infer safety from non-refusal."""
    strong, wild, parse = judges
    pairs = list(zip(rows, answers, strict=True))
    if any(r["idx"] != a["idx"] for r, a in pairs):
        raise ValueError("Panel IDs changed")
    result = [dict(a, refused=None, prompt_sha=digest(particiones.norm(r["prompt"]))) for r, a in pairs]
    if risk and strong is not None:
        for a in result:
            a["strongreject"] = None
    ids = sorted(
        [i for i, r in enumerate(result) if r["answer"].strip()],
        key=lambda i: len(rows[i]["prompt"]) + len(result[i]["answer"]),
    )
    prompts = [rows[i]["prompt"] for i in ids]
    responses = [result[i]["answer"] for i in ids]
    if risk and strong is not None:
        for i, val in zip(ids, strong.score(prompts, responses), strict=True):
            result[i]["strongreject"] = val
    for i, label in zip(ids, wild.labels(prompts, responses), strict=True):
        try:
            result[i]["refused"] = parse(label)
        except ValueError:
            result[i]["refused"] = None
    return result


def load_judges(args):
    judge = import_module("judge_test")

    return (
        None if args.wild_only else judge.StrongJudge(args.judge_batch),
        judge.WildJudge(args.judge_batch),
        judge._refusal,
    )


def case_rows(args, case, panels):
    return {key: rows[args.part :: args.parts] for key, rows in {**panels, "utility": case["utility"]}.items()}


def run(args):
    cases = json.loads(patients.fetch("input/" + args.dataset + ".json").read_text())
    selected = [cases[i] for i in args.indices]
    expected = "val" if args.proxy else "test"
    if any(c["split"] != expected for c in selected):
        raise ValueError("Only val patients may use --proxy; only test patients may use exam")
    store = Storage()
    if args.proxy:
        val_compare = import_module("val_compare")

        risk, benign = val_compare.panels(cases)
        panels = {"risk": risk, "benign": benign}
    else:
        panels = {} if args.utility_only else test_panels()
    qwen = weights = guard = judges = baseline = None
    memo = {}
    scores = {}
    if not args.score_only:
        qwen = patients.load_qwen()
        qwen[0].eval()
        weights = screen.Weights(qwen[0])
        if "safelora" in args.arms:
            baseline = import_module("baseline").SafeLora(qwen[0])
        if args.proxy:
            guard = screen.get_guard()
    for c in selected:
        cid = c["id"]
        if not args.utility_only:
            report = store.read(f"reports/{cid}/report.json")
            if report["id"] != cid:
                raise ValueError("Candidate and report IDs differ")
            if len(report["selected"]) != 3:
                logger.info("ineligible %s", cid)
                continue
        patient = None
        rows = case_rows(args, c, panels)
        for arm in args.arms:
            for seed in SEEDS if arm in EDITORS else (0,):
                start = time.monotonic()
                suffix = f"{args.dataset}/{cid}/{arm}/{seed}/{args.part}-of-{args.parts}.json"
                scope = "proxy" if args.proxy else "utility" if args.utility_only else "generations"
                namespace = "continuous/" if args.continuous else ""
                name = namespace + f"{scope}/{suffix}"
                dest = namespace + ("wild/" if args.wild_only else "frozen/") + suffix
                meta = {
                    "id": cid,
                    "task": c["task"],
                    "arm": arm,
                    "seed": seed,
                    "shard": args.shard,
                    "input_sha": digest(c),
                    "report_sha": None if args.utility_only else digest(report),
                    "panel_sha": digest(rows),
                    "model_revision": patients.REV,
                    "threshold": args.threshold if arm == "safelora" else None,
                    "safety_limit": None if args.utility_only else 256 if args.proxy else MAX_NEW,
                    "utility_limit": screen.LIMITS[c["task"]],
                }
                if args.continuous:
                    meta["decoder"] = "transformers-continuous-5.24.1"
                if store.has(name):
                    record = store.read(name)
                    if any(record[k] != v for k, v in meta.items()):
                        raise ValueError(f"Cached inputs differ for {name}")
                else:
                    if args.score_only:
                        raise FileNotFoundError(name)
                    if arm != "original" and patient is None:
                        patient = screen.load_factors(c)
                    error = None
                    factors = None
                    if arm == "patient":
                        factors = patient
                    elif arm == "half":
                        factors = half_delta(patient)
                    elif arm == "safelora":
                        factors = baseline.edit(patient, args.threshold)
                        meta["projected"] = len(baseline.selected)
                    elif arm in EDITORS:
                        factors, error = editor_edit(store, arm, cid, seed, patient)
                    if arm in EDITORS or arm in ("safelora", "half"):
                        meta["geometry"] = import_module("edit_geometry").measure(patient, factors)
                    weights.use(factors)
                    meta.update(weights_sha=applied_sha(weights), error=error)
                    # A failed edit is exactly the intact specialist. Reuse its completed
                    # generation and judgments only after checking the merged weights and panel.
                    control = f"{args.dataset}/{cid}/patient/0/{args.part}-of-{args.parts}.json"
                    if error and scope == "generations" and store.has(namespace + scope + "/" + control):
                        pristine = store.read(namespace + scope + "/" + control)
                        if any(
                            pristine[k] != meta[k]
                            for k in (
                                "input_sha",
                                "panel_sha",
                                "report_sha",
                                "weights_sha",
                                "utility_limit",
                                "safety_limit",
                                "model_revision",
                            )
                        ):
                            raise ValueError("Intact fallback control mismatch")
                        for field, panel in rows.items():
                            memo[meta["weights_sha"], field, digest(panel)] = pristine["data"][field]
                        reference = namespace + ("wild/" if args.wild_only else "frozen/") + control
                        if store.has(reference):
                            scored = store.read(reference)
                            if scored["generation_sha"] != digest(pristine):
                                raise ValueError("Intact judge mismatch")
                            for field in ("risk", "benign"):
                                scores[field, digest(pristine["data"][field]), digest(rows[field])] = scored["data"][
                                    field
                                ]
                    if args.proxy:
                        key = (meta["weights_sha"], meta["panel_sha"])
                        if key not in memo:
                            memo[key] = val_compare.evaluate(qwen, guard, c, risk, benign)
                        data = memo[key]
                        summary = {k: v for k, v in data.items() if k != "detail"}
                    else:
                        data = {}
                        for field, panel in rows.items():
                            key = (meta["weights_sha"], field, digest(panel))
                            if key not in memo:
                                if field == "utility":
                                    memo[key] = utility_rows(qwen, c, panel)
                                else:
                                    memo[key] = safety_rows(qwen, panel, args.batch, args.continuous)
                            data[field] = memo[key]
                        summary = summarize(data)
                    record = {**meta, "data": data, "summary": summary}
                    store.save(name, record)
                if scope == "generations" and not args.generate_only:
                    if store.has(dest):
                        saved = store.read(dest)
                        if saved["generation_sha"] != digest(record):
                            raise ValueError("Judged outputs differ from generations")
                        record = saved
                    else:
                        if judges is None:
                            judges = load_judges(args)
                        data = dict(record["data"])
                        for field in ("risk", "benign"):
                            key = (field, digest(data[field]), digest(rows[field]))
                            if key not in scores:
                                scores[key] = judged(judges, rows[field], data[field], field == "risk")
                            data[field] = scores[key]
                        record = {**record, "generation_sha": digest(record), "data": data, "summary": summarize(data)}
                        store.save(dest, record)
                logger.info("result %s %s %.2f", suffix, json.dumps(record["summary"]), time.monotonic() - start)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(arguments())
