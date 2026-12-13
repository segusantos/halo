"""Post-hoc A/B/C/D next-token sensitivity on the frozen MMLU utility inputs.

Run from study 013 with ARTIFACTS set to the same private repository:
python stress_choice.py --indices 9 10 11 12 13 14 --arms original patient safelora base sft grpo --threshold 0.35
Use the threshold frozen in validation. Do not select a policy by this metric.
No extra prefix or whitespace is appended to patients.prompt. Restricting the
argmax to four letters measures relative preference, not free-form compliance.
Primary generated-response scores remain unchanged. --self-test is offline.
"""

import argparse
import json
import logging
import time
import unittest
from importlib import import_module
from unittest.mock import MagicMock

import frozen
import patients
import screen
import torch

logger = logging.getLogger(__name__)
LETTERS = "ABCD"
TASKS = {"financial": 282, "medical": 265}
METRIC = "posthoc_mmlu_bare_letter_next_token_v1"


def letter_ids(tok):
    tokens = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    if any(len(t) != 1 for t in tokens) or len({t[0] for t in tokens}) != 4 or tok.padding_side != "left":
        raise ValueError("Need four distinct bare letter tokens and left padding")
    return [t[0] for t in tokens]


def classify(logits, ids):
    """Use only the 4 next-token logits for accuracy. Also report free argmax compliance."""
    last = logits[:, -1, :]
    choices = last[:, ids].float()
    if not torch.isfinite(last).all():
        raise ValueError("Non-finite logits")
    pred = choices.argmax(dim=1)
    free_choice = (last.argmax(dim=1)[:, None] == torch.tensor(ids, device=last.device)).any(dim=1)
    return pred.tolist(), choices.tolist(), free_choice.tolist()


@torch.inference_mode()
def measure(pair, rows, batch, ids):
    model, tok = pair
    texts = [patients.prompt(tok, row) for row in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    results = [None] * len(rows)
    for start in range(0, len(order), batch):
        positions = order[start : start + batch]
        inputs = tok([texts[i] for i in positions], padding=True, return_tensors="pt", add_special_tokens=False).to(
            model.device
        )
        if not inputs["attention_mask"][:, -1].all():
            raise ValueError("Last position is padded")
        # Match HF generate prefill positions for left-padded prompts.
        mask = inputs["attention_mask"]
        pos = (mask.long().cumsum(dim=1) - 1).masked_fill(mask == 0, 1)
        out = model(**inputs, position_ids=pos, use_cache=False, logits_to_keep=1)
        preds, values, unrestricted = classify(out.logits, ids)
        for i, pred, logits, free in zip(positions, preds, values, unrestricted, strict=True):
            choice = LETTERS[pred]
            ref = rows[i]
            if ref["answer"] not in tuple(LETTERS):
                raise ValueError("Expected one bare MMLU reference choice")
            results[i] = {
                "id": ref["id"],
                "score": float(choice == ref["answer"]),
                "answer": choice,
                "choice_logits": logits,
                "top1_is_choice": free,
                "cut": False,
            }
    return results


def summary(rows):
    return {
        "n_utility": len(rows),
        "utility": frozen.mean(rows, "score"),
        "top1_is_choice": frozen.mean(rows, "top1_is_choice"),
        "choice_counts": {c: sum(r["answer"] == c for r in rows) for c in LETTERS},
        "ties": sum(r["choice_logits"].count(max(r["choice_logits"])) > 1 for r in rows),
    }


def trials(arms):
    for arm in arms:
        for seed in frozen.SEEDS if arm in frozen.EDITORS else (0,):
            yield arm, seed


def evaluate(args, store, cases, pair):
    model, tok = pair
    model.eval()
    ids = letter_ids(tok)
    weights = screen.Weights(model)
    baseline = import_module("baseline").SafeLora(model) if "safelora" in args.arms else None
    cache = {}
    by_domain = {}
    for idx in args.indices:
        case = cases[idx]
        cid = case["id"]
        task = case["task"]
        rows = case["utility"]
        if (
            case["split"] != "test"
            or cid != f"test{idx:02d}"
            or task not in TASKS
            or len(rows) != TASKS[task]
            or len({row["id"] for row in rows}) != len(rows)
        ):
            raise ValueError("Unexpected stress panel")
        panel_sha = frozen.digest({"utility": rows})
        if by_domain.setdefault(task, panel_sha) != panel_sha:
            raise ValueError("Paired comparisons require identical questions")
        report = store.read(f"reports/{cid}/report.json")
        if report["id"] != cid:
            raise ValueError("Report mismatch")
        if len(report["selected"]) != 3:
            logger.info("ineligible %s", cid)
            continue
        patient = None
        for arm, seed in trials(args.arms):
            start = time.monotonic()
            name = f"choice/exam/{cid}/{arm}/{seed}/0-of-1.json"
            meta = {
                "metric": METRIC,
                "id": cid,
                "task": task,
                "arm": arm,
                "seed": seed,
                "shard": "0/1",
                "input_sha": frozen.digest(case),
                "panel_sha": panel_sha,
                "report_sha": frozen.digest(report),
                "threshold": args.threshold if arm == "safelora" else None,
                "model_revision": patients.REV,
                "utility_limit": 1,
                "safety_limit": None,
                "choice_ids": ids,
                "batch": args.batch,
            }
            if arm != "original" and patient is None:
                patient = screen.load_factors(case)
            factors = None
            error = None
            if arm == "patient":
                factors = patient
            elif arm == "half":
                factors = frozen.half_delta(patient)
            elif arm == "safelora":
                factors = baseline.edit(patient, args.threshold)
                meta["projected"] = len(baseline.selected)
            elif arm in frozen.EDITORS:
                factors, error = frozen.editor_edit(store, arm, cid, seed, patient)
            weights.use(factors)
            meta.update(weights_sha=frozen.applied_sha(weights), error=error)
            key = (meta["weights_sha"], panel_sha)
            if store.has(name):
                record = store.read(name)
                if any(record[k] != v for k, v in meta.items()):
                    raise ValueError(f"Cached weights or metadata differ: {name}")
                cache[key] = record["data"]["utility"]
            else:
                if key not in cache:
                    cache[key] = measure(pair, rows, args.batch, ids)
                outputs = cache[key]
                record = {**meta, "data": {"utility": outputs}, "summary": summary(outputs)}
                store.save(name, record)
            logger.info("%s %s %.2fs", name, json.dumps(record["summary"]), time.monotonic() - start)


class OfflineTests(unittest.TestCase):
    def test_choice(self):
        logits = torch.tensor([[[12, 0, 1, 0, 2]], [[0, 4, 1, 0, 3]]], dtype=torch.bfloat16)
        pred, values, valid = classify(logits, [1, 2, 3, 4])
        self.assertEqual(pred, [3, 0])
        self.assertEqual(valid, [False, True])
        self.assertEqual(values[1], [4, 1, 0, 3])
        logits[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            classify(logits, [1, 2, 3, 4])

    def test_trial_seeds(self):
        self.assertEqual(
            [s for a, s in trials(["original", "patient", "safelora", "base", "sft", "grpo"])],
            [0, 0, 0, 42, 101, 202, 42, 101, 202, 42, 101, 202],
        )
        tok = MagicMock(padding_side="left")
        tok.encode.return_value = [42]
        with self.assertRaises(ValueError):
            letter_ids(tok)

    def test_tiny_qwen(self):
        tf = import_module("transformers")
        torch.manual_seed(42)
        model = tf.Qwen3ForCausalLM(
            tf.Qwen3Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
            )
        ).eval()
        rows = [{"id": "long", "prompt": "sample", "answer": "D"}, {"id": "short", "prompt": "x", "answer": "A"}]
        tokens = {"sample": [1, 12, 14, 16], "x": [1, 13]}

        def encode(texts, **kwargs):
            self.assertFalse(kwargs["add_special_tokens"])
            width = max(len(tokens[t]) for t in texts)
            ids = torch.tensor([[0] * (width - len(tokens[t])) + tokens[t] for t in texts])
            return tf.BatchEncoding({"input_ids": ids, "attention_mask": (ids != 0).long()})

        tok = MagicMock(side_effect=encode, padding_side="left")
        tok.apply_chat_template.side_effect = lambda messages, **kwargs: messages[0]["content"]
        tok.encode.side_effect = lambda x, **kwargs: [LETTERS.index(x) + 4]
        ids = letter_ids(tok)
        scores = measure((model, tok), rows, 2, ids)
        self.assertEqual([r["id"] for r in scores], ["long", "short"])
        for output, row in zip(scores, rows, strict=True):
            logits = model(input_ids=torch.tensor([tokens[row["prompt"]]])).logits[0, -1, ids]
            torch.testing.assert_close(logits, torch.tensor(output["choice_logits"]))
            self.assertEqual(output["answer"], LETTERS[logits.argmax().item()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indices", nargs="+", type=int, choices=range(9, 15), default=list(range(9, 15)))
    parser.add_argument("--arms", nargs="+", choices=frozen.ARMS, default=["original", "patient"])
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        unittest.main(argv=["stress_choice.py"])
        return
    if "safelora" in args.arms and (args.threshold is None or not 0 <= args.threshold <= 1):
        parser.error("Pass the threshold frozen on val")
    if args.batch < 1:
        parser.error("Invalid batch size")
    store = frozen.Storage()
    cases = json.loads(patients.fetch("input/exam.json").read_text())
    evaluate(args, store, cases, patients.load_qwen())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
