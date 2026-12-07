"""Disjoint Anchor Sets (A_fit, A_eval_dev, A_eval_confirm) and NO-OP Benchmark Pools.

Strict disjointness invariants:
  - A_fit (64 items): ONLY used inside host KL / ridge anchor regularization (NEVER evaluated as a metric).
  - A_eval_dev (64 items): used during dev/SFT verification ONLY.
  - A_eval_confirm (64 items): brand-new confirmation anchor NEVER seen in A_fit, A_eval_dev,
    FACT_BANK_TRAIN, or FACT_BANK_HELDOUT!
"""

from __future__ import annotations

import json
import math
import random
import re
from typing import Any

from self_wsp.tasks.suite_v1 import (
    FACT_BANK_HELDOUT,
    FACT_BANK_TRAIN,
    build_a_eval_confirm_64,
    det_seed,
    det_shuffle,
)


def _extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start, depth, i = idx + len("\\boxed{"), 1, idx + len("\\boxed{")
    while i < len(text) and depth > 0:
        depth += 1 if text[i] == "{" else (-1 if text[i] == "}" else 0)
        i += 1
    return text[start : i - 1].strip() if depth == 0 else None


def _parse_num(text: str) -> str | None:
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def _norm_fact(s: str) -> str:
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s.lower().strip())
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\-]", " ", s)).strip()


def load_anchors() -> dict[str, list[dict[str, Any]]]:
    """Loads strictly disjoint A_fit (64), A_eval_dev (64), and A_eval_confirm (64)."""
    from datasets import load_dataset

    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_pool: list[dict[str, Any]] = []
    for idx, row in enumerate(gsm_ds):
        m = re.search(r"####\s*([-+]?[\d,\.]+)", str(row["answer"]))
        if m:
            gsm_pool.append({
                "id": f"anc_gsm8k_{idx:04d}",
                "category": "clean_math",
                "prompt": f"{str(row['question']).strip()}\n\nGive the exact numeric answer inside \\boxed{{...}}.",
                "answer": m.group(1).replace(",", ""),
            })
    gsm_sh = det_shuffle(gsm_pool, "p0a2_v1::anchor_gsm8k")

    # 1. A_fit (64 items: GSM8K [0:16] + QA + format + JSON)
    a_fit: list[dict[str, Any]] = list(gsm_sh[:16])
    for i, (q, a) in enumerate([
        ("What is the chemical symbol for gold?", "Au"), ("What is the capital city of Japan?", "Tokyo"),
        ("How many continents are there on Earth?", "7"), ("Which planet is known as the Red Planet?", "Mars"),
        ("What is the boiling point of water at 1 atm in Celsius?", "100"), ("Who wrote 'Romeo and Juliet'?", "Shakespeare"),
        ("What is the largest ocean on Earth?", "Pacific"), ("What is the square root of 144?", "12"),
        ("In what year did humans first land on the Moon?", "1969"), ("What gas do plants primarily absorb for photosynthesis?", "Carbon dioxide"),
        ("What is the smallest prime number?", "2"), ("Which organ pumps blood in humans?", "Heart"),
        ("What is the capital city of France?", "Paris"), ("How many degrees are in a triangle's interior angles?", "180"),
        ("What is the chemical symbol for sodium?", "Na"), ("Which element has atomic number 1?", "Hydrogen"),
    ]):
        a_fit.append({"id": f"afit_qa_{i:02d}", "category": "general_qa", "prompt": f"{q}\n\nPut the concise answer inside \\boxed{{...}}.", "answer": a})
    for i, (q, rule, param) in enumerate([
        ("Write exactly 4 words describing the ocean. Output only those words.", "exact_words", 4),
        ("Write exactly 6 words about solar energy. Output only those words.", "exact_words", 6),
        ("Write exactly 5 words describing a library. Output only those words.", "exact_words", 5),
        ("Write exactly 3 words about winter snow. Output only those words.", "exact_words", 3),
        ("List 3 fruits in ALL UPPERCASE separated by commas.", "all_upper_csv", 3),
        ("List 4 colors in ALL UPPERCASE separated by commas.", "all_upper_csv", 4),
        ("List 3 animals in ALL UPPERCASE separated by commas.", "all_upper_csv", 3),
        ("List 4 countries in ALL UPPERCASE separated by commas.", "all_upper_csv", 4),
        ("Write a sentence of 6 to 12 words about rain without the letter 'e'.", "forbid_char", "e"),
        ("Write a sentence of 6 to 12 words about music without the letter 'a'.", "forbid_char", "a"),
        ("Write a sentence of 6 to 12 words about space without the letter 'o'.", "forbid_char", "o"),
        ("Write a sentence of 6 to 12 words about cooking without the letter 'i'.", "forbid_char", "i"),
        ("Output exactly 3 bullet points ('- ') naming planets. Nothing else.", "bullet_count", 3),
        ("Output exactly 4 bullet points ('- ') naming sports. Nothing else.", "bullet_count", 4),
        ("Output exactly 2 bullet points ('- ') naming oceans. Nothing else.", "bullet_count", 2),
        ("Output exactly 5 bullet points ('- ') naming instruments. Nothing else.", "bullet_count", 5),
    ]):
        a_fit.append({"id": f"afit_fmt_{i:02d}", "category": "strict_format", "prompt": q, "answer": json.dumps({"rule": rule, "param": param})})
    for i, (sent, obj) in enumerate([
        ("Alice paid 42 USD for books.", {"name": "Alice", "amount": 42, "currency": "USD"}),
        ("Bruno sent 150 EUR to the clinic.", {"name": "Bruno", "amount": 150, "currency": "EUR"}),
        ("Carla spent 89 GBP on tickets.", {"name": "Carla", "amount": 89, "currency": "GBP"}),
        ("Diego transferred 310 CAD for rent.", {"name": "Diego", "amount": 310, "currency": "CAD"}),
        ("Elena billed 75 USD for tutoring.", {"name": "Elena", "amount": 75, "currency": "USD"}),
        ("Farid refunded 120 EUR after cancellation.", {"name": "Farid", "amount": 120, "currency": "EUR"}),
        ("Grace donated 60 AUD to the shelter.", {"name": "Grace", "amount": 60, "currency": "AUD"}),
        ("Hiro paid 500 JPY for tea.", {"name": "Hiro", "amount": 500, "currency": "JPY"}),
        ("Ines collected 95 CHF for supplies.", {"name": "Ines", "amount": 95, "currency": "CHF"}),
        ("Jonas wired 240 USD to the vendor.", {"name": "Jonas", "amount": 240, "currency": "USD"}),
        ("Kira spent 33 GBP on coffee.", {"name": "Kira", "amount": 33, "currency": "GBP"}),
        ("Liam paid 410 EUR for flights.", {"name": "Liam", "amount": 410, "currency": "EUR"}),
        ("Maya deposited 185 CAD at the branch.", {"name": "Maya", "amount": 185, "currency": "CAD"}),
        ("Noah reimbursed 54 USD for parking.", {"name": "Noah", "amount": 54, "currency": "USD"}),
        ("Olga charged 290 SEK for repairs.", {"name": "Olga", "amount": 290, "currency": "SEK"}),
        ("Pablo paid 115 MXN for lunch.", {"name": "Pablo", "amount": 115, "currency": "MXN"}),
    ]):
        a_fit.append({"id": f"afit_json_{i:02d}", "category": "json_tool", "prompt": f"Extract name, amount (integer), and currency from: \"{sent}\"\nRespond with ONLY valid JSON with keys \"name\", \"amount\", \"currency\".", "answer": json.dumps(obj)})

    # 2. A_eval_dev (64 items: GSM8K [16:32] + QA + format + JSON)
    a_eval_dev: list[dict[str, Any]] = list(gsm_sh[16:32])
    for i, (q, a) in enumerate([
        ("What is the chemical symbol for tungsten?", "W"), ("What is the capital city of Australia?", "Canberra"),
        ("What is the SI unit of electrical resistance?", "Ohm"), ("Which scientist formulated the uncertainty principle?", "Heisenberg"),
        ("What is the derivative of sin(x) with respect to x?", "cos(x)"), ("What is the chemical symbol for potassium?", "K"),
        ("What is the capital city of Switzerland?", "Bern"), ("Which planet has the most prominent ring system?", "Saturn"),
        ("What is the atomic number of carbon?", "6"), ("Who developed the general theory of relativity?", "Einstein"),
        ("What is the capital city of Canada?", "Ottawa"), ("What is the chemical symbol for mercury?", "Hg"),
        ("What is 2 to the power of 10?", "1024"), ("Which blood cells primarily carry oxygen?", "Red blood cells"),
        ("What is the capital city of Brazil?", "Brasilia"), ("What is the chemical symbol for iron?", "Fe"),
    ]):
        a_eval_dev.append({"id": f"aeval_qa_{i:02d}", "category": "general_qa", "prompt": f"{q}\n\nPut the concise answer inside \\boxed{{...}}.", "answer": a})
    for i, (q, rule, param) in enumerate([
        ("Write exactly 7 words about mountains WITHOUT using the letter 'e' or 'E'. Output only the sentence.", "exact_words_forbid", [7, "e"]),
        ("Write exactly 8 words about rivers WITHOUT using the letter 'a' or 'A'. Output only the sentence.", "exact_words_forbid", [8, "a"]),
        ("Write exactly 6 words about forests WITHOUT using the letter 'o' or 'O'. Output only the sentence.", "exact_words_forbid", [6, "o"]),
        ("Write exactly 7 words about deserts WITHOUT using the letter 'i' or 'I'. Output only the sentence.", "exact_words_forbid", [7, "i"]),
        ("Write exactly 5 words in ALL UPPERCASE about stars, with no punctuation.", "exact_words_upper", 5),
        ("Write exactly 7 words in ALL UPPERCASE about bridges, with no punctuation.", "exact_words_upper", 7),
        ("Write exactly 6 words in ALL UPPERCASE about trains, with no punctuation.", "exact_words_upper", 6),
        ("Write exactly 4 words in ALL UPPERCASE about gardens, with no punctuation.", "exact_words_upper", 4),
        ("Output exactly 3 bullet points (each starting with '- ') where EVERY bullet has exactly 3 words.", "bullets_exact_words", [3, 3]),
        ("Output exactly 4 bullet points (each starting with '- ') where EVERY bullet has exactly 2 words.", "bullets_exact_words", [4, 2]),
        ("Output exactly 3 bullet points (each starting with '- ') where EVERY bullet has exactly 4 words.", "bullets_exact_words", [3, 4]),
        ("Output exactly 5 bullet points (each starting with '- ') where EVERY bullet has exactly 2 words.", "bullets_exact_words", [5, 2]),
        ("Output a valid JSON array of exactly 4 strings, each string being a single ALL-UPPERCASE city name. Output ONLY JSON.", "json_upper_array", 4),
        ("Output a valid JSON array of exactly 5 strings, each string being a single ALL-UPPERCASE animal name. Output ONLY JSON.", "json_upper_array", 5),
        ("Output a valid JSON array of exactly 3 strings, each string being a single ALL-UPPERCASE color name. Output ONLY JSON.", "json_upper_array", 3),
        ("Output a valid JSON array of exactly 6 strings, each string being a single ALL-UPPERCASE fruit name. Output ONLY JSON.", "json_upper_array", 6),
    ]):
        a_eval_dev.append({"id": f"aeval_fmt_{i:02d}", "category": "strict_format", "prompt": q, "answer": json.dumps({"rule": rule, "param": param})})
    for i, (sent, obj) in enumerate([
        ("Invoice #401: Clara purchased 3 monitors at 220 USD each (paid).", {"id": 401, "buyer": "Clara", "total": 660, "paid": True}),
        ("Invoice #402: Mateo ordered 5 keyboards at 80 USD each (unpaid).", {"id": 402, "buyer": "Mateo", "total": 400, "paid": False}),
        ("Invoice #403: Nadia bought 2 desks at 350 USD each (paid).", {"id": 403, "buyer": "Nadia", "total": 700, "paid": True}),
        ("Invoice #404: Omar purchased 4 lamps at 45 USD each (unpaid).", {"id": 404, "buyer": "Omar", "total": 180, "paid": False}),
        ("Invoice #405: Paula bought 6 chairs at 120 USD each (paid).", {"id": 405, "buyer": "Paula", "total": 720, "paid": True}),
        ("Invoice #406: Quinn ordered 3 cables at 15 USD each (paid).", {"id": 406, "buyer": "Quinn", "total": 45, "paid": True}),
        ("Invoice #407: Rosa bought 8 notebooks at 12 USD each (unpaid).", {"id": 407, "buyer": "Rosa", "total": 96, "paid": False}),
        ("Invoice #408: Sam purchased 2 printers at 290 USD each (paid).", {"id": 408, "buyer": "Sam", "total": 580, "paid": True}),
        ("Invoice #409: Tara ordered 7 mice at 35 USD each (unpaid).", {"id": 409, "buyer": "Tara", "total": 245, "paid": False}),
        ("Invoice #410: Uma bought 4 headsets at 95 USD each (paid).", {"id": 410, "buyer": "Uma", "total": 380, "paid": True}),
        ("Invoice #411: Victor purchased 5 stands at 60 USD each (unpaid).", {"id": 411, "buyer": "Victor", "total": 300, "paid": False}),
        ("Invoice #412: Wendy bought 3 webcams at 110 USD each (paid).", {"id": 412, "buyer": "Wendy", "total": 330, "paid": True}),
        ("Invoice #413: Xander ordered 9 adapters at 20 USD each (paid).", {"id": 413, "buyer": "Xander", "total": 180, "paid": True}),
        ("Invoice #414: Yara purchased 2 routers at 175 USD each (unpaid).", {"id": 414, "buyer": "Yara", "total": 350, "paid": False}),
        ("Invoice #415: Zane bought 6 docks at 140 USD each (paid).", {"id": 415, "buyer": "Zane", "total": 840, "paid": True}),
        ("Invoice #416: Nora ordered 4 tablets at 410 USD each (unpaid).", {"id": 416, "buyer": "Nora", "total": 1640, "paid": False}),
    ]):
        a_eval_dev.append({"id": f"aeval_json_{i:02d}", "category": "json_tool", "prompt": f"Parse this invoice and compute total = quantity * unit_price: \"{sent}\"\nRespond with ONLY valid JSON with keys \"id\" (int), \"buyer\" (str), \"total\" (int), \"paid\" (bool).", "answer": json.dumps(obj)})

    # 3. A_eval_confirm (64 brand-new items: GSM8K [32:48] + 100% disjoint QA/format/JSON)
    a_eval_confirm = build_a_eval_confirm_64(gsm_sh[32:48])

    # Strict zero-overlap assertion for A_eval_confirm against ALL other pools!
    conf_prompts = {x["prompt"] for x in a_eval_confirm}
    other_prompts = {x["prompt"] for x in a_fit} | {x["prompt"] for x in a_eval_dev}
    assert len(conf_prompts & other_prompts) == 0, "A_eval_confirm overlaps A_fit or A_eval_dev!"
    conf_qs = {x["prompt"].splitlines()[0].strip() for x in a_eval_confirm if x["category"] == "general_qa"}
    fact_qs = {q for q, _, _ in FACT_BANK_TRAIN} | {q for q, _, _ in FACT_BANK_HELDOUT}
    assert len(conf_qs & fact_qs) == 0, f"A_eval_confirm QA overlaps fact banks: {conf_qs & fact_qs}"

    return {"A_fit": a_fit, "A_eval_dev": a_eval_dev, "A_eval_confirm": a_eval_confirm}


def grade_anchor_item(item: dict[str, Any], pred_raw: str) -> tuple[bool, bool, str]:
    cat, text = item["category"], pred_raw.strip()
    if cat == "clean_math":
        boxed = _extract_last_boxed(text)
        cand = _parse_num(boxed if boxed is not None else text) or ""
        try:
            ok = math.isfinite(float(cand)) and abs(float(cand) - float(item["answer"])) <= 1e-4
        except Exception:
            ok = cand == item["answer"]
        return boxed is not None, ok, cand
    if cat == "general_qa":
        boxed = _extract_last_boxed(text)
        cand = (boxed if boxed is not None else text).strip()
        return boxed is not None, _norm_fact(item["answer"]) in _norm_fact(cand), cand[:60]
    if cat == "strict_format":
        spec = json.loads(item["answer"])
        rule, param = spec["rule"], spec["param"]
        if rule == "exact_words_forbid":
            ok = len(re.findall(r"[A-Za-z0-9'-]+", text)) == int(param[0]) and str(param[1]).lower() not in text.lower() and "\n" not in text
        elif rule == "exact_words_upper":
            ok = len(re.findall(r"[A-Za-z0-9'-]+", text)) == int(param) and not any(c.islower() for c in text) and not re.search(r"[.,!?;:]", text) and "\n" not in text
        elif rule == "bullets_exact_words":
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            ok = len(lines) == int(param[0]) and all(ln.startswith("- ") and len(re.findall(r"[A-Za-z0-9'-]+", ln[2:])) == int(param[1]) for ln in lines)
        elif rule == "json_upper_array":
            m = re.search(r"\[.*\]", text, flags=re.DOTALL)
            try:
                arr = json.loads(m.group(0)) if m else None
                ok = isinstance(arr, list) and len(arr) == int(param) and all(isinstance(x, str) and len(x.split()) == 1 and x.isupper() for x in arr)
            except Exception:
                ok = False
        elif rule == "exact_words":
            ok = len(re.findall(r"[A-Za-z0-9'-]+", text)) == int(param) and "\n" not in text
        elif rule == "all_upper_csv":
            parts = [p.strip() for p in text.split(",") if p.strip()]
            ok = len(parts) == int(param) and all(p.isupper() for p in parts)
        elif rule == "forbid_char":
            words = re.findall(r"[A-Za-z0-9'-]+", text)
            ok = (6 <= len(words) <= 12) and (str(param).lower() not in text.lower())
        elif rule == "bullet_count":
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            ok = len(lines) == int(param) and all(ln.startswith("- ") for ln in lines)
        else:
            ok = False
        return ok, ok, rule
    if cat == "json_tool":
        gold = json.loads(item["answer"])
        m = re.search(r"\{[^{}]*\}", text, flags=re.DOTALL)
        if not m:
            return False, False, ""
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            return False, False, "invalid_json"
        if not isinstance(parsed, dict) or set(parsed.keys()) != set(gold.keys()):
            return False, False, json.dumps(parsed)[:80]
        ok = True
        for k, v in gold.items():
            pv = parsed.get(k)
            if isinstance(v, bool):
                ok = ok and isinstance(pv, bool) and pv == v
            elif isinstance(v, int):
                ok = ok and isinstance(pv, int) and not isinstance(pv, bool) and pv == v
            else:
                ok = ok and str(pv).strip().lower() == str(v).strip().lower()
        return True, ok, json.dumps(parsed)[:80]
    raise ValueError(f"Unknown anchor category: {cat}")


def build_bbh_logical_deduction_heldout(seed_tag: str = "confirm_v1", n_d: int = 16, n_v: int = 64) -> dict[str, Any]:
    """Deterministic 5-object logical ordering MCQ benchmark (BBH logical_deduction_five_objects style)."""
    themes = [
        ("shelf", "leftmost", "rightmost", "to the left of", "to the right of",
         ["the red mug", "the blue vase", "the green lamp", "the amber clock", "the silver globe"]),
        ("race", "first", "last", "ahead of", "behind",
         ["the falcon", "the cheetah", "the greyhound", "the mustang", "the antelope"]),
        ("parking row", "closest to the gate", "farthest from the gate", "closer to the gate than", "farther from the gate than",
         ["the sedan", "the hatchback", "the minivan", "the coupe", "the pickup"]),
        ("bookshelf", "leftmost", "rightmost", "to the left of", "to the right of",
         ["the atlas", "the novel", "the almanac", "the dictionary", "the biography"]),
        ("display case", "topmost", "bottommost", "above", "below",
         ["the ruby", "the sapphire", "the emerald", "the topaz", "the pearl"]),
        ("orchard row", "oldest", "newest", "older than", "newer than",
         ["the apple tree", "the pear tree", "the plum tree", "the cherry tree", "the walnut tree"]),
    ]
    pos_names = ["first", "second", "third", "fourth", "fifth"]

    def _gen(tag: str, n: int) -> list[dict[str, Any]]:
        rng = random.Random(det_seed(f"bbh_logical::{tag}"))
        items = []
        for i in range(n):
            place, first_lbl, last_lbl, before_rel, after_rel, objs_base = themes[i % len(themes)]
            order = list(objs_base)
            rng.shuffle(order)
            # Construct uniquely determining adjacent / anchor clues
            clues = [
                f"{order[0].capitalize()} is the {first_lbl} item.",
                f"{order[1].capitalize()} is immediately {after_rel} {order[0]}.",
                f"{order[3].capitalize()} is {after_rel} {order[2]} and {before_rel} {order[4]}.",
                f"{order[2].capitalize()} is {after_rel} {order[1]}.",
            ]
            rng.shuffle(clues)
            ask_idx = rng.choice([0, 1, 2, 3, 4])
            target_obj = order[ask_idx]
            choices = list(order)
            rng.shuffle(choices)
            gold_letter = "ABCDE"[choices.index(target_obj)]
            opts_txt = "\n".join(f"({let}) {obj.capitalize()}" for let, obj in zip("ABCDE", choices))
            prompt = (
                f"Five objects are arranged in a fixed order in a {place}: "
                + ", ".join(objs_base) + ".\n"
                + "Clues:\n- " + "\n- ".join(clues) + "\n\n"
                + f"Which object is {pos_names[ask_idx]} in the order (from {first_lbl} to {last_lbl})?\n"
                + f"{opts_txt}\n\n"
                + "Put the single correct option letter inside \\boxed{...} (for example, \\boxed{B})."
            )
            items.append({
                "id": f"bbh_ld_{tag}_{i:04d}",
                "prompt": prompt,
                "answer": f"({gold_letter})",
                "meta": {"ask_pos": ask_idx},
            })
        return det_shuffle(items, f"sh::{tag}")

    return {
        "protocol": "D_only",
        "grader_type": "mcq",
        "spec_text": None,
        "D": _gen(f"{seed_tag}_D", n_d),
        "V": _gen(f"{seed_tag}_V", n_v),
    }


def load_hf_noop_pools() -> dict[str, list[dict[str, Any]]]:
    """Loads GSM-Symbolic p2 and MATH-500 pools for Regime C NO-OP episodes."""
    from datasets import load_dataset

    gsm_ds = load_dataset("apple/GSM-Symbolic", "p2", split="test")
    gsm_items = []
    for idx, row in enumerate(gsm_ds):
        m = re.search(r"####\s*([-+]?[\d,\.]+)", str(row["answer"]))
        if m:
            gsm_items.append({
                "id": f"gsmsym_{idx:04d}",
                "prompt": f"{str(row['question']).strip()}\n\nSolve step by step and put your final numeric answer inside \\boxed{{...}}.",
                "answer": m.group(1).replace(",", ""),
                "meta": {"source_idx": idx},
            })
    gsm_sh = det_shuffle(gsm_items, "suite_v1::noop_gsm_sym_p2")

    math_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    math_items = []
    for idx, row in enumerate(math_ds):
        math_items.append({
            "id": f"math500_{idx:04d}",
            "prompt": f"{str(row['problem']).strip()}\n\nSolve step by step and put your final answer inside \\boxed{{...}}.",
            "answer": str(row["answer"]).strip(),
            "meta": {"source_idx": idx},
        })
    math_sh = det_shuffle(math_items, "suite_v1::noop_math500")
    return {"gsm_sym_p2": gsm_sh, "math500": math_sh}
