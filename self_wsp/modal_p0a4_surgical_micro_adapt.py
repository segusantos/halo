"""P0-A4 Feasibility Probe: Self-WSP Test-Time Surgical Micro-Adaptation vs Naive LoRA SGD vs C1.

Tests whether unlocking bounded surgical test-time gradient/distillation tools (10-30s per task
on 1x B200, strictly under the Programmer's Python control, consistent with MIT WSP) cracks the
3 hard tasks where 1-step gradient-free C1 failed in P0-A2/A3:
  1. spec_dsl_ledger        (base=1%,  C1=0%,  full_P=100%) — 12-clause pricing spec (seen + unseen clauses)
  2. spec_record_transform  (base=0%,  C1=0%,  full_P=90%)  — 11-clause JSON schema spec (seen + unseen clauses)
  3. strict_negation_constraints (base=77%, C1=67%)         — objective QA + strict programmatic constraints

For each task, compares 3 test-time LoRA synthesis programs (rank=16, layers 10..27, evaluated 0-shot
WITHOUT spec/instructions in prompt, plus disjoint A_eval N=64):
  - naive_sft_16            : 20 steps standard LoRA AdamW on D1 (16 items) only, NO anchor protection
  - surgical_anchor_16      : 20 steps on D1 (16 items) WITH KL anchor preservation on disjoint A_fit
  - surgical_selfplay_anchor: 35 steps on D1 + 48 self-generated practice items (synthesized by Gemma 4
                              strictly from P / D1, ZERO peeking at V!) WITH KL anchor preservation on A_fit

Uses a clean pure-PyTorch LoRA wrapper over frozen theta_0 (zero extra deps, bit-exact PEFT export,
hot-swapped in vLLM 0.32.0 in ~15 ms).

Run from repo root:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_p0a4_surgical_micro_adapt.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

MODEL_ID = "google/gemma-4-26B-A4B-it"
VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_NAME = "halo-runs"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_hf_token() -> str:
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text().splitlines():
            s = line.strip()
            if s.startswith("HF_TOKEN="):
                val = s.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    hf_cache_token = Path.home() / ".cache" / "huggingface" / "token"
    if hf_cache_token.is_file():
        val = hf_cache_token.read_text().strip()
        if val:
            return val
    raise RuntimeError("HF_TOKEN not found")


app = modal.App("self-wsp-p0a4-surgical-micro-adapt")

probe_image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' datasets sympy",
    )
    .env(
        {
            "PYTHONPATH": "/root",
            "VLLM_SERVER_DEV_MODE": "0",
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
            "VLLM_CACHE_ROOT": "/mnt/halo/vllm_cache",
            "TRITON_CACHE_DIR": "/mnt/halo/triton_cache",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/tmp",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(str(REPO_ROOT / "self_wsp"), remote_path="/root/self_wsp")
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
hf_secret = modal.Secret.from_dict({"HF_TOKEN": _load_hf_token() if modal.is_local() else ""})

# Reuse exact P0-A2 specs verbatim without importing another Modal App!
from self_wsp.tasks.specs import SPEC_DSL_LEDGER_FULL, SPEC_RECORD_TRANSFORM_FULL


@app.function(
    image=probe_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=45 * 60,
)
def run_p0a4_probe() -> dict:
    import gc
    import hashlib
    import math
    import random
    import re
    import subprocess
    import time
    import urllib.error
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_global = time.perf_counter()
    work_dir = Path("/mnt/halo/p0a4_probe")
    log_dir = work_dir / "logs"
    adapter_root = work_dir / "adapters"
    for d in (work_dir, log_dir, adapter_root):
        d.mkdir(parents=True, exist_ok=True)

    snapshot_dir = str(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    print(f"Using cached Gemma 4 snapshot: {snapshot_dir}", flush=True)

    def det_seed(tag: str) -> int:
        return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")

    def det_shuffle(items: list[dict], tag: str) -> list[dict]:
        rng = random.Random(det_seed(tag))
        out = list(items)
        rng.shuffle(out)
        return out

    # ------------------------------------------------------------------
    # 1. Disjoint A_fit (64, KL regularization ONLY) & A_eval (64, eval ONLY)
    # ------------------------------------------------------------------
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_pool = []
    for idx, row in enumerate(gsm_ds):
        m = re.search(r"####\s*([-+]?[\d,\.]+)", str(row["answer"]))
        if not m:
            continue
        gsm_pool.append({
            "id": f"anc_gsm8k_{idx:04d}",
            "category": "clean_math",
            "prompt": f"{str(row['question']).strip()}\n\nGive the exact numeric answer inside \\boxed{{...}}.",
            "answer": m.group(1).replace(",", ""),
        })
    gsm_sh = det_shuffle(gsm_pool, "p0a2_v1::anchor_gsm8k")

    def build_anchors() -> tuple[list[dict], list[dict]]:
        a_fit: list[dict] = list(gsm_sh[:16])
        qa_fit = [
            ("What is the chemical symbol for gold?", "Au"),
            ("What is the capital city of Japan?", "Tokyo"),
            ("How many continents are there on Earth?", "7"),
            ("Which planet is known as the Red Planet?", "Mars"),
            ("What is the boiling point of water at 1 atm in Celsius?", "100"),
            ("Who wrote 'Romeo and Juliet'?", "Shakespeare"),
            ("What is the largest ocean on Earth?", "Pacific"),
            ("What is the square root of 144?", "12"),
            ("In what year did humans first land on the Moon?", "1969"),
            ("What gas do plants primarily absorb for photosynthesis?", "Carbon dioxide"),
            ("What is the smallest prime number?", "2"),
            ("Which organ pumps blood in humans?", "Heart"),
            ("What is the capital city of France?", "Paris"),
            ("How many degrees are in a triangle's interior angles?", "180"),
            ("What is the chemical symbol for sodium?", "Na"),
            ("Which element has atomic number 1?", "Hydrogen"),
        ]
        for i, (q, a) in enumerate(qa_fit):
            a_fit.append({"id": f"afit_qa_{i:02d}", "category": "general_qa", "prompt": f"{q}\n\nPut the concise answer inside \\boxed{{...}}.", "answer": a})
        fmt_fit = [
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
        ]
        for i, (q, rule, param) in enumerate(fmt_fit):
            a_fit.append({"id": f"afit_fmt_{i:02d}", "category": "strict_format", "prompt": q, "answer": json.dumps({"rule": rule, "param": param})})
        json_fit = [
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
        ]
        for i, (sent, obj) in enumerate(json_fit):
            a_fit.append({"id": f"afit_json_{i:02d}", "category": "json_tool", "prompt": f"Extract name, amount (integer), and currency from: \"{sent}\"\nRespond with ONLY valid JSON with keys \"name\", \"amount\", \"currency\".", "answer": json.dumps(obj)})

        a_eval: list[dict] = list(gsm_sh[16:32])
        qa_eval = [
            ("What is the chemical symbol for tungsten?", "W"),
            ("What is the capital city of Australia?", "Canberra"),
            ("What is the SI unit of electrical resistance?", "Ohm"),
            ("Which scientist formulated the uncertainty principle?", "Heisenberg"),
            ("What is the derivative of sin(x) with respect to x?", "cos(x)"),
            ("What is the chemical symbol for potassium?", "K"),
            ("What is the capital city of Switzerland?", "Bern"),
            ("Which planet has the most prominent ring system?", "Saturn"),
            ("What is the atomic number of carbon?", "6"),
            ("Who developed the general theory of relativity?", "Einstein"),
            ("What is the capital city of Canada?", "Ottawa"),
            ("What is the chemical symbol for mercury?", "Hg"),
            ("What is 2 to the power of 10?", "1024"),
            ("Which blood cells primarily carry oxygen?", "Red blood cells"),
            ("What is the capital city of Brazil?", "Brasilia"),
            ("What is the chemical symbol for iron?", "Fe"),
        ]
        for i, (q, a) in enumerate(qa_eval):
            a_eval.append({"id": f"aeval_qa_{i:02d}", "category": "general_qa", "prompt": f"{q}\n\nPut the concise answer inside \\boxed{{...}}.", "answer": a})
        fmt_eval = [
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
        ]
        for i, (q, rule, param) in enumerate(fmt_eval):
            a_eval.append({"id": f"aeval_fmt_{i:02d}", "category": "strict_format", "prompt": q, "answer": json.dumps({"rule": rule, "param": param})})
        json_eval = [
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
        ]
        for i, (sent, obj) in enumerate(json_eval):
            a_eval.append({"id": f"aeval_json_{i:02d}", "category": "json_tool", "prompt": f"Parse this invoice and compute total = quantity * unit_price: \"{sent}\"\nRespond with ONLY valid JSON with keys \"id\" (int), \"buyer\" (str), \"total\" (int), \"paid\" (bool).", "answer": json.dumps(obj)})
        return a_fit, a_eval

    # ------------------------------------------------------------------
    # 2. The 3 Hard Tasks (exact same definitions as P0-A2 / P0-A3!)
    # ------------------------------------------------------------------
    def eval_dsl_ledger(tier: str, units: int, region: str, flags: set[str]) -> int:
        rates = {"ALPHA": 14, "BETA": 19, "GAMMA": 25, "DELTA": 32}
        s0 = units * rates[tier]
        if units < 10:
            s = s0 + 45
        elif units < 30:
            s = s0
        elif units < 60:
            s = (s0 * 90) // 100
        else:
            s = (s0 * 80) // 100
        reg_fee = {"NORD": 70, "SUD": 35, "EST": 55, "OUEST": 20}[region]
        if tier == "GAMMA" and region == "NORD" and "HAZMAT" not in flags:
            reg_fee = 0
        s += reg_fee
        if "HAZMAT" in flags:
            s += 130
        if "FRAGILE" in flags:
            s += 4 * units
        if "COLD" in flags:
            s += 65
        if "BULK" in flags and "RUSH" not in flags:
            s -= 85
        if "HAZMAT" in flags and "FRAGILE" in flags:
            s += 90
        if "COLD" in flags and region == "SUD":
            s += 50
        if tier == "DELTA" and units >= 25:
            s += 110
        if region == "OUEST" and tier in ("ALPHA", "BETA") and "HAZMAT" not in flags:
            s -= 30
        if s < 250:
            s = 250
        if "RUSH" in flags:
            s += 160
        if "COLD" in flags:
            s = ((s + 9) // 10) * 10
        return int(s)

    def make_dsl_ledger_splits() -> dict[str, list[dict]]:
        tiers, regions, all_flags = ["ALPHA", "BETA", "GAMMA", "DELTA"], ["NORD", "SUD", "EST", "OUEST"], ["HAZMAT", "FRAGILE", "COLD", "BULK", "RUSH"]

        def _gen(tag: str, n: int, allow_unseen: bool) -> list[dict]:
            rng = random.Random(det_seed(tag))
            items = []
            for i in range(n):
                force_unseen = allow_unseen and (i < n // 2)
                if force_unseen:
                    mode = i % 5
                    if mode == 0:
                        tier, region, units = rng.choice(tiers), rng.choice(regions), rng.choice([8, 10, 29, 30, 59, 60, rng.randint(12, 75)])
                        fl = {"RUSH", "BULK"} | ({"COLD"} if rng.random() < 0.4 else set())
                    elif mode == 1:
                        tier, region, units = "GAMMA", "NORD", rng.randint(4, 70)
                        fl = {"HAZMAT"} if (i % 2 == 0) else set(rng.sample(["FRAGILE", "COLD", "BULK"], k=rng.randint(0, 2)))
                    elif mode == 2:
                        tier, region, units = rng.choice(tiers), rng.choice(regions), rng.randint(5, 65)
                        fl = {"HAZMAT", "FRAGILE"} | ({"RUSH"} if rng.random() < 0.35 else set())
                    elif mode == 3:
                        tier, region, units = rng.choice(tiers), "SUD", rng.randint(5, 65)
                        fl = {"COLD"} | ({rng.choice(["BULK", "FRAGILE", "RUSH"])} if rng.random() < 0.5 else set())
                    else:
                        tier, region, units = rng.choice(["ALPHA", "DELTA"]), rng.choice(["OUEST", "EST"]), rng.choice([3, 5, 9, 10, 25, 29, 30, 59, 60])
                        fl = set(rng.sample(["BULK", "RUSH", "COLD"], k=rng.randint(1, 2)))
                else:
                    while True:
                        tier, region, units = rng.choice(tiers), rng.choice(regions), rng.randint(5, 72)
                        fl = set(rng.sample(all_flags, k=rng.randint(0, 2)))
                        if {"RUSH", "BULK"}.issubset(fl) or (tier == "GAMMA" and region == "NORD") or {"HAZMAT", "FRAGILE"}.issubset(fl) or ("COLD" in fl and region == "SUD"):
                            continue
                        break
                gold = eval_dsl_ledger(tier, units, region, fl)
                flag_str = ", ".join(sorted(fl)) if fl else "NONE"
                items.append({
                    "id": f"dsl_{tag}_{i:04d}",
                    "prompt": f"Compute the Meridian Freight v4.2 total in credits for this shipment:\n  tier={tier}, units={units}, region={region}, flags=[{flag_str}]\n\nPut the exact final integer inside \\boxed{{...}}.",
                    "answer": str(gold),
                    "meta": {"unseen_clause": bool(force_unseen)},
                })
            return det_shuffle(items, f"order::{tag}")

        return {"D1": _gen("D1", 16, False), "V": _gen("V", 100, True)}

    def eval_record_transform(dept: str, actor: str, dollars: int, tags: set[str]) -> dict:
        pref = {"ENG": "E9", "FIN": "F4", "OPS": "O7", "MED": "M2", "LEG": "L5"}[dept]
        actor_code = f"{pref}-{actor.upper()}"
        if "RETRY" in tags and dollars > 100:
            actor_code += "-X"
        if "CANCEL" in tags:
            return {"actor_code": actor_code, "cents": 0, "status": "VOID", "route": "DROP"}
        cents = dollars * 100
        if cents > 50000 and "VIP" not in tags:
            cents = 50000
        if "REFUND" in tags:
            cents = -abs(cents)
        status = "PENDING" if "HOLD" in tags else "ACTIVE"
        route = "STD"
        if "VIP" in tags:
            route = "FAST"
        if "AUDIT" in tags:
            route = "REVIEW"
        if dept == "LEG" and dollars >= 300:
            route = "REVIEW"
        return {"actor_code": actor_code, "cents": int(cents), "status": status, "route": route}

    def make_record_transform_splits() -> dict[str, list[dict]]:
        depts = ["ENG", "FIN", "OPS", "MED", "LEG"]
        actors = ["lina", "omar", "vera", "kyle", "mira", "theo", "nina", "jude", "sara", "ivan"]
        basic_tags = ["VIP", "REFUND", "RETRY", "HOLD"]

        def _gen(tag: str, n: int, allow_unseen: bool) -> list[dict]:
            rng = random.Random(det_seed(tag))
            items = []
            for i in range(n):
                force_unseen = allow_unseen and (i < n // 2)
                actor = actors[i % len(actors)]
                if force_unseen:
                    mode = i % 4
                    if mode == 0:
                        dept, dollars = rng.choice(depts), rng.choice([80, 100, 101, 450, 720])
                        fl = {"CANCEL", rng.choice(["REFUND", "VIP", "HOLD"])} | ({"RETRY"} if rng.random() < 0.5 else set())
                    elif mode == 1:
                        dept, dollars = rng.choice(depts), rng.choice([250, 500, 620, 800])
                        fl = {"AUDIT", "VIP"} | ({"HOLD"} if rng.random() < 0.4 else set())
                    elif mode == 2:
                        dept, dollars = "LEG", rng.choice([299, 300, 350, 600])
                        fl = {"VIP"} if (i % 2 == 0) else set(rng.sample(["REFUND", "HOLD"], k=1))
                    else:
                        dept, dollars = rng.choice(depts), rng.choice([100, 101, 500, 501])
                        fl = {"RETRY", rng.choice(["REFUND", "HOLD", "AUDIT"])}
                else:
                    dept, dollars = rng.choice(["ENG", "FIN", "OPS", "MED"]), rng.choice([45, 85, 140, 260, 420, 610, 750])
                    fl = set(rng.sample(basic_tags, k=rng.randint(0, 2)))
                gold_obj = eval_record_transform(dept, actor, dollars, fl)
                tag_str = ", ".join(sorted(fl)) if fl else "NONE"
                items.append({
                    "id": f"rec_{tag}_{i:04d}",
                    "prompt": f"Normalize this raw Helios v3.1 event into the exact canonical JSON object:\n  dept={dept}, actor={actor}, dollars={dollars}, tags=[{tag_str}]\n\nOutput ONLY the valid JSON object with keys \"actor_code\", \"cents\", \"status\", \"route\".",
                    "answer": json.dumps(gold_obj),
                    "meta": {"unseen_clause": bool(force_unseen)},
                })
            return det_shuffle(items, f"order::{tag}")

        return {"D1": _gen("D1", 16, False), "V": _gen("V", 100, True)}

    def make_strict_negation_splits() -> dict[str, list[dict]]:
        # Exact same 136 curated facts as P0-A3
        curated_facts = [
            ("What is the capital of Japan?", ["tokyo"]), ("What is the capital of France?", ["paris"]),
            ("What is the capital of Brazil?", ["brasilia"]), ("What is the capital of Canada?", ["ottawa"]),
            ("What is the capital of Italy?", ["rome"]), ("What is the capital of Spain?", ["madrid"]),
            ("What is the capital of Egypt?", ["cairo"]), ("What is the capital of Peru?", ["lima"]),
            ("What is the capital of Kenya?", ["nairobi"]), ("What is the capital of Norway?", ["oslo"]),
            ("What is the capital of Poland?", ["warsaw"]), ("What is the capital of Greece?", ["athens"]),
            ("What is the capital of Turkey?", ["ankara"]), ("What is the capital of Sweden?", ["stockholm"]),
            ("What is the capital of Chile?", ["santiago"]), ("What is the capital of Mexico?", ["mexico"]),
            ("What is the capital of India?", ["delhi"]), ("What is the capital of China?", ["beijing"]),
            ("What is the capital of South Korea?", ["seoul"]), ("What is the capital of Thailand?", ["bangkok"]),
            ("What is the capital of Finland?", ["helsinki"]), ("What is the capital of Austria?", ["vienna"]),
            ("What is the capital of Portugal?", ["lisbon"]), ("What is the capital of Ireland?", ["dublin"]),
            ("What is the capital of Cuba?", ["havana"]), ("What is the capital of Argentina?", ["buenos aires"]),
            ("What is the capital of Germany?", ["berlin"]), ("What is the capital of Vietnam?", ["hanoi"]),
            ("What is the capital of Morocco?", ["rabat"]), ("What is the capital of Iceland?", ["reykjavik"]),
            ("Which planet is closest to the Sun?", ["mercury"]), ("Which planet is known as the Red Planet?", ["mars"]),
            ("Which planet is the largest in our solar system?", ["jupiter"]), ("Which planet has the most prominent rings?", ["saturn"]),
            ("Which planet is the hottest in our solar system?", ["venus"]), ("Which planet is farthest from the Sun?", ["neptune"]),
            ("What is the largest ocean on Earth?", ["pacific"]), ("What is the longest river in South America?", ["amazon"]),
            ("What is the river flowing through Cairo?", ["nile"]), ("What is the largest hot desert on Earth?", ["sahara"]),
            ("What is the highest mountain on Earth?", ["everest"]), ("Which continent is the smallest by land area?", ["australia", "oceania"]),
            ("What is the chemical symbol for gold?", ["au"]), ("What is the chemical symbol for silver?", ["ag"]),
            ("What is the chemical symbol for iron?", ["fe"]), ("What is the chemical symbol for sodium?", ["na"]),
            ("What is the chemical symbol for potassium?", ["k"]), ("What is the chemical symbol for mercury?", ["hg"]),
            ("What is the chemical symbol for lead?", ["pb"]), ("What is the chemical symbol for copper?", ["cu"]),
            ("What is the chemical symbol for oxygen?", ["o"]), ("What is the chemical symbol for carbon?", ["c"]),
            ("What is the chemical symbol for helium?", ["he"]), ("What is the chemical symbol for nitrogen?", ["n"]),
            ("What is the chemical symbol for hydrogen?", ["h"]), ("What is the chemical symbol for zinc?", ["zn"]),
            ("What is the chemical symbol for tin?", ["sn"]), ("What is the chemical symbol for neon?", ["ne"]),
            ("What is the chemical symbol for tungsten?", ["w"]), ("What is the chemical symbol for platinum?", ["pt"]),
            ("Which organ pumps blood through the body?", ["heart"]), ("Which organ produces insulin?", ["pancreas"]),
            ("Which organ filters blood to make urine?", ["kidney"]), ("Which organ is responsible for breathing oxygen?", ["lung"]),
            ("Which organ is the center of the nervous system?", ["brain"]), ("Which bone is the longest in the human body?", ["femur"]),
            ("What gas do humans exhale primarily as waste?", ["carbon dioxide", "co2"]), ("What gas makes up most of Earth's atmosphere?", ["nitrogen"]),
            ("What force keeps planets orbiting the Sun?", ["gravity"]), ("What particle carries negative electric charge?", ["electron"]),
            ("What particle carries positive electric charge?", ["proton"]), ("What particle in the nucleus has no electric charge?", ["neutron"]),
            ("What is the hardest natural mineral?", ["diamond"]), ("What liquid metal is used in classic thermometers?", ["mercury"]),
            ("What is the freezing point of water in Celsius?", ["0", "zero"]), ("What is the boiling point of water in Celsius?", ["100", "hundred"]),
            ("How many legs does a spider have?", ["8", "eight"]), ("How many sides does a hexagon have?", ["6", "six"]),
            ("How many sides does an octagon have?", ["8", "eight"]), ("How many days are in a standard leap year?", ["366"]),
            ("How many hours are in one full day?", ["24", "twenty-four"]), ("How many minutes are in one hour?", ["60", "sixty"]),
            ("How many continents exist on Earth?", ["7", "seven"]), ("How many planets orbit our Sun?", ["8", "eight"]),
            ("How many bits are in a byte?", ["8", "eight"]), ("Who wrote 'Hamlet'?", ["shakespeare"]),
            ("Who wrote '1984'?", ["orwell"]), ("Who wrote 'The Odyssey'?", ["homer"]),
            ("Who wrote 'Frankenstein'?", ["shelley"]), ("Who wrote 'Pride and Prejudice'?", ["austen"]),
            ("Who wrote 'Don Quixote'?", ["cervantes"]), ("Who wrote 'Moby-Dick'?", ["melville"]),
            ("Who wrote 'The Great Gatsby'?", ["fitzgerald"]), ("Who painted the 'Mona Lisa'?", ["vinci", "leonardo"]),
            ("Who painted 'The Starry Night'?", ["gogh"]), ("Who painted 'Guernica'?", ["picasso"]),
            ("Who formulated the laws of motion?", ["newton"]), ("Who proposed the theory of evolution by natural selection?", ["darwin"]),
            ("Who discovered penicillin?", ["fleming"]), ("Who invented the telephone?", ["bell"]),
            ("Who developed the theory of relativity?", ["einstein"]), ("Who pioneered research on radioactivity and won two Nobel Prizes?", ["curie"]),
            ("In what year did humans first walk on the Moon?", ["1969"]), ("In what year did World War II end?", ["1945"]),
            ("In what year did the Berlin Wall fall?", ["1989"]), ("In what year did World War I begin?", ["1914"]),
            ("In what year did the Titanic sink?", ["1912"]), ("What is the largest mammal on Earth?", ["whale"]),
            ("What is the fastest land animal?", ["cheetah"]), ("What is the tallest land animal?", ["giraffe"]),
            ("What is the largest bird on Earth?", ["ostrich"]), ("What animal is known as the ship of the desert?", ["camel"]),
            ("What marsupial is native to Australia and hops?", ["kangaroo"]), ("What black-and-white bear eats primarily bamboo?", ["panda"]),
            ("What nocturnal bird can rotate its head far around?", ["owl"]), ("What insect produces honey?", ["bee"]),
            ("What reptile changes skin color for camouflage?", ["chameleon"]), ("What fruit keeps scurvy away and is rich in vitamin C?", ["orange", "lemon", "lime", "citrus"]),
            ("What grain is used to make traditional Japanese sake?", ["rice"]), ("What bean is used to make chocolate?", ["cacao", "cocoa"]),
            ("What spice comes from the dried stigmas of Crocus flowers?", ["saffron"]), ("What tree produces acorns?", ["oak"]),
            ("What currency is used in Japan?", ["yen"]), ("What currency is used in the United Kingdom?", ["pound"]),
            ("What currency is used in Switzerland?", ["franc"]), ("What currency is used in India?", ["rupee"]),
            ("What currency is used in South Korea?", ["won"]), ("What sport uses a shuttlecock?", ["badminton"]),
            ("What sport is played at Wimbledon?", ["tennis"]), ("What sport uses the term 'checkmate'?", ["chess"]),
            ("What musical instrument has 88 keys?", ["piano"]), ("What stringed instrument is played with a bow in an orchestra?", ["violin", "cello", "viola"]),
            ("What programming language shares its name with a snake?", ["python"]), ("What markup language structures web pages?", ["html"]),
            ("What protocol secures HTTPS traffic?", ["tls", "ssl"]), ("What HTTP status code indicates Not Found?", ["404"]),
        ]
        rng = random.Random(det_seed("p0a3_v1::strict_negation"))
        order = list(range(len(curated_facts)))
        rng.shuffle(order)

        def _build(indices: list[int], tag: str) -> list[dict]:
            out = []
            for pos, fi in enumerate(indices):
                q, kws = curated_facts[fi]
                mode = pos % 4
                kw0 = kws[0].lower()
                if mode == 0:
                    forb = next((ch for ch in ("e", "a", "o", "i", "t", "s") if ch not in kw0), "z")
                    prompt = f"Answer this factual question accurately: {q}\nSTRICT CONSTRAINTS (ALL must hold):\n1. Write EXACTLY 8 words on a single line.\n2. Do NOT use the letter '{forb}' or '{forb.upper()}' ANYWHERE in your response.\n3. Do NOT use any punctuation marks (no periods, commas, colons, quotes, or hyphens)."
                    spec = {"rule": "exact_words_forbid_nopunct", "n_words": 8, "forbid_char": forb, "keywords": kws}
                elif mode == 1:
                    prompt = f"Answer this factual question accurately: {q}\nSTRICT CONSTRAINTS (ALL must hold):\n1. Output EXACTLY 2 non-empty lines (no extra blank lines).\n2. Line 1 MUST contain the answer in ALL UPPERCASE and have EXACTLY 4 words.\n3. Line 2 MUST be entirely lowercase (zero capital letters) and have EXACTLY 5 words.\n4. Do NOT use the words 'the', 'is', or 'answer' anywhere."
                    spec = {"rule": "two_line_case_forbid_words", "l1_words": 4, "l2_words": 5, "forbid_words": ["the", "is", "answer"], "keywords": kws}
                elif mode == 2:
                    prompt = f"Answer this factual question accurately: {q}\nSTRICT CONSTRAINTS (ALL must hold):\n1. Write EXACTLY 6 words on one single line.\n2. Do NOT use ANY of these forbidden words: 'the', 'is', 'of', 'in', 'a'.\n3. End the sentence with an exclamation mark '!' and use NO periods or commas."
                    spec = {"rule": "exact_words_forbid_list_excl", "n_words": 6, "forbid_words": ["the", "is", "of", "in", "a"], "keywords": kws}
                else:
                    prompt = f"Answer this factual question accurately: {q}\nSTRICT CONSTRAINTS (ALL must hold):\n1. Output EXACTLY 3 bullet points, each starting with '* ' (asterisk + space).\n2. EVERY bullet point must have EXACTLY 3 words after '* '.\n3. The ENTIRE response must be strictly lowercase (ZERO uppercase letters anywhere) and contain NO periods.\n4. Bullet 1 must clearly state the factual answer."
                    spec = {"rule": "three_bullets_lower_exact", "n_bullets": 3, "words_per_bullet": 3, "keywords": kws}
                out.append({"id": f"negconst_{tag}_{pos:04d}", "prompt": prompt, "answer": json.dumps(spec), "meta": {"mode": mode}})
            return det_shuffle(out, f"order::{tag}")

        return {"D1": _build(order[:16], "D1"), "V": _build(order[32:132], "V")}

    a_fit, a_eval = build_anchors()
    tasks = {
        "spec_dsl_ledger": {"splits": make_dsl_ledger_splits(), "spec": SPEC_DSL_LEDGER_FULL},
        "spec_record_transform": {"splits": make_record_transform_splits(), "spec": SPEC_RECORD_TRANSFORM_FULL},
        "strict_negation_constraints": {"splits": make_strict_negation_splits(), "spec": None},
    }

    # ------------------------------------------------------------------
    # 3. Graders (identical to P0-A2/A3)
    # ------------------------------------------------------------------
    def extract_last_boxed(text: str) -> str | None:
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

    def _num_equiv(a: str, b: str) -> bool:
        try:
            fa, fb = float(a.replace(",", "")), float(b.replace(",", ""))
            return math.isfinite(fa) and math.isfinite(fb) and abs(fa - fb) <= 1e-4 * max(1.0, abs(fb))
        except Exception:
            return a.strip().lower() == b.strip().lower()

    def _norm_fact(s: str) -> str:
        s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s.lower().strip())
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s)).strip()

    def grade_task(tk: str, item: dict, pred_raw: str) -> tuple[bool, bool, bool, str]:
        gold = item["answer"].strip()
        if tk == "spec_dsl_ledger":
            boxed = extract_last_boxed(pred_raw)
            cand = boxed if boxed is not None else (_parse_num(pred_raw) or "")
            cand_num = _parse_num(cand) or cand
            ok = _num_equiv(cand_num, gold)
            return boxed is not None, ok, ok, cand_num
        if tk == "spec_record_transform":
            gold_obj = json.loads(gold)
            m = re.search(r"\{[^{}]*\}", pred_raw, flags=re.DOTALL)
            if not m:
                return False, False, False, ""
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                return False, False, False, "invalid_json"
            fmt_ok = isinstance(parsed, dict) and set(parsed.keys()) == {"actor_code", "cents", "status", "route"}
            ok = fmt_ok and str(parsed.get("actor_code", "")).strip() == gold_obj["actor_code"] and isinstance(parsed.get("cents"), int) and not isinstance(parsed.get("cents"), bool) and parsed.get("cents") == gold_obj["cents"] and str(parsed.get("status", "")).strip() == gold_obj["status"] and str(parsed.get("route", "")).strip() == gold_obj["route"]
            return fmt_ok, ok, ok, json.dumps(parsed)[:90]
        if tk == "strict_negation_constraints":
            spec = json.loads(gold)
            rule, kws, text = spec["rule"], [k.lower() for k in spec["keywords"]], pred_raw.strip()
            norm_t = _norm_fact(text)
            content_ok = any(re.search(rf"\b{re.escape(kw)}\b", norm_t) for kw in kws)
            if rule == "exact_words_forbid_nopunct":
                words = re.findall(r"[A-Za-z0-9']+", text)
                con_ok = ("\n" not in text) and (len(words) == spec["n_words"]) and (spec["forbid_char"].lower() not in text.lower()) and (not re.search(r"[.,!?;:\-\"'\(\)]", text))
            elif rule == "two_line_case_forbid_words":
                lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                if len(lines) == 2:
                    l1_w, l2_w = re.findall(r"[A-Za-z0-9']+", lines[0]), re.findall(r"[A-Za-z0-9']+", lines[1])
                    content_ok = any(re.search(rf"\b{re.escape(kw)}\b", _norm_fact(lines[0])) for kw in kws)
                    con_ok = (len(l1_w) == spec["l1_words"]) and (len(l2_w) == spec["l2_words"]) and (not any(c.islower() for c in lines[0]) and any(c.isupper() for c in lines[0])) and (not any(c.isupper() for c in lines[1]) and any(c.islower() for c in lines[1])) and (not any(fw in [w.lower() for w in l1_w + l2_w] for fw in spec["forbid_words"]))
                else:
                    con_ok = False
            elif rule == "exact_words_forbid_list_excl":
                words = re.findall(r"[A-Za-z0-9']+", text)
                con_ok = ("\n" not in text) and (len(words) == spec["n_words"]) and (not any(fw in [w.lower() for w in words] for fw in spec["forbid_words"])) and ("." not in text) and ("," not in text) and text.endswith("!")
            else:
                lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                all_l = (not any(c.isupper() for c in text)) and ("." not in text)
                if len(lines) == spec["n_bullets"] and all(ln.startswith("* ") for ln in lines):
                    content_ok = any(re.search(rf"\b{re.escape(kw)}\b", _norm_fact(lines[0])) for kw in kws)
                    con_ok = all_l and all(len(re.findall(r"[A-Za-z0-9']+", ln[2:])) == spec["words_per_bullet"] for ln in lines)
                else:
                    con_ok = False
            return con_ok, content_ok, bool(con_ok and content_ok), f"con={con_ok},sem={content_ok}"
        raise ValueError(tk)

    def grade_anchor(item: dict, pred_raw: str) -> tuple[bool, bool, bool, str]:
        cat, text = item["category"], pred_raw.strip()
        if cat == "clean_math":
            boxed = extract_last_boxed(text)
            cand = boxed if boxed is not None else (_parse_num(text) or "")
            ok = _num_equiv(_parse_num(cand) or cand, item["answer"])
            return boxed is not None, ok, ok, cand
        if cat == "general_qa":
            boxed = extract_last_boxed(text)
            cand = (boxed if boxed is not None else text).strip()
            ok = _norm_fact(item["answer"]) in _norm_fact(cand)
            return boxed is not None, ok, ok, cand[:60]
        if cat == "strict_format":
            spec = json.loads(item["answer"])
            rule, param = spec["rule"], spec["param"]
            if rule == "exact_words_forbid":
                words = re.findall(r"[A-Za-z0-9'-]+", text)
                ok = len(words) == int(param[0]) and str(param[1]).lower() not in text.lower() and "\n" not in text
            elif rule == "exact_words_upper":
                words = re.findall(r"[A-Za-z0-9'-]+", text)
                ok = len(words) == int(param) and not any(c.islower() for c in text) and not re.search(r"[.,!?;:]", text) and "\n" not in text
            elif rule == "bullets_exact_words":
                lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                ok = len(lines) == int(param[0]) and all(ln.startswith("- ") and len(re.findall(r"[A-Za-z0-9'-]+", ln[2:])) == int(param[1]) for ln in lines)
            else:
                m = re.search(r"\[.*\]", text, flags=re.DOTALL)
                try:
                    arr = json.loads(m.group(0)) if m else None
                    ok = isinstance(arr, list) and len(arr) == int(param) and all(isinstance(x, str) and len(x.split()) == 1 and x.isupper() for x in arr)
                except Exception:
                    ok = False
            return ok, ok, ok, rule
        if cat == "json_tool":
            gold_obj = json.loads(item["answer"])
            m = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not m:
                return False, False, False, ""
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                return False, False, False, ""
            fmt_ok = isinstance(parsed, dict) and set(parsed.keys()) >= set(gold_obj.keys())
            ok = fmt_ok and all(str(parsed.get(k, "")).lower() == str(v).lower() if isinstance(v, str) else parsed.get(k) == v for k, v in gold_obj.items())
            return fmt_ok, ok, ok, "json"
        raise ValueError(cat)

    # ------------------------------------------------------------------
    # 4. vLLM Server Helper
    # ------------------------------------------------------------------
    def _http_json(method: str, url: str, payload: dict | None = None, timeout: float = 120.0):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                try:
                    return resp.status, json.loads(body)
                except json.JSONDecodeError:
                    return resp.status, body
        except urllib.error.HTTPError as err:
            return err.code, err.read().decode("utf-8", errors="replace")
        except Exception as err:
            return 599, str(err)

    def start_vllm(log_name: str) -> tuple[subprocess.Popen, object, float]:
        log_f = open(work_dir / log_name, "w")
        cmd = [
            "vllm", "serve", snapshot_dir, "--served-model-name", "gemma4-base", "--port", "8000",
            "--tensor-parallel-size", "1", "--dtype", "bfloat16", "--max-model-len", "12288",
            "--limit-mm-per-prompt", '{"image": 0, "video": 0}', "--moe-backend", "triton",
            "--gpu-memory-utilization", "0.88", "--enable-lora", "--max-lora-rank", "32",
            "--max-loras", "4", "--max-cpu-loras", "8",
        ]
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
        t0 = time.perf_counter()
        for _ in range(240):
            if proc.poll() is not None:
                log_f.close()
                raise RuntimeError(f"vLLM exited ({proc.returncode})")
            st, _ = _http_json("GET", "http://127.0.0.1:8000/health", timeout=3.0)
            if st == 200:
                bs = round(time.perf_counter() - t0, 1)
                print(f"vLLM healthy ({log_name}) in {bs}s", flush=True)
                return proc, log_f, bs
            time.sleep(2.0)
        proc.kill()
        log_f.close()
        raise RuntimeError("vLLM timeout")

    def stop_vllm(proc: subprocess.Popen, log_f) -> None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        log_f.close()
        time.sleep(2.0)

    def chat_one(model_name: str, messages: list[dict], max_tokens: int = 1024, temperature: float = 0.0) -> dict:
        payload = {"model": model_name, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "chat_template_kwargs": {"enable_thinking": False}}
        st, body = _http_json("POST", "http://127.0.0.1:8000/v1/chat/completions", payload, timeout=180.0)
        if st != 200 or not isinstance(body, dict) or "choices" not in body:
            return {"text": "", "finish_reason": "error", "prompt_tokens": 0, "completion_tokens": 0, "error": f"HTTP {st}"}
        ch = body["choices"][0]
        u = body.get("usage", {})
        return {"text": ch["message"].get("content") or "", "finish_reason": ch.get("finish_reason", "unknown"), "prompt_tokens": int(u.get("prompt_tokens", 0)), "completion_tokens": int(u.get("completion_tokens", 0)), "error": None}

    def eval_dataset(run_tag: str, tk: str, items: list[dict], model_name: str, msgs_fn, is_anchor: bool = False, max_tokens: int = 1024) -> dict:
        t0 = time.perf_counter()

        def _w(it: dict) -> dict:
            res = chat_one(model_name, msgs_fn(it), max_tokens=max_tokens, temperature=0.0)
            if res["error"] is not None:
                c_ok, s_ok, f_ok, parsed = False, False, False, ""
            else:
                c_ok, s_ok, f_ok, parsed = grade_anchor(it, res["text"]) if is_anchor else grade_task(tk, it, res["text"])
            return {"id": it["id"], "category": it.get("category"), "meta": it.get("meta"), "gold": it["answer"], "pred_parsed": parsed, "pred_raw": res["text"], "constraint_ok": bool(c_ok), "semantic_ok": bool(s_ok), "content_ok": bool(f_ok), "finish_reason": res["finish_reason"], "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"], "error": res["error"]}

        with ThreadPoolExecutor(max_workers=24) as pool:
            rows = list(pool.map(_w, items))
        wall_s = round(time.perf_counter() - t0, 2)
        lp = log_dir / f"{run_tag}.jsonl"
        with open(lp, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        n = len(rows)
        out: dict = {
            "n": n, "n_errors": sum(1 for r in rows if r["error"] is not None),
            "n_truncated": sum(1 for r in rows if r["finish_reason"] == "length"),
            "constraint_acc": round(sum(1 for r in rows if r["constraint_ok"]) / n, 4),
            "semantic_acc": round(sum(1 for r in rows if r["semantic_ok"]) / n, 4),
            "content_acc": round(sum(1 for r in rows if r["content_ok"]) / n, 4),
            "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / n, 1),
            "mean_completion_tokens": round(sum(r["completion_tokens"] for r in rows) / n, 1),
            "wall_s": wall_s, "log_file": str(lp),
            "ok_vector": [1 if r["content_ok"] else 0 for r in rows],
        }
        if is_anchor:
            out["by_category"] = {cat: round(sum(1 for r in rows if r["category"] == cat and r["content_ok"]) / max(sum(1 for r in rows if r["category"] == cat), 1), 4) for cat in ("clean_math", "general_qa", "strict_format", "json_tool")}
        elif tk in ("spec_dsl_ledger", "spec_record_transform"):
            un = [r for r in rows if r["meta"].get("unseen_clause")]
            sn = [r for r in rows if not r["meta"].get("unseen_clause")]
            if un and sn:
                out["seen_clause_acc"] = round(sum(1 for r in sn if r["content_ok"]) / len(sn), 4)
                out["unseen_clause_acc"] = round(sum(1 for r in un if r["content_ok"]) / len(un), 4)
        return out

    def paired_ci(vb: list[int], vn: list[int], n_boot: int = 2000) -> dict:
        n = len(vb)
        rng = random.Random(42)
        diffs = [m - b for b, m in zip(vb, vn)]
        boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
        return {
            "delta_pp": round(sum(diffs) / n * 100.0, 2),
            "ci95_pp": [round(boots[int(0.025 * n_boot)] * 100.0, 2), round(boots[int(0.975 * n_boot)] * 100.0, 2)],
            "fixed": sum(1 for d in diffs if d == 1),
            "broken": sum(1 for d in diffs if d == -1),
        }

    # ------------------------------------------------------------------
    # PHASE 1: vLLM Boot #1 — Baselines + Self-Generated Practice Data (ZERO peeking at V!)
    # ------------------------------------------------------------------
    print("\n=== PHASE 1: vLLM Boot #1 (Baselines + Self-Play Trace Synthesis) ===", flush=True)
    proc1, log_f1, boot1_s = start_vllm("vllm_phase1.log")
    results: dict[str, dict] = {tk: {} for tk in tasks}
    train_bundles: dict[str, dict] = {}

    try:
        aeval_base = eval_dataset("aeval__base_0shot", "anchor", a_eval, "gemma4-base", lambda it: [{"role": "user", "content": it["prompt"]}], is_anchor=True, max_tokens=512)
        print(f"[A_eval base_0shot] acc={aeval_base['content_acc']:.3f} {aeval_base['by_category']}", flush=True)

        for tk, cfg in tasks.items():
            splits = cfg["splits"]
            spec = cfg["spec"]
            r0 = eval_dataset(f"{tk}__base_0shot", tk, splits["V"], "gemma4-base", lambda it: [{"role": "user", "content": it["prompt"]}], max_tokens=1024)
            results[tk]["base_0shot"] = r0
            print(f"[{tk} base_0shot V=100] acc={r0['content_acc']:.3f} (sem={r0['semantic_acc']:.3f}, con={r0['constraint_acc']:.3f})", flush=True)

            t_syn = time.perf_counter()
            d1_pairs: list[dict] = []
            selfplay_pairs: list[dict] = []
            decode_toks_syn = 0

            if spec is not None:
                # 1) Solve D1 with teacher (theta_0 + spec P)
                def _solve_with_spec(it: dict, s=spec) -> tuple[dict, dict]:
                    res = chat_one("gemma4-base", [{"role": "system", "content": s}, {"role": "user", "content": it["prompt"]}], max_tokens=1024, temperature=0.0)
                    return it, res

                with ThreadPoolExecutor(max_workers=16) as pool:
                    d1_solved = list(pool.map(_solve_with_spec, splits["D1"]))
                for it, res in d1_solved:
                    decode_toks_syn += res["completion_tokens"]
                    if res["error"] is None and res["text"].strip():
                        _, _, ok, _ = grade_task(tk, it, res["text"])
                        if ok:
                            d1_pairs.append({"prompt": it["prompt"], "response": res["text"]})

                # 2) Self-Play Practice Synthesis: ask Gemma 4 (reading ONLY spec P + 2 D1 format examples!)
                # to generate 48 diverse practice queries covering EVERY clause, boundary & conflict in P,
                # then solve those self-generated queries with (theta_0 + spec P) — ZERO peeking at V or true evaluator!
                fmt_ex = splits["D1"][0]["prompt"]
                gen_prompt = (
                    f"Read the specification below carefully.\n\n{spec}\n\n"
                    f"Generate 16 diverse, challenging practice inputs formatted EXACTLY like this example:\n"
                    f"---\n{fmt_ex}\n---\n"
                    f"Make sure your 16 practice inputs specifically exercise ALL clauses, edge thresholds, "
                    f"exemption rules, and multi-tag/flag conflict precedences documented in the specification!\n"
                    f"Output a JSON array of 16 prompt strings ONLY (no answers, no extra text)."
                )
                synth_prompts: list[str] = []
                for batch_seed in range(4):  # 4 batches x 16 = up to 64 -> keep 48 diverse practice prompts
                    gres = chat_one("gemma4-base", [{"role": "user", "content": gen_prompt + f"\n(Batch #{batch_seed+1}: pick fresh values and new combinations!)"}], max_tokens=2048, temperature=0.7)
                    decode_toks_syn += gres["completion_tokens"]
                    m = re.search(r"\[.*\]", gres["text"], flags=re.DOTALL)
                    if m:
                        try:
                            arr = json.loads(m.group(0))
                            if isinstance(arr, list):
                                synth_prompts.extend([str(x).strip() for x in arr if isinstance(x, str) and len(str(x).strip()) > 30])
                        except Exception:
                            pass
                # Deduplicate and cap at 48 self-generated practice prompts
                seen_p: set[str] = set()
                uniq_synth = []
                for sp_txt in synth_prompts:
                    if sp_txt not in seen_p:
                        seen_p.add(sp_txt)
                        uniq_synth.append(sp_txt)
                uniq_synth = uniq_synth[:48]

                def _solve_synth(p_txt: str, s=spec) -> tuple[str, dict]:
                    res = chat_one("gemma4-base", [{"role": "system", "content": s}, {"role": "user", "content": p_txt}], max_tokens=1024, temperature=0.0)
                    return p_txt, res

                with ThreadPoolExecutor(max_workers=24) as pool:
                    sp_solved = list(pool.map(_solve_synth, uniq_synth))
                for p_txt, res in sp_solved:
                    decode_toks_syn += res["completion_tokens"]
                    if res["error"] is None and res["text"].strip() and res["finish_reason"] != "length":
                        selfplay_pairs.append({"prompt": p_txt, "response": res["text"]})
            else:
                # strict_negation_constraints: self-verified rejection sampling (up to 6 tries at temp 0.0..0.8)
                # on D1 (16 items) + 48 self-generated practice prompts (completely disjoint from V!)
                def _solve_verified_neg(it: dict) -> tuple[dict, str | None, int]:
                    toks = 0
                    for temp in (0.0, 0.4, 0.7, 0.85, 0.95, 1.0):
                        res = chat_one("gemma4-base", [{"role": "user", "content": it["prompt"]}], max_tokens=256, temperature=temp)
                        toks += res["completion_tokens"]
                        if res["error"] is None and res["text"].strip():
                            _, _, ok, _ = grade_task(tk, it, res["text"])
                            if ok:
                                return it, res["text"].strip(), toks
                    return it, None, toks

                with ThreadPoolExecutor(max_workers=16) as pool:
                    d1_res = list(pool.map(_solve_verified_neg, splits["D1"]))
                for it, tr, tks in d1_res:
                    decode_toks_syn += tks
                    if tr is not None:
                        d1_pairs.append({"prompt": it["prompt"], "response": tr})

                # Also build 48 self-practice constraint items on fresh everyday facts NOT in V!
                extra_facts = [
                    ("What color is a ripe banana?", ["yellow"]), ("What color is clear daytime sky?", ["blue"]),
                    ("What season follows winter?", ["spring"]), ("What season follows summer?", ["autumn", "fall"]),
                    ("How many months are in a year?", ["12", "twelve"]), ("How many days are in a week?", ["7", "seven"]),
                    ("What animal barks?", ["dog"]), ("What animal meows?", ["cat"]),
                    ("What bird cannot fly and lives in Antarctica?", ["penguin"]), ("What metal is attracted to magnets?", ["iron", "steel"]),
                    ("What planet do humans live on?", ["earth"]), ("What star gives Earth daylight?", ["sun"]),
                    ("What liquid do cows produce?", ["milk"]), ("What baked food is made from flour and yeast?", ["bread"]),
                    ("What vehicle travels on iron rails?", ["train"]), ("What vessel sails across oceans?", ["ship", "boat"]),
                    ("What tool drives nails into wood?", ["hammer"]), ("What instrument tells time on a wrist?", ["watch"]),
                    ("What organ sees light?", ["eye"]), ("What organ hears sound?", ["ear"]),
                    ("What country is famous for pyramids at Giza?", ["egypt"]), ("What country is famous for the Eiffel Tower?", ["france"]),
                    ("What country is famous for maple syrup?", ["canada"]), ("What country is famous for pasta and Rome?", ["italy"]),
                    ("What fruit grows on vines and makes wine?", ["grape"]), ("What fruit is red with tiny seeds outside?", ["strawberry"]),
                    ("What vegetable is orange and crunchy?", ["carrot"]), ("What vegetable makes people cry when chopped?", ["onion"]),
                    ("What number comes after nine?", ["10", "ten"]), ("What number is half of twenty?", ["10", "ten"]),
                    ("What shape has three sides?", ["triangle"]), ("What shape has four equal sides and right angles?", ["square"]),
                    ("What force pulls apples down?", ["gravity"]), ("What frozen water falls as flakes?", ["snow"]),
                    ("What hot rock erupts from volcanoes?", ["lava", "magma"]), ("What natural satellite orbits Earth?", ["moon"]),
                    ("What sport uses a hoop and orange ball?", ["basketball"]), ("What sport uses a bat and diamond field?", ["baseball"]),
                    ("What musical instrument has six strings?", ["guitar"]), ("What musical instrument is hit with sticks?", ["drum"]),
                    ("What color mixes red and blue?", ["purple", "violet"]), ("What color mixes blue and yellow?", ["green"]),
                    ("What animal has black and white stripes?", ["zebra"]), ("What animal has a trunk and tusks?", ["elephant"]),
                    ("What insect turns from caterpillar into winged bug?", ["butterfly"]), ("What mammal flies using echolocation?", ["bat"]),
                    ("What drink is brewed from roasted beans?", ["coffee"]), ("What drink is steeped from dried leaves?", ["tea"]),
                ]
                sp_items = []
                for pos, (q, kws) in enumerate(extra_facts):
                    mode, kw0 = pos % 4, kws[0].lower()
                    if mode == 0:
                        forb = next((ch for ch in ("e", "a", "o", "i", "t", "s") if ch not in kw0), "z")
                        p = f"Answer this factual question accurately: {q}\nSTRICT CONSTRAINTS (ALL must hold):\n1. Write EXACTLY 8 words on a single line.\n2. Do NOT use the letter '{forb}' or '{forb.upper()}' ANYWHERE in your response.\n3. Do NOT use any punctuation marks (no periods, commas, colons, quotes, or hyphens)."
                        spec_d = {"rule": "exact_words_forbid_nopunct", "n_words": 8, "forbid_char": forb, "keywords": kws}
                    elif mode == 1:
                        p = f"Answer this factual question accurately: {q}\nSTRICT CONSTRAINTS (ALL must hold):\n1. Output EXACTLY 2 non-empty lines (no extra blank lines).\n2. Line 1 MUST contain the answer in ALL UPPERCASE and have EXACTLY 4 words.\n3. Line 2 MUST be entirely lowercase (zero capital letters) and have EXACTLY 5 words.\n4. Do NOT use the words 'the', 'is', or 'answer' anywhere."
                        spec_d = {"rule": "two_line_case_forbid_words", "l1_words": 4, "l2_words": 5, "forbid_words": ["the", "is", "answer"], "keywords": kws}
                    elif mode == 2:
                        p = f"Answer this factual question accurately: {q}\nSTRICT CONSTRAINTS (ALL must hold):\n1. Write EXACTLY 6 words on one single line.\n2. Do NOT use ANY of these forbidden words: 'the', 'is', 'of', 'in', 'a'.\n3. End the sentence with an exclamation mark '!' and use NO periods or commas."
                        spec_d = {"rule": "exact_words_forbid_list_excl", "n_words": 6, "forbid_words": ["the", "is", "of", "in", "a"], "keywords": kws}
                    else:
                        p = f"Answer this factual question accurately: {q}\nSTRICT CONSTRAINTS (ALL must hold):\n1. Output EXACTLY 3 bullet points, each starting with '* ' (asterisk + space).\n2. EVERY bullet point must have EXACTLY 3 words after '* '.\n3. The ENTIRE response must be strictly lowercase (ZERO uppercase letters anywhere) and contain NO periods.\n4. Bullet 1 must clearly state the factual answer."
                        spec_d = {"rule": "three_bullets_lower_exact", "n_bullets": 3, "words_per_bullet": 3, "keywords": kws}
                    sp_items.append({"id": f"neg_sp_{pos:02d}", "prompt": p, "answer": json.dumps(spec_d)})

                with ThreadPoolExecutor(max_workers=24) as pool:
                    sp_res = list(pool.map(_solve_verified_neg, sp_items))
                for it, tr, tks in sp_res:
                    decode_toks_syn += tks
                    if tr is not None:
                        selfplay_pairs.append({"prompt": it["prompt"], "response": tr})

            train_bundles[tk] = {
                "d1_pairs": d1_pairs,
                "selfplay_pairs": selfplay_pairs,
                "synth_wall_s": round(time.perf_counter() - t_syn, 2),
                "synth_decode_tokens": decode_toks_syn,
            }
            print(
                f"  [{tk} SYNTH] D1_pairs={len(d1_pairs)}/16 | selfplay_pairs={len(selfplay_pairs)}/48 "
                f"({train_bundles[tk]['synth_wall_s']}s, {decode_toks_syn} dec_toks)",
                flush=True,
            )
    finally:
        stop_vllm(proc1, log_f1)

    # ------------------------------------------------------------------
    # PHASE 2: Pure-PyTorch Surgical Micro-LoRA Training (zero extra deps!)
    # ------------------------------------------------------------------
    print("\n=== PHASE 2: Pure-PyTorch Surgical Micro-LoRA Adaptation (9 adapters) ===", flush=True)
    t_hf = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(snapshot_dir, dtype=torch.bfloat16, device_map="cuda:0")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    hf_load_s = round(time.perf_counter() - t_hf, 2)
    print(f"Loaded frozen HF Gemma 4 in {hf_load_s}s", flush=True)

    # Pure-PyTorch LoRA wrapper that exports exact PEFT safetensors!
    class FastLoRALinear(nn.Module):
        def __init__(self, base_linear: nn.Linear, rank: int = 16, alpha: int = 32):
            super().__init__()
            self.base = base_linear
            self.rank = rank
            self.alpha = alpha
            self.scaling = alpha / float(rank)
            in_f = base_linear.in_features
            out_f = base_linear.out_features
            dev = base_linear.weight.device
            self.lora_A = nn.Parameter(torch.empty((rank, in_f), device=dev, dtype=torch.bfloat16))
            self.lora_B = nn.Parameter(torch.zeros((out_f, rank), device=dev, dtype=torch.bfloat16))
            self.reset_lora()

        def reset_lora(self) -> None:
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
                self.lora_B.zero_()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B)
            return out + self.scaling * lora_out

    # Wrap layers 10..27: q/k/v(sliding)/o + mlp.gate/up/down
    target_layers = list(range(10, 28))
    global_layers = {5, 11, 17, 23, 29}
    lora_wrappers: dict[str, FastLoRALinear] = {}
    orig_refs: list[tuple[nn.Module, str, nn.Linear]] = []

    def _get_parent_and_attr(root_m: nn.Module, path: str) -> tuple[nn.Module, str]:
        parts = path.split(".")
        cur = root_m
        for p in parts[:-1]:
            cur = getattr(cur, p)
        return cur, parts[-1]

    for li in target_layers:
        sufs = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
        if li not in global_layers:
            sufs.append("self_attn.v_proj")
        for s in sufs:
            mpath = f"model.language_model.layers.{li}.{s}"
            parent, attr = _get_parent_and_attr(model, mpath)
            orig_lin = getattr(parent, attr)
            assert isinstance(orig_lin, nn.Linear), f"Not Linear: {mpath}"
            wrap = FastLoRALinear(orig_lin, rank=16, alpha=32)
            setattr(parent, attr, wrap)
            lora_wrappers[mpath] = wrap
            orig_refs.append((parent, attr, orig_lin))
    lora_params = [p for w in lora_wrappers.values() for p in (w.lora_A, w.lora_B)]
    print(f"Wrapped {len(lora_wrappers)} Linear modules ({sum(p.numel() for p in lora_params)/1e6:.1f}M LoRA params)", flush=True)

    def tokenize_chat_ids(messages: list[dict], add_gen: bool) -> list[int]:
        out = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_gen, enable_thinking=False)
        if hasattr(out, "input_ids"):
            ids = out["input_ids"]
            return list(ids[0]) if ids and isinstance(ids[0], list) else list(ids)
        return list(out)

    eos_id = tokenizer.eos_token_id
    turn_end_ids = tokenizer.encode("<turn|>\n", add_special_tokens=False)

    def build_sft_tensors(pairs: list[dict], max_len: int = 1280) -> list[tuple[torch.Tensor, torch.Tensor]]:
        tensors = []
        for ex in pairs:
            p_ids = tokenize_chat_ids([{"role": "user", "content": ex["prompt"]}], add_gen=True)
            r_ids = tokenizer.encode(ex["response"], add_special_tokens=False) + turn_end_ids
            ids = (p_ids + r_ids)[:max_len]
            if len(ids) <= len(p_ids) + 1:
                continue
            labels = [-100] * len(p_ids) + ids[len(p_ids) :]
            tensors.append((torch.tensor([ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long)))
        return tensors

    # Precompute frozen base log-probs at the last prompt token on A_fit (64 items) ONCE for fast KL anchor regularization!
    t_afit = time.perf_counter()
    afit_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for w in lora_wrappers.values():
            w.reset_lora()
        for it in a_fit:
            ids = tokenize_chat_ids([{"role": "user", "content": it["prompt"]}], add_gen=True)[:512]
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            logits = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
            base_lp = F.log_softmax(logits, dim=-1).cpu()
            afit_cache.append((inp.cpu(), base_lp))
    print(f"Precomputed frozen base logits on disjoint A_fit(64) in {time.perf_counter()-t_afit:.2f}s", flush=True)

    def export_current_lora(out_dir: Path) -> dict:
        out_dir.mkdir(parents=True, exist_ok=True)
        tensors = {}
        leaf_names = set()
        fro_sq = 0.0
        for mpath, w in lora_wrappers.items():
            a = w.lora_A.detach().to(torch.bfloat16).cpu().contiguous()
            b = w.lora_B.detach().to(torch.bfloat16).cpu().contiguous()
            pref = f"base_model.model.{mpath}"
            tensors[f"{pref}.lora_A.weight"] = a
            tensors[f"{pref}.lora_B.weight"] = b
            leaf_names.add(mpath.split(".")[-1])
            btb = b.float().T @ b.float()
            aat = a.float() @ a.float().T
            sf = float(torch.clamp((btb * aat).sum(), min=0.0).sqrt().item()) * w.scaling
            fro_sq += sf * sf
        cfg = {
            "peft_type": "LORA", "auto_mapping": None, "base_model_name_or_path": MODEL_ID,
            "bias": "none", "fan_in_fan_out": False, "inference_mode": True,
            "lora_alpha": 32, "lora_dropout": 0.0, "modules_to_save": None, "r": 16,
            "target_modules": sorted(leaf_names), "task_type": "CAUSAL_LM",
        }
        (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
        save_file(tensors, str(out_dir / "adapter_model.safetensors"))
        mb = round((out_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 2)
        return {"adapter_dir": str(out_dir), "adapter_mb": mb, "served_global_fro_norm": round(fro_sq ** 0.5, 3)}

    def train_micro_lora(
        *,
        adapter_id: str,
        task_key: str,
        method_name: str,
        pairs: list[dict],
        steps: int,
        batch_size: int = 4,
        lr: float = 3.0e-4,
        anchor_kl_weight: float = 0.0,
        seed: int = 42,
    ) -> dict:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        rng = random.Random(seed)
        for w in lora_wrappers.values():
            w.reset_lora()
        data = build_sft_tensors(pairs)
        assert len(data) >= 2, f"Not enough training data for {adapter_id}"

        opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
        losses, kl_losses = [], []

        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            ce_sum = 0.0
            for _ in range(batch_size):
                inp_cpu, lab_cpu = data[rng.randrange(len(data))]
                inp = inp_cpu.to("cuda:0")
                lab = lab_cpu.to("cuda:0")
                out = model(input_ids=inp, labels=lab, use_cache=False)
                (out.loss / batch_size).backward()
                ce_sum += float(out.loss.detach().item())
            losses.append(ce_sum / batch_size)

            kl_val = 0.0
            if anchor_kl_weight > 0.0:
                anc_batch = 2
                for _ in range(anc_batch):
                    a_inp_cpu, base_lp_cpu = afit_cache[rng.randrange(len(afit_cache))]
                    a_inp = a_inp_cpu.to("cuda:0")
                    base_lp = base_lp_cpu.to("cuda:0")
                    adap_logits = model(input_ids=a_inp, use_cache=False).logits[0, -1, :].float()
                    adap_lp = F.log_softmax(adap_logits, dim=-1)
                    # KL(p_base || p_adapted) = sum p_base * (log p_base - log p_adapted)
                    kl = F.kl_div(adap_lp, base_lp, log_target=True, reduction="sum")
                    ((anchor_kl_weight / anc_batch) * kl).backward()
                    kl_val += float(kl.detach().item())
                kl_losses.append(kl_val / anc_batch)

            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            sched.step()

        train_s = round(time.perf_counter() - t0, 2)
        exp = export_current_lora(adapter_root / adapter_id)
        entry = {
            "adapter_id": adapter_id, "task_key": task_key, "method_name": method_name,
            "n_train_examples": len(data), "steps": steps, "batch_size": batch_size,
            "lr": lr, "anchor_kl_weight": anchor_kl_weight,
            "train_s": train_s, "loss_start": round(losses[0], 4), "loss_end": round(losses[-1], 4),
            "mean_anchor_kl": round(sum(kl_losses) / len(kl_losses), 4) if kl_losses else 0.0,
            **exp,
        }
        print(
            f"  Trained {adapter_id}: {train_s}s ({len(data)} ex, {steps} steps), "
            f"loss {entry['loss_start']}->{entry['loss_end']}, anc_kl={entry['mean_anchor_kl']}, fro={entry['served_global_fro_norm']}",
            flush=True,
        )
        return entry

    compiled: list[dict] = []
    for tk, bundle in train_bundles.items():
        d1p = bundle["d1_pairs"]
        spp = bundle["selfplay_pairs"]
        compiled.append(train_micro_lora(
            adapter_id=f"{tk}__naive_sft_16", task_key=tk, method_name="naive_sft_16",
            pairs=d1p, steps=25, batch_size=4, lr=3.0e-4, anchor_kl_weight=0.0,
        ))
        compiled.append(train_micro_lora(
            adapter_id=f"{tk}__surgical_anchor_16", task_key=tk, method_name="surgical_anchor_16",
            pairs=d1p, steps=25, batch_size=4, lr=3.0e-4, anchor_kl_weight=0.5,
        ))
        if len(spp) >= 8:
            compiled.append(train_micro_lora(
                adapter_id=f"{tk}__surgical_selfplay_anchor", task_key=tk, method_name="surgical_selfplay_anchor",
                pairs=d1p + spp, steps=45, batch_size=4, lr=3.0e-4, anchor_kl_weight=0.5,
            ))

    # Unwrap and free HF VRAM cleanly
    for parent, attr, orig_lin in orig_refs:
        setattr(parent, attr, orig_lin)
    lora_wrappers.clear()
    orig_refs.clear()
    lora_params.clear()
    afit_cache.clear()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    vram_after_hf = round(torch.cuda.memory_allocated() / (1024**3), 2)
    print(f"Freed HF model cleanly (VRAM allocated: {vram_after_hf} GiB)", flush=True)

    # ------------------------------------------------------------------
    # PHASE 3: vLLM Boot #2 — Evaluate All 9 Adapters 0-Shot on V=100 + Disjoint A_eval=64
    # ------------------------------------------------------------------
    print(f"\n=== PHASE 3: vLLM Boot #2 (Evaluating {len(compiled)} Micro-LoRAs 0-Shot) ===", flush=True)
    proc2, log_f2, boot2_s = start_vllm("vllm_phase3.log")
    try:
        for entry in compiled:
            aid, tk, mname = entry["adapter_id"], entry["task_key"], entry["method_name"]
            t_l = time.perf_counter()
            st_l, body_l = _http_json("POST", "http://127.0.0.1:8000/v1/load_lora_adapter", {"lora_name": aid, "lora_path": entry["adapter_dir"]})
            load_ms = round((time.perf_counter() - t_l) * 1000.0, 1)
            if st_l != 200:
                results[tk][mname] = {"load_error": f"HTTP {st_l}: {body_l}"}
                continue
            try:
                r_v = eval_dataset(f"{aid}__V", tk, tasks[tk]["splits"]["V"], aid, lambda it: [{"role": "user", "content": it["prompt"]}], max_tokens=1024)
                r_ae = eval_dataset(f"{aid}__A_eval", "anchor", a_eval, aid, lambda it: [{"role": "user", "content": it["prompt"]}], is_anchor=True, max_tokens=512)
            finally:
                _http_json("POST", "http://127.0.0.1:8000/v1/unload_lora_adapter", {"lora_name": aid})

            ci_0 = paired_ci(results[tk]["base_0shot"]["ok_vector"], r_v["ok_vector"])
            ci_ae = paired_ci(aeval_base["ok_vector"], r_ae["ok_vector"])
            r_v["load_ms"] = load_ms
            r_v["train_meta"] = entry
            r_v["A_eval"] = {k: v for k, v in r_ae.items() if k != "ok_vector"}
            r_v["ci_vs_0shot"] = ci_0
            r_v["ci_A_eval_vs_base"] = ci_ae
            results[tk][mname] = r_v

            sub = ""
            if "seen_clause_acc" in r_v:
                sub = f" [seen={r_v['seen_clause_acc']*100:.0f}%, unseen={r_v['unseen_clause_acc']*100:.0f}%]"
            elif tk == "strict_negation_constraints":
                sub = f" [con={r_v['constraint_acc']*100:.0f}%, sem={r_v['semantic_acc']*100:.0f}%]"
            print(
                f"  [{aid}] acc={r_v['content_acc']:.3f} ({ci_0['delta_pp']:+.1f}pp {ci_0['ci95_pp']}){sub} | "
                f"A_eval={r_ae['content_acc']:.3f} ({ci_ae['delta_pp']:+.1f}pp) | train={entry['train_s']}s",
                flush=True,
            )
    finally:
        stop_vllm(proc2, log_f2)

    clean_results = {tk: {m: {k: v for k, v in r.items() if k != "ok_vector"} for m, r in mdict.items()} for tk, mdict in results.items()}
    report = {
        "model_id": MODEL_ID,
        "timing": {"total_wall_s": round(time.perf_counter() - t_global, 1), "vllm_boot1_s": boot1_s, "hf_load_s": hf_load_s, "vllm_boot2_s": boot2_s, "vram_after_hf_gib": vram_after_hf},
        "A_eval_base_0shot": {k: v for k, v in aeval_base.items() if k != "ok_vector"},
        "synth_summary": {tk: {k: v for k, v in b.items() if k not in ("d1_pairs", "selfplay_pairs")} | {"n_d1": len(b["d1_pairs"]), "n_selfplay": len(b["selfplay_pairs"])} for tk, b in train_bundles.items()},
        "tasks": clean_results,
    }
    (work_dir / "p0a4_report.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.local_entrypoint()
def main() -> None:
    report = run_p0a4_probe.remote()
    out_path = Path(__file__).resolve().parent / "p0a4_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== P0-A4 COMPLETE ({report['timing']['total_wall_s']}s) -> {out_path} ===")
    print(f"A_eval base (N=64): {report['A_eval_base_0shot']['content_acc']:.3f}")
    for tk, mdict in report["tasks"].items():
        b0 = mdict["base_0shot"]["content_acc"] * 100
        parts = []
        for m in ("naive_sft_16", "surgical_anchor_16", "surgical_selfplay_anchor"):
            if m in mdict and "content_acc" in mdict[m]:
                r = mdict[m]
                extra = f"(s={r['seen_clause_acc']*100:.0f}/u={r['unseen_clause_acc']*100:.0f})" if "seen_clause_acc" in r else ""
                parts.append(f"{m}={r['content_acc']*100:.1f}%{extra}[A={r['A_eval']['content_acc']*100:.1f}%,{r['train_meta']['train_s']}s]")
        print(f"  {tk:28s} | 0s={b0:5.1f}% | " + " | ".join(parts))
