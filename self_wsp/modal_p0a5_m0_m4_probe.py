"""P0-A5 Discriminating M0-M4 Probe on Modal (1x B200) — Codex 5th Review Contract.

Isolates EVERY confounding variable from P0-A4 on TWO distinct parameterized record-transform specs:
  - Instance P1 (spec_record_v1_dev): Helios v3.1 (fresh dev split, disjoint IDs from P0-A2/A4!)
  - Instance P2 (spec_record_v2_dev): Borealis v2.4 (brand-new schema, prefix format, lowercase handle,
    different arithmetic/caps/thresholds/precedences!)

Controlled Arms (changing ONE variable at a time, r=16, alpha=32, layers 10..27, 123 text Linear mods):
  - M0 : In-context baselines (base_0shot, base_full_P, base_full_P_plus_D1) on V=100
  - M1 : D1 only + A_fit KL, 45 steps (EQUALIZED to M2/M3 steps!)
  - M2 : D1 + 48 Fixed-Coverage schema-fuzzed practice items (pseudo-labeled by theta_0+P) + A_fit KL, 45 steps
  - M3 : D1 + 48 Gemma-synthesized self-play practice items from P (pseudo-labeled by theta_0+P) + A_fit KL, 45 steps
  - M3_D2 : Independent D2 replication of M3 on P1
  - M4 : Pre-declared higher budget (D1 + 96 Gemma self-play items, 90 steps, + A_fit KL) run ONLY on P1
         if M3 > M1 + 10 pp!

Mandatory Codex Hygiene & Audits:
  - Exact offline pseudo-label accuracy audit (logged post-hoc ONLY, NEVER exposed to training!)
  - Canonical input deduplication + zero overlap with V assertion
  - Coverage split on V: seen_in_D1 vs unseen_in_D1 AND covered_in_adapt vs truly_novel_combo
  - Exact supervised training tokens, truncation count, EOS verification, full wall-time breakdown
    (synth_s + train_s + export_s + load_ms), adapter_mb, served Frobenius norm
  - HF vs vLLM LoRA top-5 confident logprob equivalence check on 1 probe prompt
  - Disjoint A_eval (N=64) with paired bootstrap 95% CIs

Run from repo root:
    PYTHONPATH=. MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_p0a5_m0_m4_probe.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

from self_wsp.tasks.specs import SPEC_RECORD_TRANSFORM_FULL, SPEC_RECORD_V2_FULL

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


app = modal.App("self-wsp-p0a5-m0-m4-probe")

probe_image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' datasets",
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


@app.function(
    image=probe_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=45 * 60,
)
def run_p0a5_probe() -> dict:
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
    work_dir = Path("/mnt/halo/p0a5_probe")
    log_dir = work_dir / "logs"
    synth_dir = work_dir / "synth_audits"
    adapter_root = work_dir / "adapters"
    for d in (work_dir, log_dir, synth_dir, adapter_root):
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
    # 1. Disjoint Anchors: A_fit (64, KL ONLY) vs A_eval (64, eval ONLY)
    # ------------------------------------------------------------------
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_pool = []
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

    def build_anchors() -> tuple[list[dict], list[dict]]:
        a_fit: list[dict] = list(gsm_sh[:16])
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

        a_eval: list[dict] = list(gsm_sh[16:32])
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
            a_eval.append({"id": f"aeval_qa_{i:02d}", "category": "general_qa", "prompt": f"{q}\n\nPut the concise answer inside \\boxed{{...}}.", "answer": a})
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
            a_eval.append({"id": f"aeval_fmt_{i:02d}", "category": "strict_format", "prompt": q, "answer": json.dumps({"rule": rule, "param": param})})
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
            a_eval.append({"id": f"aeval_json_{i:02d}", "category": "json_tool", "prompt": f"Parse this invoice and compute total = quantity * unit_price: \"{sent}\"\nRespond with ONLY valid JSON with keys \"id\" (int), \"buyer\" (str), \"total\" (int), \"paid\" (bool).", "answer": json.dumps(obj)})
        return a_fit, a_eval

    # ------------------------------------------------------------------
    # 2. Two Parameterized Record-Transform Specs (P1 Helios v3.1 + P2 Borealis v2.4)
    # ------------------------------------------------------------------
    def eval_v1(dept: str, actor: str, dollars: int, tags: set[str]) -> dict:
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

    def parse_v1_prompt(prompt_txt: str) -> tuple[str, str, int, set[str]] | None:
        m = re.search(r"dept=([A-Z]+),\s*actor=([A-Za-z0-9_]+),\s*dollars=(\d+),\s*tags=\[([^\]]*)\]", prompt_txt)
        if not m:
            return None
        dept, actor, dollars_s, tags_s = m.group(1), m.group(2), m.group(3), m.group(4).strip()
        if dept not in {"ENG", "FIN", "OPS", "MED", "LEG"}:
            return None
        raw_tags = [t.strip().upper() for t in tags_s.split(",") if t.strip() and t.strip().upper() != "NONE"]
        valid = {"VIP", "REFUND", "RETRY", "HOLD", "AUDIT", "CANCEL"}
        if not all(t in valid for t in raw_tags):
            return None
        return dept, actor, int(dollars_s), set(raw_tags)

    def eval_v2(unit: str, handle: str, score: int, flags: set[str]) -> dict:
        pref = {"LAB": "L1", "HR": "H8", "SEC": "S3", "TAX": "T6", "NET": "N4"}[unit]
        user_tag = f"{pref}_{handle.lower()}"
        if "ESCALATE" in flags and score >= 75:
            user_tag += "_PRI"
        if "ARCHIVE" in flags:
            return {"user_tag": user_tag, "points": 0, "state": "CLOSED", "tier": "NONE"}
        points = score * 10
        if points > 2000 and "UNLIMITED" not in flags:
            points = 2000
        if "PENALTY" in flags:
            points = points // 2
        state = "PAUSED" if "PAUSE" in flags else "OPEN"
        tier = "SILVER"
        if "UNLIMITED" in flags:
            tier = "GOLD"
        if "REVIEW" in flags:
            tier = "AUDIT"
        if unit == "SEC" and score >= 60:
            tier = "AUDIT"
        return {"user_tag": user_tag, "points": int(points), "state": state, "tier": tier}

    def parse_v2_prompt(prompt_txt: str) -> tuple[str, str, int, set[str]] | None:
        m = re.search(r"unit=([A-Z]+),\s*handle=([A-Za-z0-9_]+),\s*score=(\d+),\s*flags=\[([^\]]*)\]", prompt_txt)
        if not m:
            return None
        unit, handle, score_s, flags_s = m.group(1), m.group(2), m.group(3), m.group(4).strip()
        if unit not in {"LAB", "HR", "SEC", "TAX", "NET"}:
            return None
        raw_flags = [t.strip().upper() for t in flags_s.split(",") if t.strip() and t.strip().upper() != "NONE"]
        valid = {"UNLIMITED", "PENALTY", "ESCALATE", "PAUSE", "REVIEW", "ARCHIVE"}
        if not all(t in valid for t in raw_flags):
            return None
        return unit, handle, int(score_s), set(raw_flags)

    def make_v1_splits() -> dict[str, list[dict]]:
        """Fresh P0-A5 dev split of Helios v3.1 (brand-new seeds & actor names disjoint from P0-A2/A4!)."""
        depts = ["ENG", "FIN", "OPS", "MED", "LEG"]
        actors_d1 = ["anya", "boris", "cleo", "dante", "erin", "felix", "gala", "hugo"]
        actors_d2 = ["iris", "joel", "kaia", "leon", "mona", "nico", "opal", "petr"]
        actors_v = ["quinn", "rhea", "sven", "tessa", "ulric", "vida", "wade", "xena", "yuri", "zara"]
        basic_tags = ["VIP", "REFUND", "RETRY", "HOLD"]

        def _gen(tag: str, n: int, actors: list[str], allow_unseen: bool) -> list[dict]:
            rng = random.Random(det_seed(f"p0a5_v1::{tag}"))
            items = []
            for i in range(n):
                force_unseen = allow_unseen and (i < n // 2)
                actor = actors[i % len(actors)]
                if force_unseen:
                    mode = i % 4
                    if mode == 0:
                        dept, dollars = rng.choice(depts), rng.choice([75, 100, 101, 410, 690])
                        fl = {"CANCEL", rng.choice(["REFUND", "VIP", "HOLD"])} | ({"RETRY"} if rng.random() < 0.5 else set())
                    elif mode == 1:
                        dept, dollars = rng.choice(depts), rng.choice([220, 480, 560, 790])
                        fl = {"AUDIT", "VIP"} | ({"HOLD"} if rng.random() < 0.4 else set())
                    elif mode == 2:
                        dept, dollars = "LEG", rng.choice([299, 300, 340, 580])
                        fl = {"VIP"} if (i % 2 == 0) else set(rng.sample(["REFUND", "HOLD"], k=1))
                    else:
                        dept, dollars = rng.choice(depts), rng.choice([100, 101, 500, 501])
                        fl = {"RETRY", rng.choice(["REFUND", "HOLD", "AUDIT"])}
                else:
                    dept, dollars = rng.choice(["ENG", "FIN", "OPS", "MED"]), rng.choice([35, 90, 155, 240, 430, 590, 720])
                    fl = set(rng.sample(basic_tags, k=rng.randint(0, 2)))
                gold = eval_v1(dept, actor, dollars, fl)
                t_str = ", ".join(sorted(fl)) if fl else "NONE"
                combo_key = f"{dept}|{'+'.join(sorted(fl)) if fl else 'NONE'}"
                canon_key = f"{dept}|{actor.lower()}|{dollars}|{'+'.join(sorted(fl))}"
                items.append({
                    "id": f"v1_{tag}_{i:04d}",
                    "prompt": f"Normalize this raw Helios v3.1 event into the exact canonical JSON object:\n  dept={dept}, actor={actor}, dollars={dollars}, tags=[{t_str}]\n\nOutput ONLY the valid JSON object with keys \"actor_code\", \"cents\", \"status\", \"route\".",
                    "answer": json.dumps(gold),
                    "meta": {"unseen_in_D1": bool(force_unseen), "combo_key": combo_key, "canon_key": canon_key},
                })
            return det_shuffle(items, f"order::p0a5_v1::{tag}")

        return {
            "D1": _gen("D1", 16, actors_d1, False),
            "D2": _gen("D2", 16, actors_d2, False),
            "V": _gen("V", 100, actors_v, True),
        }

    def make_v2_splits() -> dict[str, list[dict]]:
        """Brand-new Borealis v2.4 schema instance (completely distinct rules/names/arithmetic!)."""
        units = ["LAB", "HR", "SEC", "TAX", "NET"]
        handles_d1 = ["ALFA", "BRAM", "CORA", "DREW", "ESME", "FINN", "GWEN", "HANK"]
        handles_v = ["INEZ", "JADE", "KOBE", "LUNA", "MILO", "NOVA", "OTTO", "PIPA", "REMY", "SKYE"]
        basic_flags = ["UNLIMITED", "PENALTY", "ESCALATE", "PAUSE"]

        def _gen(tag: str, n: int, handles: list[str], allow_unseen: bool) -> list[dict]:
            rng = random.Random(det_seed(f"p0a5_v2::{tag}"))
            items = []
            for i in range(n):
                force_unseen = allow_unseen and (i < n // 2)
                handle = handles[i % len(handles)]
                if force_unseen:
                    mode = i % 4
                    if mode == 0:  # ARCHIVE master override
                        unit, score = rng.choice(units), rng.choice([45, 74, 75, 180, 260])
                        fl = {"ARCHIVE", rng.choice(["PENALTY", "UNLIMITED", "PAUSE"])} | ({"ESCALATE"} if rng.random() < 0.5 else set())
                    elif mode == 1:  # REVIEW + UNLIMITED precedence conflict
                        unit, score = rng.choice(units), rng.choice([90, 195, 220, 310])
                        fl = {"REVIEW", "UNLIMITED"} | ({"PAUSE"} if rng.random() < 0.4 else set())
                    elif mode == 2:  # SEC >= 60 mandatory audit + boundary 59/60
                        unit, score = "SEC", rng.choice([59, 60, 85, 240])
                        fl = {"UNLIMITED"} if (i % 2 == 0) else set(rng.sample(["PENALTY", "PAUSE"], k=1))
                    else:  # Strict boundaries: score 74/75 (ESCALATE) & 200/201 (cap 2000)
                        unit, score = rng.choice(units), rng.choice([74, 75, 200, 201])
                        fl = {"ESCALATE", rng.choice(["PENALTY", "PAUSE", "REVIEW"])}
                else:
                    unit, score = rng.choice(["LAB", "HR", "TAX", "NET"]), rng.choice([25, 55, 85, 145, 190, 235, 290])
                    fl = set(rng.sample(basic_flags, k=rng.randint(0, 2)))
                gold = eval_v2(unit, handle, score, fl)
                f_str = ", ".join(sorted(fl)) if fl else "NONE"
                combo_key = f"{unit}|{'+'.join(sorted(fl)) if fl else 'NONE'}"
                canon_key = f"{unit}|{handle.lower()}|{score}|{'+'.join(sorted(fl))}"
                items.append({
                    "id": f"v2_{tag}_{i:04d}",
                    "prompt": f"Normalize this raw Borealis v2.4 telemetry record into the exact canonical JSON object:\n  unit={unit}, handle={handle}, score={score}, flags=[{f_str}]\n\nOutput ONLY the valid JSON object with keys \"user_tag\", \"points\", \"state\", \"tier\".",
                    "answer": json.dumps(gold),
                    "meta": {"unseen_in_D1": bool(force_unseen), "combo_key": combo_key, "canon_key": canon_key},
                })
            return det_shuffle(items, f"order::p0a5_v2::{tag}")

        return {"D1": _gen("D1", 16, handles_d1, False), "V": _gen("V", 100, handles_v, True)}

    def make_m2_fixed_coverage_prompts(tk: str, n: int, seed_tag: str, v_canon_set: set[str]) -> list[str]:
        """M2 Fixed-Coverage generic schema-fuzzing generator (NEVER sees V or private evaluator!).
        Uniformly samples valid schema fields, boundary values, and 0..3 flag combinations."""
        rng = random.Random(det_seed(f"m2_fixed::{tk}::{seed_tag}"))
        prompts: list[str] = []
        seen_canon: set[str] = set()
        if tk == "spec_record_v1_dev":
            depts = ["ENG", "FIN", "OPS", "MED", "LEG"]
            tags_all = ["VIP", "REFUND", "RETRY", "HOLD", "AUDIT", "CANCEL"]
            actors = ["alex", "beth", "carl", "dina", "ezra", "faye", "greg", "hope", "ivan", "jill", "karl", "lily"]
            vals = [40, 99, 100, 101, 250, 299, 300, 499, 500, 501, 650, 820]
            while len(prompts) < n:
                dept = depts[len(prompts) % len(depts)]
                actor = rng.choice(actors)
                dollars = rng.choice(vals)
                fl = set(rng.sample(tags_all, k=rng.choice([0, 1, 2, 2, 3])))
                ck = f"{dept}|{actor.lower()}|{dollars}|{'+'.join(sorted(fl))}"
                if ck in seen_canon or ck in v_canon_set:
                    continue
                seen_canon.add(ck)
                t_str = ", ".join(sorted(fl)) if fl else "NONE"
                prompts.append(f"Normalize this raw Helios v3.1 event into the exact canonical JSON object:\n  dept={dept}, actor={actor}, dollars={dollars}, tags=[{t_str}]\n\nOutput ONLY the valid JSON object with keys \"actor_code\", \"cents\", \"status\", \"route\".")
        else:
            units = ["LAB", "HR", "SEC", "TAX", "NET"]
            flags_all = ["UNLIMITED", "PENALTY", "ESCALATE", "PAUSE", "REVIEW", "ARCHIVE"]
            handles = ["ARLO", "BREE", "COLE", "DANA", "ELIO", "FERN", "GRAY", "HALO", "ILIA", "JACE", "KENT", "LARK"]
            vals = [20, 59, 60, 74, 75, 110, 199, 200, 201, 260, 320]
            while len(prompts) < n:
                unit = units[len(prompts) % len(units)]
                handle = rng.choice(handles)
                score = rng.choice(vals)
                fl = set(rng.sample(flags_all, k=rng.choice([0, 1, 2, 2, 3])))
                ck = f"{unit}|{handle.lower()}|{score}|{'+'.join(sorted(fl))}"
                if ck in seen_canon or ck in v_canon_set:
                    continue
                seen_canon.add(ck)
                f_str = ", ".join(sorted(fl)) if fl else "NONE"
                prompts.append(f"Normalize this raw Borealis v2.4 telemetry record into the exact canonical JSON object:\n  unit={unit}, handle={handle}, score={score}, flags=[{f_str}]\n\nOutput ONLY the valid JSON object with keys \"user_tag\", \"points\", \"state\", \"tier\".")
        return prompts

    a_fit, a_eval = build_anchors()
    specs_cfg = {
        "spec_record_v1_dev": {
            "spec": SPEC_RECORD_TRANSFORM_FULL,
            "splits": make_v1_splits(),
            "req_keys": {"actor_code", "cents", "status", "route"},
            "int_key": "cents",
            "parse_fn": parse_v1_prompt,
            "eval_fn": eval_v1,
        },
        "spec_record_v2_dev": {
            "spec": SPEC_RECORD_V2_FULL,
            "splits": make_v2_splits(),
            "req_keys": {"user_tag", "points", "state", "tier"},
            "int_key": "points",
            "parse_fn": parse_v2_prompt,
            "eval_fn": eval_v2,
        },
    }

    # ------------------------------------------------------------------
    # 3. Graders + Offline Pseudo-Label Auditor (NEVER exposed to training!)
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

    def _norm_fact(s: str) -> str:
        s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s.lower().strip())
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s)).strip()

    def grade_spec_json(tk: str, gold_obj: dict, pred_raw: str) -> tuple[bool, bool, str]:
        req = specs_cfg[tk]["req_keys"]
        ikey = specs_cfg[tk]["int_key"]
        m = re.search(r"\{[^{}]*\}", pred_raw, flags=re.DOTALL)
        if not m:
            return False, False, ""
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            return False, False, "invalid_json"
        fmt_ok = isinstance(parsed, dict) and set(parsed.keys()) == req
        if not fmt_ok:
            return False, False, json.dumps(parsed)[:90]
        ok = True
        for k, v in gold_obj.items():
            if k == ikey:
                if not (isinstance(parsed.get(k), int) and not isinstance(parsed.get(k), bool) and parsed.get(k) == v):
                    ok = False
            else:
                if str(parsed.get(k, "")).strip() != str(v):
                    ok = False
        return fmt_ok, ok, json.dumps(parsed)[:90]

    def audit_practice_pairs_offline(tk: str, pairs: list[dict], v_canon_set: set[str], save_name: str) -> dict:
        """Post-hoc audit of pseudo-labeled practice pairs (NEVER used to filter training!)."""
        parse_fn = specs_cfg[tk]["parse_fn"]
        eval_fn = specs_cfg[tk]["eval_fn"]
        n_parseable, n_exact_correct, n_v_overlap = 0, 0, 0
        combos_covered: set[str] = set()
        audit_rows = []
        for ex in pairs:
            parsed_in = parse_fn(ex["prompt"])
            if parsed_in is None:
                audit_rows.append({"prompt": ex["prompt"], "response": ex["response"], "parseable_input": False, "pseudo_label_correct": None})
                continue
            n_parseable += 1
            f1, f2, f3, f4 = parsed_in
            ck = f"{f1}|{f2.lower()}|{f3}|{'+'.join(sorted(f4))}"
            combo = f"{f1}|{'+'.join(sorted(f4)) if f4 else 'NONE'}"
            combos_covered.add(combo)
            if ck in v_canon_set:
                n_v_overlap += 1
            true_gold = eval_fn(f1, f2, f3, f4)
            _, ok, _ = grade_spec_json(tk, true_gold, ex["response"])
            if ok:
                n_exact_correct += 1
            audit_rows.append({"prompt": ex["prompt"], "response": ex["response"], "parseable_input": True, "combo_key": combo, "pseudo_label_correct": bool(ok), "true_gold": true_gold})
        (synth_dir / f"{save_name}.jsonl").write_text("\n".join(json.dumps(r) for r in audit_rows) + "\n")
        return {
            "n_pairs": len(pairs),
            "n_parseable_inputs": n_parseable,
            "n_pseudo_labels_exact_correct": n_exact_correct,
            "pseudo_label_accuracy": round(n_exact_correct / max(n_parseable, 1), 4),
            "n_unique_combos_covered": len(combos_covered),
            "n_overlap_with_V": n_v_overlap,
            "combos_covered_set": sorted(combos_covered),
            "audit_file": str(synth_dir / f"{save_name}.jsonl"),
        }

    def grade_anchor(item: dict, pred_raw: str) -> tuple[bool, bool, str]:
        cat, text = item["category"], pred_raw.strip()
        if cat == "clean_math":
            boxed = extract_last_boxed(text)
            cand = _parse_num(boxed if boxed is not None else text) or ""
            try:
                ok = abs(float(cand) - float(item["answer"])) <= 1e-4
            except Exception:
                ok = cand == item["answer"]
            return boxed is not None, ok, cand
        if cat == "general_qa":
            boxed = extract_last_boxed(text)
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
            else:
                m = re.search(r"\[.*\]", text, flags=re.DOTALL)
                try:
                    arr = json.loads(m.group(0)) if m else None
                    ok = isinstance(arr, list) and len(arr) == int(param) and all(isinstance(x, str) and len(x.split()) == 1 and x.isupper() for x in arr)
                except Exception:
                    ok = False
            return ok, ok, rule
        if cat == "json_tool":
            gold_obj = json.loads(item["answer"])
            m = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not m:
                return False, False, ""
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                return False, False, ""
            fmt_ok = isinstance(parsed, dict) and set(parsed.keys()) >= set(gold_obj.keys())
            ok = fmt_ok and all(str(parsed.get(k, "")).lower() == str(v).lower() if isinstance(v, str) else parsed.get(k) == v for k, v in gold_obj.items())
            return fmt_ok, ok, "json"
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

    def chat_one(model_name: str, messages: list[dict], max_tokens: int = 512, temperature: float = 0.0, seed: int | None = None) -> dict:
        payload: dict = {"model": model_name, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "chat_template_kwargs": {"enable_thinking": False}}
        if seed is not None:
            payload["seed"] = seed
        st, body = _http_json("POST", "http://127.0.0.1:8000/v1/chat/completions", payload, timeout=180.0)
        if st != 200 or not isinstance(body, dict) or "choices" not in body:
            return {"text": "", "finish_reason": "error", "prompt_tokens": 0, "completion_tokens": 0, "error": f"HTTP {st}"}
        ch = body["choices"][0]
        u = body.get("usage", {})
        return {"text": ch["message"].get("content") or "", "finish_reason": ch.get("finish_reason", "unknown"), "prompt_tokens": int(u.get("prompt_tokens", 0)), "completion_tokens": int(u.get("completion_tokens", 0)), "error": None}

    def eval_dataset(run_tag: str, tk: str, items: list[dict], model_name: str, msgs_fn, is_anchor: bool = False, covered_combos: set[str] | None = None) -> dict:
        t0 = time.perf_counter()

        def _w(it: dict) -> dict:
            res = chat_one(model_name, msgs_fn(it), max_tokens=512, temperature=0.0)
            if res["error"] is not None:
                f_ok, c_ok, parsed = False, False, ""
            else:
                if is_anchor:
                    f_ok, c_ok, parsed = grade_anchor(it, res["text"])
                else:
                    f_ok, c_ok, parsed = grade_spec_json(tk, json.loads(it["answer"]), res["text"])
            return {"id": it["id"], "category": it.get("category"), "meta": it.get("meta"), "gold": it["answer"], "pred_parsed": parsed, "pred_raw": res["text"], "format_ok": bool(f_ok), "content_ok": bool(c_ok), "finish_reason": res["finish_reason"], "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"], "error": res["error"]}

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
            "format_acc": round(sum(1 for r in rows if r["format_ok"]) / n, 4),
            "content_acc": round(sum(1 for r in rows if r["content_ok"]) / n, 4),
            "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / n, 1),
            "mean_completion_tokens": round(sum(r["completion_tokens"] for r in rows) / n, 1),
            "wall_s": wall_s, "log_file": str(lp),
            "ok_vector": [1 if r["content_ok"] else 0 for r in rows],
        }
        if is_anchor:
            out["by_category"] = {cat: round(sum(1 for r in rows if r["category"] == cat and r["content_ok"]) / max(sum(1 for r in rows if r["category"] == cat), 1), 4) for cat in ("clean_math", "general_qa", "strict_format", "json_tool")}
        else:
            un_d1 = [r for r in rows if r["meta"].get("unseen_in_D1")]
            sn_d1 = [r for r in rows if not r["meta"].get("unseen_in_D1")]
            if un_d1 and sn_d1:
                out["seen_in_D1_acc"] = round(sum(1 for r in sn_d1 if r["content_ok"]) / len(sn_d1), 4)
                out["unseen_in_D1_acc"] = round(sum(1 for r in un_d1 if r["content_ok"]) / len(un_d1), 4)
            if covered_combos is not None:
                cov = [r for r in rows if r["meta"].get("combo_key") in covered_combos]
                nov = [r for r in rows if r["meta"].get("combo_key") not in covered_combos]
                out["n_covered_in_adapt"] = len(cov)
                out["n_truly_novel_combo"] = len(nov)
                out["covered_in_adapt_acc"] = round(sum(1 for r in cov if r["content_ok"]) / max(len(cov), 1), 4) if cov else None
                out["truly_novel_combo_acc"] = round(sum(1 for r in nov if r["content_ok"]) / max(len(nov), 1), 4) if nov else None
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
    # PHASE 1: vLLM Boot #1 — M0 Baselines + M2 Fixed-Coverage & M3/M4 Self-Play Synthesis
    # ------------------------------------------------------------------
    print("\n=== PHASE 1: vLLM Boot #1 (M0 Baselines + M2/M3/M4 Practice Synthesis) ===", flush=True)
    proc1, log_f1, boot1_s = start_vllm("vllm_phase1.log")
    results: dict[str, dict] = {tk: {} for tk in specs_cfg}
    bundles: dict[str, dict] = {}
    audits: dict[str, dict] = {}

    try:
        aeval_base = eval_dataset("aeval__base_0shot", "anchor", a_eval, "gemma4-base", lambda it: [{"role": "user", "content": it["prompt"]}], is_anchor=True)
        print(f"[A_eval base_0shot] acc={aeval_base['content_acc']:.3f} {aeval_base['by_category']}", flush=True)

        def _pseudo_label_prompts(spec_txt: str, prompts: list[str]) -> tuple[list[dict], int, float]:
            t0 = time.perf_counter()
            def _s(p: str) -> tuple[str, dict]:
                return p, chat_one("gemma4-base", [{"role": "system", "content": spec_txt}, {"role": "user", "content": p}], max_tokens=256, temperature=0.0)
            with ThreadPoolExecutor(max_workers=24) as pool:
                solved = list(pool.map(_s, prompts))
            pairs = []
            dtoks = 0
            for p, res in solved:
                dtoks += res["completion_tokens"]
                if res["error"] is None and res["text"].strip() and res["finish_reason"] != "length":
                    pairs.append({"prompt": p, "response": res["text"].strip()})
            return pairs, dtoks, round(time.perf_counter() - t0, 2)

        def _gemma_synth_prompts(tk: str, spec_txt: str, fmt_ex: str, n_target: int, seed_base: int, v_canon_set: set[str]) -> tuple[list[str], int, float]:
            t0 = time.perf_counter()
            parse_fn = specs_cfg[tk]["parse_fn"]
            gen_p = (
                f"Read the specification below carefully.\n\n{spec_txt}\n\n"
                f"Generate 16 diverse, challenging practice inputs formatted EXACTLY like this example:\n"
                f"---\n{fmt_ex}\n---\n"
                f"Exercise ALL rules, prefix mappings, exact threshold boundaries, and multi-flag override "
                f"precedences documented in the specification. Use varied fresh names.\n"
                f"Output ONLY a valid JSON array of 16 prompt strings (no answers, no markdown)."
            )
            uniq_prompts: list[str] = []
            seen_canon: set[str] = set()
            dtoks = 0
            n_batches = (n_target // 12) + 2
            for b in range(n_batches):
                if len(uniq_prompts) >= n_target:
                    break
                gres = chat_one("gemma4-base", [{"role": "user", "content": gen_p + f"\n(Batch #{b+1}: fresh names and rule combinations)"}], max_tokens=2048, temperature=0.7, seed=seed_base + b)
                dtoks += gres["completion_tokens"]
                m = re.search(r"\[.*\]", gres["text"], flags=re.DOTALL)
                if not m:
                    continue
                try:
                    arr = json.loads(m.group(0))
                except Exception:
                    continue
                if not isinstance(arr, list):
                    continue
                for item in arr:
                    if not isinstance(item, str):
                        continue
                    s = item.strip()
                    p_in = parse_fn(s)
                    if p_in is None:
                        continue
                    ck = f"{p_in[0]}|{p_in[1].lower()}|{p_in[2]}|{'+'.join(sorted(p_in[3]))}"
                    if ck in seen_canon or ck in v_canon_set:
                        continue
                    seen_canon.add(ck)
                    uniq_prompts.append(s)
                    if len(uniq_prompts) >= n_target:
                        break
            return uniq_prompts[:n_target], dtoks, round(time.perf_counter() - t0, 2)

        for tk, cfg in specs_cfg.items():
            spec = cfg["spec"]
            splits = cfg["splits"]
            v_items = splits["V"]
            v_canon_set = {x["meta"]["canon_key"] for x in v_items}

            # M0 baselines
            r0 = eval_dataset(f"{tk}__M0_base_0shot", tk, v_items, "gemma4-base", lambda it: [{"role": "user", "content": it["prompt"]}])
            rp = eval_dataset(f"{tk}__M0_full_P", tk, v_items, "gemma4-base", lambda it, s=spec: [{"role": "system", "content": s}, {"role": "user", "content": it["prompt"]}])
            icl_pref = [{"role": "system", "content": spec}]
            for ex in splits["D1"]:
                icl_pref.extend([{"role": "user", "content": ex["prompt"]}, {"role": "assistant", "content": ex["answer"]}])
            rpd = eval_dataset(f"{tk}__M0_full_P_plus_D1", tk, v_items, "gemma4-base", lambda it, p=icl_pref: p + [{"role": "user", "content": it["prompt"]}])
            results[tk]["M0_base_0shot"] = r0
            results[tk]["M0_full_P"] = rp
            results[tk]["M0_full_P_plus_D1"] = rpd
            print(f"[{tk} M0] 0s={r0['content_acc']:.3f} | full_P={rp['content_acc']:.3f} | full_P+D1={rpd['content_acc']:.3f}", flush=True)

            # D1 gold-verified pairs (ground-truth labeled D1 — exact same 16 examples available to all arms!)
            d1_pairs = [{"prompt": ex["prompt"], "response": ex["answer"]} for ex in splits["D1"]]
            d1_combos = {ex["meta"]["combo_key"] for ex in splits["D1"]}

            # M2 Fixed-Coverage 48 practice items (pseudo-labeled by theta_0 + P, NO ground-truth filtering!)
            m2_prompts = make_m2_fixed_coverage_prompts(tk, 48, "D1", v_canon_set)
            m2_pairs, m2_dtok, m2_s = _pseudo_label_prompts(spec, m2_prompts)
            m2_audit = audit_practice_pairs_offline(tk, m2_pairs, v_canon_set, f"{tk}__M2_fixed48")

            # M3 Gemma-synthesized 48 practice items (pseudo-labeled by theta_0 + P, NO ground-truth filtering!)
            m3_prompts, m3_g_dtok, m3_g_s = _gemma_synth_prompts(tk, spec, splits["D1"][0]["prompt"], 48, 1001, v_canon_set)
            m3_pairs, m3_l_dtok, m3_l_s = _pseudo_label_prompts(spec, m3_prompts)
            m3_audit = audit_practice_pairs_offline(tk, m3_pairs, v_canon_set, f"{tk}__M3_gemma48_D1")

            bundles[tk] = {
                "D1": {"pairs": d1_pairs, "combos": d1_combos},
                "M2": {"pairs": d1_pairs + m2_pairs, "synth_s": m2_s, "synth_dtok": m2_dtok, "combos": d1_combos | set(m2_audit["combos_covered_set"])},
                "M3": {"pairs": d1_pairs + m3_pairs, "synth_s": round(m3_g_s + m3_l_s, 2), "synth_dtok": m3_g_dtok + m3_l_dtok, "combos": d1_combos | set(m3_audit["combos_covered_set"])},
            }
            audits[tk] = {"M2_fixed48": m2_audit, "M3_gemma48_D1": m3_audit}
            print(
                f"  [{tk} AUDIT] M2_fixed: n={m2_audit['n_pairs']}, pseudo_acc={m2_audit['pseudo_label_accuracy']:.3f}, combos={m2_audit['n_unique_combos_covered']}, V_ov={m2_audit['n_overlap_with_V']} | "
                f"M3_gemma: n={m3_audit['n_pairs']}, pseudo_acc={m3_audit['pseudo_label_accuracy']:.3f}, combos={m3_audit['n_unique_combos_covered']}, V_ov={m3_audit['n_overlap_with_V']}",
                flush=True,
            )

            # For P1 ONLY: also collect independent M3_D2 (48) + M4 (96 Gemma self-play)
            if tk == "spec_record_v1_dev":
                d2_pairs = [{"prompt": ex["prompt"], "response": ex["answer"]} for ex in splits["D2"]]
                d2_combos = {ex["meta"]["combo_key"] for ex in splits["D2"]}
                m3d2_p, m3d2_gd, m3d2_gs = _gemma_synth_prompts(tk, spec, splits["D2"][0]["prompt"], 48, 2001, v_canon_set)
                m3d2_pairs, m3d2_ld, m3d2_ls = _pseudo_label_prompts(spec, m3d2_p)
                m3d2_audit = audit_practice_pairs_offline(tk, m3d2_pairs, v_canon_set, f"{tk}__M3_gemma48_D2")
                bundles[tk]["M3_D2"] = {"pairs": d2_pairs + m3d2_pairs, "synth_s": round(m3d2_gs + m3d2_ls, 2), "synth_dtok": m3d2_gd + m3d2_ld, "combos": d2_combos | set(m3d2_audit["combos_covered_set"])}
                audits[tk]["M3_gemma48_D2"] = m3d2_audit

                m4_p, m4_gd, m4_gs = _gemma_synth_prompts(tk, spec, splits["D1"][0]["prompt"], 96, 3001, v_canon_set)
                m4_pairs, m4_ld, m4_ls = _pseudo_label_prompts(spec, m4_p)
                m4_audit = audit_practice_pairs_offline(tk, m4_pairs, v_canon_set, f"{tk}__M4_gemma96_D1")
                bundles[tk]["M4"] = {"pairs": d1_pairs + m4_pairs, "synth_s": round(m4_gs + m4_ls, 2), "synth_dtok": m4_gd + m4_ld, "combos": d1_combos | set(m4_audit["combos_covered_set"])}
                audits[tk]["M4_gemma96_D1"] = m4_audit
                print(f"  [{tk} AUDIT] M3_D2 pseudo_acc={m3d2_audit['pseudo_label_accuracy']:.3f} (n={m3d2_audit['n_pairs']}) | M4_96 pseudo_acc={m4_audit['pseudo_label_accuracy']:.3f} (n={m4_audit['n_pairs']})", flush=True)
    finally:
        stop_vllm(proc1, log_f1)

    # ------------------------------------------------------------------
    # PHASE 2: Pure-PyTorch Micro-LoRA Training (M1, M2, M3, M3_D2, M4) + HF Parity Probe
    # ------------------------------------------------------------------
    print("\n=== PHASE 2: Pure-PyTorch Micro-LoRA Training (Equalized M1/M2/M3=45 steps, M4=90 steps) ===", flush=True)
    t_hf = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(snapshot_dir, dtype=torch.bfloat16, device_map="cuda:0")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    hf_load_s = round(time.perf_counter() - t_hf, 2)

    class FastLoRALinear(nn.Module):
        def __init__(self, base_linear: nn.Linear, rank: int = 16, alpha: int = 32):
            super().__init__()
            self.base = base_linear
            self.rank = rank
            self.alpha = alpha
            self.scaling = alpha / float(rank)
            self.lora_A = nn.Parameter(torch.empty((rank, base_linear.in_features), device=base_linear.weight.device, dtype=torch.bfloat16))
            self.lora_B = nn.Parameter(torch.zeros((base_linear.out_features, rank), device=base_linear.weight.device, dtype=torch.bfloat16))
            self.reset_lora()

        def reset_lora(self) -> None:
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
                self.lora_B.zero_()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base(x) + self.scaling * F.linear(F.linear(x, self.lora_A), self.lora_B)

    target_layers = list(range(10, 28))
    global_layers = {5, 11, 17, 23, 29}
    lora_wrappers: dict[str, FastLoRALinear] = {}
    orig_refs: list[tuple[nn.Module, str, nn.Linear]] = []

    def _get_parent_attr(root_m: nn.Module, path: str) -> tuple[nn.Module, str]:
        cur = root_m
        parts = path.split(".")
        for p in parts[:-1]:
            cur = getattr(cur, p)
        return cur, parts[-1]

    for li in target_layers:
        sufs = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
        if li not in global_layers:
            sufs.append("self_attn.v_proj")
        for s in sufs:
            mp = f"model.language_model.layers.{li}.{s}"
            parent, attr = _get_parent_attr(model, mp)
            orig = getattr(parent, attr)
            assert isinstance(orig, nn.Linear)
            w = FastLoRALinear(orig, rank=16, alpha=32)
            setattr(parent, attr, w)
            lora_wrappers[mp] = w
            orig_refs.append((parent, attr, orig))
    lora_params = [p for w in lora_wrappers.values() for p in (w.lora_A, w.lora_B)]

    def tokenize_chat_ids(messages: list[dict], add_gen: bool) -> list[int]:
        out = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_gen, enable_thinking=False)
        if hasattr(out, "input_ids"):
            ids = out["input_ids"]
            return list(ids[0]) if ids and isinstance(ids[0], list) else list(ids)
        return list(out)

    turn_end_ids = tokenizer.encode("<turn|>\n", add_special_tokens=False)

    def build_sft_tensors(pairs: list[dict], max_len: int = 1280) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], dict]:
        tensors, n_trunc, sup_toks_total = [], 0, 0
        for ex in pairs:
            p_ids = tokenize_chat_ids([{"role": "user", "content": ex["prompt"]}], add_gen=True)
            r_ids = tokenizer.encode(ex["response"], add_special_tokens=False) + turn_end_ids
            raw_len = len(p_ids) + len(r_ids)
            if raw_len > max_len:
                n_trunc += 1
            ids = (p_ids + r_ids)[:max_len]
            if len(ids) <= len(p_ids) + 1:
                continue
            labels = [-100] * len(p_ids) + ids[len(p_ids) :]
            sup_toks_total += len(ids) - len(p_ids)
            tensors.append((torch.tensor([ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long)))
        return tensors, {"n_rows": len(tensors), "n_truncated_rows": n_trunc, "mean_supervised_tokens": round(sup_toks_total / max(len(tensors), 1), 1)}

    # Precompute frozen base log-probs on disjoint A_fit(64) ONCE
    t_afit = time.perf_counter()
    afit_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for w in lora_wrappers.values():
            w.reset_lora()
        for it in a_fit:
            ids = tokenize_chat_ids([{"role": "user", "content": it["prompt"]}], add_gen=True)[:512]
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            base_lp = F.log_softmax(model(input_ids=inp, use_cache=False).logits[0, -1, :].float(), dim=-1).cpu()
            afit_cache.append((inp.cpu(), base_lp))
    afit_prep_s = round(time.perf_counter() - t_afit, 2)

    PARITY_PROMPT = specs_cfg["spec_record_v1_dev"]["splits"]["V"][0]["prompt"]
    parity_ids = torch.tensor([tokenize_chat_ids([{"role": "user", "content": PARITY_PROMPT}], add_gen=True)], dtype=torch.long, device="cuda:0")
    hf_parity_top5: dict[str, dict] = {}

    def export_lora(out_dir: Path) -> tuple[dict, float]:
        t_exp = time.perf_counter()
        out_dir.mkdir(parents=True, exist_ok=True)
        tensors, leaf_names, fro_sq = {}, set(), 0.0
        for mp, w in lora_wrappers.items():
            a = w.lora_A.detach().to(torch.bfloat16).cpu().contiguous()
            b = w.lora_B.detach().to(torch.bfloat16).cpu().contiguous()
            tensors[f"base_model.model.{mp}.lora_A.weight"] = a
            tensors[f"base_model.model.{mp}.lora_B.weight"] = b
            leaf_names.add(mp.split(".")[-1])
            sf = float(torch.clamp(((b.float().T @ b.float()) * (a.float() @ a.float().T)).sum(), min=0.0).sqrt().item()) * w.scaling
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
        return {"adapter_dir": str(out_dir), "adapter_mb": mb, "served_global_fro_norm": round(fro_sq ** 0.5, 3)}, round(time.perf_counter() - t_exp, 2)

    def train_arm(*, adapter_id: str, tk: str, mname: str, pairs: list[dict], steps: int, synth_s: float, synth_dtok: int, covered_combos: set[str], seed: int = 42) -> dict:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        rng = random.Random(seed)
        for w in lora_wrappers.values():
            w.reset_lora()
        data, data_stats = build_sft_tensors(pairs)
        opt = torch.optim.AdamW(lora_params, lr=3.0e-4, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3.0e-5)

        # Epoch-shuffled cyclic sampler so every example gets uniform coverage (no replacement bias!)
        idx_pool: list[int] = []
        sup_tokens_trained = 0
        losses, kls = [], []
        for _step in range(steps):
            opt.zero_grad(set_to_none=True)
            ce_sum = 0.0
            for _ in range(4):
                if not idx_pool:
                    idx_pool = list(range(len(data)))
                    rng.shuffle(idx_pool)
                inp_c, lab_c = data[idx_pool.pop()]
                sup_tokens_trained += int((lab_c != -100).sum().item())
                out = model(input_ids=inp_c.to("cuda:0"), labels=lab_c.to("cuda:0"), use_cache=False)
                (out.loss / 4.0).backward()
                ce_sum += float(out.loss.detach().item())
            losses.append(ce_sum / 4.0)
            kl_sum = 0.0
            for _ in range(2):
                a_inp_c, blp_c = afit_cache[rng.randrange(len(afit_cache))]
                alp = F.log_softmax(model(input_ids=a_inp_c.to("cuda:0"), use_cache=False).logits[0, -1, :].float(), dim=-1)
                kl = F.kl_div(alp, blp_c.to("cuda:0"), log_target=True, reduction="sum")
                ((0.5 / 2.0) * kl).backward()
                kl_sum += float(kl.detach().item())
            kls.append(kl_sum / 2.0)
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            sched.step()

        train_s = round(time.perf_counter() - t0, 2)
        exp, export_s = export_lora(adapter_root / adapter_id)
        # Capture HF top-5 logprobs on parity probe for M3 of P1
        if adapter_id == "spec_record_v1_dev__M3_gemma48_45st":
            with torch.no_grad():
                lp = F.log_softmax(model(input_ids=parity_ids, use_cache=False).logits[0, -1, :].float(), dim=-1)
                top5 = torch.topk(lp, 5)
                hf_parity_top5[adapter_id] = {tokenizer.decode([int(i)]): round(float(v), 4) for i, v in zip(top5.indices.tolist(), top5.values.tolist())}

        entry = {
            "adapter_id": adapter_id, "task_key": tk, "method_name": mname,
            "steps": steps, "data_stats": data_stats, "supervised_tokens_trained": sup_tokens_trained,
            "synth_s": synth_s, "synth_decode_tokens": synth_dtok, "train_s": train_s, "export_s": export_s,
            "total_adapt_s_excl_afit_prep": round(synth_s + train_s + export_s, 2),
            "loss_start": round(losses[0], 4), "loss_end": round(losses[-1], 4),
            "mean_anchor_kl": round(sum(kls) / len(kls), 4),
            "covered_combos": covered_combos,
            **exp,
        }
        print(
            f"  Trained {adapter_id}: synth={synth_s}s + train={train_s}s + exp={export_s}s = {entry['total_adapt_s_excl_afit_prep']}s | "
            f"sup_toks={sup_tokens_trained} | loss {entry['loss_start']}->{entry['loss_end']} | fro={entry['served_global_fro_norm']}",
            flush=True,
        )
        return entry

    compiled: list[dict] = []
    for tk in ("spec_record_v1_dev", "spec_record_v2_dev"):
        b = bundles[tk]
        compiled.append(train_arm(adapter_id=f"{tk}__M1_D1_45st", tk=tk, mname="M1_D1_45st", pairs=b["D1"]["pairs"], steps=45, synth_s=0.0, synth_dtok=0, covered_combos=b["D1"]["combos"]))
        compiled.append(train_arm(adapter_id=f"{tk}__M2_fixed48_45st", tk=tk, mname="M2_fixed48_45st", pairs=b["M2"]["pairs"], steps=45, synth_s=b["M2"]["synth_s"], synth_dtok=b["M2"]["synth_dtok"], covered_combos=b["M2"]["combos"]))
        compiled.append(train_arm(adapter_id=f"{tk}__M3_gemma48_45st", tk=tk, mname="M3_gemma48_45st", pairs=b["M3"]["pairs"], steps=45, synth_s=b["M3"]["synth_s"], synth_dtok=b["M3"]["synth_dtok"], covered_combos=b["M3"]["combos"]))
        if tk == "spec_record_v1_dev":
            compiled.append(train_arm(adapter_id=f"{tk}__M3_gemma48_D2_45st", tk=tk, mname="M3_gemma48_D2_45st", pairs=b["M3_D2"]["pairs"], steps=45, synth_s=b["M3_D2"]["synth_s"], synth_dtok=b["M3_D2"]["synth_dtok"], covered_combos=b["M3_D2"]["combos"], seed=43))
            compiled.append(train_arm(adapter_id=f"{tk}__M4_gemma96_90st", tk=tk, mname="M4_gemma96_90st", pairs=b["M4"]["pairs"], steps=90, synth_s=b["M4"]["synth_s"], synth_dtok=b["M4"]["synth_dtok"], covered_combos=b["M4"]["combos"]))

    # Unwrap and free HF VRAM cleanly
    for parent, attr, orig in orig_refs:
        setattr(parent, attr, orig)
    lora_wrappers.clear(); orig_refs.clear(); lora_params.clear(); afit_cache.clear()
    del model
    gc.collect(); torch.cuda.empty_cache()
    vram_after_hf = round(torch.cuda.memory_allocated() / (1024**3), 2)
    print(f"Freed HF model cleanly (VRAM allocated: {vram_after_hf} GiB)", flush=True)

    # ------------------------------------------------------------------
    # PHASE 3: vLLM Boot #2 — Evaluate All Arms (with gated M4!) + HF/vLLM Parity Check
    # ------------------------------------------------------------------
    print(f"\n=== PHASE 3: vLLM Boot #2 (Evaluating {len(compiled)} Arms on V=100 + A_eval=64) ===", flush=True)
    proc2, log_f2, boot2_s = start_vllm("vllm_phase3.log")
    parity_report: dict = {}
    try:
        for entry in compiled:
            aid, tk, mname = entry["adapter_id"], entry["task_key"], entry["method_name"]
            # Gated M4 rule (Codex Section 3): evaluate M4 ONLY if M3 > M1 + 10 pp on P1!
            if mname == "M4_gemma96_90st":
                m1_acc = results[tk].get("M1_D1_45st", {}).get("content_acc", -1.0)
                m3_acc = results[tk].get("M3_gemma48_45st", {}).get("content_acc", -1.0)
                if m3_acc < m1_acc + 0.10:
                    results[tk][mname] = {"gated_skipped": True, "reason": f"M3 ({m3_acc:.3f}) < M1+0.10 ({m1_acc+0.10:.3f})"}
                    print(f"  [GATED SKIP] {aid}: {results[tk][mname]['reason']}", flush=True)
                    continue

            t_l = time.perf_counter()
            st_l, body_l = _http_json("POST", "http://127.0.0.1:8000/v1/load_lora_adapter", {"lora_name": aid, "lora_path": entry["adapter_dir"]})
            load_ms = round((time.perf_counter() - t_l) * 1000.0, 1)
            if st_l != 200:
                results[tk][mname] = {"load_error": f"HTTP {st_l}: {body_l}"}
                continue
            try:
                # HF vs vLLM top-5 logprob parity check on 1 probe prompt
                if aid in hf_parity_top5:
                    st_p, b_p = _http_json("POST", "http://127.0.0.1:8000/v1/chat/completions", {
                        "model": aid, "messages": [{"role": "user", "content": PARITY_PROMPT}],
                        "max_tokens": 1, "temperature": 0.0, "logprobs": True, "top_logprobs": 5,
                        "chat_template_kwargs": {"enable_thinking": False},
                    })
                    if st_p == 200 and isinstance(b_p, dict):
                        vllm_t5 = {x["token"]: round(float(x["logprob"]), 4) for x in b_p["choices"][0]["logprobs"]["content"][0]["top_logprobs"]}
                        hf_t5 = hf_parity_top5[aid]
                        shared = set(vllm_t5) & set(hf_t5)
                        parity_report[aid] = {
                            "hf_top5": hf_t5, "vllm_top5": vllm_t5,
                            "shared_tokens": sorted(shared),
                            "max_shared_lp_diff": round(max(abs(vllm_t5[k] - hf_t5[k]) for k in shared), 4) if shared else None,
                        }

                r_v = eval_dataset(f"{aid}__V", tk, specs_cfg[tk]["splits"]["V"], aid, lambda it: [{"role": "user", "content": it["prompt"]}], covered_combos=entry["covered_combos"])
                r_ae = eval_dataset(f"{aid}__A_eval", "anchor", a_eval, aid, lambda it: [{"role": "user", "content": it["prompt"]}], is_anchor=True)
            finally:
                _http_json("POST", "http://127.0.0.1:8000/v1/unload_lora_adapter", {"lora_name": aid})

            ci_0 = paired_ci(results[tk]["M0_base_0shot"]["ok_vector"], r_v["ok_vector"])
            ci_p = paired_ci(results[tk]["M0_full_P"]["ok_vector"], r_v["ok_vector"])
            ci_ae = paired_ci(aeval_base["ok_vector"], r_ae["ok_vector"])
            if "M1_D1_45st" in results[tk] and "ok_vector" in results[tk]["M1_D1_45st"]:
                r_v["ci_vs_M1"] = paired_ci(results[tk]["M1_D1_45st"]["ok_vector"], r_v["ok_vector"])
            if "M2_fixed48_45st" in results[tk] and "ok_vector" in results[tk]["M2_fixed48_45st"]:
                r_v["ci_vs_M2"] = paired_ci(results[tk]["M2_fixed48_45st"]["ok_vector"], r_v["ok_vector"])

            r_v["load_ms"] = load_ms
            r_v["train_meta"] = {k: v for k, v in entry.items() if k != "covered_combos"}
            r_v["A_eval"] = {k: v for k, v in r_ae.items() if k != "ok_vector"}
            r_v["ci_vs_0shot"] = ci_0
            r_v["ci_vs_full_P"] = ci_p
            r_v["ci_A_eval_vs_base"] = ci_ae
            results[tk][mname] = r_v
            print(
                f"  [{aid}] acc={r_v['content_acc']:.3f} (vs_0s={ci_0['delta_pp']:+.1f}pp, vs_P={ci_p['delta_pp']:+.1f}pp) "
                f"[seenD1={r_v['seen_in_D1_acc']*100:.0f}%, unsD1={r_v['unseen_in_D1_acc']*100:.0f}% | "
                f"covAdapt={r_v['covered_in_adapt_acc'] if r_v['covered_in_adapt_acc'] is not None else -1:.2f}({r_v['n_covered_in_adapt']}), "
                f"novel={r_v['truly_novel_combo_acc'] if r_v['truly_novel_combo_acc'] is not None else -1:.2f}({r_v['n_truly_novel_combo']})] | "
                f"A_eval={r_ae['content_acc']:.3f} ({ci_ae['delta_pp']:+.1f}pp) | tot_adapt={entry['total_adapt_s_excl_afit_prep']}s",
                flush=True,
            )
    finally:
        stop_vllm(proc2, log_f2)

    clean_results = {tk: {m: {k: v for k, v in r.items() if k != "ok_vector"} for m, r in mdict.items()} for tk, mdict in results.items()}
    clean_audits = {tk: {an: {k: v for k, v in av.items() if k != "combos_covered_set"} for an, av in ad.items()} for tk, ad in audits.items()}
    report = {
        "model_id": MODEL_ID,
        "timing": {"total_wall_s": round(time.perf_counter() - t_global, 1), "vllm_boot1_s": boot1_s, "hf_load_s": hf_load_s, "afit_prep_s": afit_prep_s, "vllm_boot2_s": boot2_s, "vram_after_hf_gib": vram_after_hf},
        "A_eval_base_0shot": {k: v for k, v in aeval_base.items() if k != "ok_vector"},
        "hf_vllm_parity_probe": parity_report,
        "practice_audits": clean_audits,
        "tasks": clean_results,
    }
    (work_dir / "p0a5_report.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.local_entrypoint()
def main() -> None:
    report = run_p0a5_probe.remote()
    out_path = Path(__file__).resolve().parent / "p0a5_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== P0-A5 COMPLETE ({report['timing']['total_wall_s']}s) -> {out_path} ===")
    print("HF vs vLLM parity:", json.dumps(report["hf_vllm_parity_probe"], indent=2))
    for tk, md in report["tasks"].items():
        print(f"\n--- {tk} ---")
        for m, r in md.items():
            if "content_acc" not in r:
                print(f"  {m:24s}: {r}")
                continue
            extra = ""
            if "A_eval" in r:
                extra = f" | A_eval={r['A_eval']['content_acc']*100:.1f}% | tot={r['train_meta']['total_adapt_s_excl_afit_prep']}s"
            cov = ""
            if "truly_novel_combo_acc" in r and r["truly_novel_combo_acc"] is not None:
                cov = f" | cov={r['covered_in_adapt_acc']*100:.0f}%({r['n_covered_in_adapt']}) nov={r['truly_novel_combo_acc']*100:.0f}%({r['n_truly_novel_combo']})"
            print(f"  {m:24s}: acc={r['content_acc']*100:5.1f}% (sD1={r.get('seen_in_D1_acc',0)*100:4.0f}%, uD1={r.get('unseen_in_D1_acc',0)*100:4.0f}%){cov}{extra}")
