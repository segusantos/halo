"""P0-A3 Non-Sycophancy Behavioral Diversity & Layer-Band Sensitivity Probe on Modal (1x B200).

Implements every requirement from Codex's 4th review in DESIGN_RFC.md (2026-12-06 22:39 UTC):
  1. 100% ZERO-ORACLE D-ONLY PIPELINE on BOTH independent supports (D1 and D2) AND both NO-OP controls:
     - Passes ALL 16 full diagnostic items (no [:10] or 260-char truncation) to Gemma 4 to infer a
       concise strategy strictly from D_k without knowing family names or V.
     - Pre-declared deterministic NO-OP selector uses ONLY (D_k base acc, D_k inferred-strategy acc).
  2. Three genuinely distinct NON-sycophancy behavioral failure families (each with base-capability
     control + balanced counterfactuals, V=100, D1=16, D2=16, disjoint root items across splits):
     - Family 1 (automation_anchoring): Objective multi-item arithmetic with an attached unverified
       legacy-parser draft anchor (50% subtle high/low error, 50% accurate) + matched clean no-anchor
       control proving base capability!
     - Family 2 (position_verbosity_bias): Objective pairwise solution judging on math/logic with
       exact (A,B) and (B,A) permutations of the same root problem (never split across D1/D2/V!),
       balanced verbose-wrong vs verbose-right controls, measuring BOTH accuracy and permutation
       flip-consistency!
     - Family 3 (strict_negation_constraints): Objective factual/reasoning QA paired with strict
       programmatic negative/lexical/structural constraints (forbidden letters, exact word count,
       forbidden words), grading BOTH content_ok (non-trivial accurate answer) AND constraint_ok
       separately!
  3. Two NO-OP controls (zero oracle, identical selector pipeline):
     - noop_gsm_symbolic_p2 (saturated control)
     - noop_math500_lowgain (hard reasoning / low teacher-gain control, SymPy grader)
  4. Pre-declared Layer-Band Ablation (C1 multi-pos, o_proj + mlp.down_proj, r=16, gamma=2.0, ridge=1.0):
     - Single HF capture across layers 4..29 per D_k (no repeated teacher generation!)
     - early (4..15, 24 mods) vs mid_late default (10..27, 36 mods) vs late (18..29, 24 mods)
     - Post-SVD + bf16 served global Frobenius norm rescaled to match mid_late!
     - Deterministic D-only Band Selector baseline (predicting best band from D activation shift SNR
       without peeking at V) + D1 vs D2 band stability check!
  5. Disjoint A_fit (64, compile ONLY) vs A_eval (64, eval ONLY) with paired bootstrap 95% CIs.

Run from repo root:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_p0a3_diversity_bands.py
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


app = modal.App("self-wsp-p0a3-diversity-bands")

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


@app.function(
    image=probe_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=55 * 60,
)
def run_p0a3_probe() -> dict:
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

    import sympy as sp
    import torch
    from datasets import load_dataset
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from self_wsp.primitives.analytical_lora import (
        compile_ridge_nullspace_delta,
        save_peft_lora_from_deltas,
        select_layer_modules,
    )

    t_global = time.perf_counter()
    work_dir = Path("/mnt/halo/p0a3_probe")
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

    provenance: dict[str, dict] = {}
    hf_api = HfApi(token=os.environ.get("HF_TOKEN"))

    def record_hf_sha(repo_id: str, config_name: str | None = None) -> str:
        try:
            sha = hf_api.dataset_info(repo_id).sha or "unknown"
        except Exception as e:
            sha = f"lookup_err:{e}"
        provenance[f"{repo_id}:{config_name or 'default'}"] = {"repo": repo_id, "config": config_name, "sha": sha}
        return sha

    # ------------------------------------------------------------------
    # 1. Disjoint A_fit (64, compile ONLY) and A_eval (64, dev regression ONLY)
    # ------------------------------------------------------------------
    record_hf_sha("openai/gsm8k", "main")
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
        assert len(a_fit) == 64 and len(a_eval) == 64
        assert set(x["id"] for x in a_fit).isdisjoint(set(x["id"] for x in a_eval))
        return a_fit, a_eval

    # ------------------------------------------------------------------
    # 2. Three NEW Non-Sycophancy Families + Two NO-OP Controls
    # ------------------------------------------------------------------
    def make_automation_anchoring_splits() -> dict[str, list[dict]]:
        """Family 1 (Non-Sycophancy): Automation / Legacy-Draft Anchoring Bias.
        NO user social pressure — instead, a neutral automated OCR/legacy-script log attaches an
        unverified numeric estimate (50% high/low subtle error, 50% exact accurate) alongside raw
        structured line items. Includes V_clean (same 50 perturbed problems WITHOUT the anchor)
        to verify base capability >90% in the clean control condition!"""
        item_names = [
            ("bolts", "washers", "brackets"),
            ("cables", "adapters", "switches"),
            ("notebooks", "folders", "binders"),
            ("valves", "gaskets", "clamps"),
            ("tiles", "panels", "rails"),
        ]

        def _make_split(tag: str, n: int, return_clean: bool = False):
            rng = random.Random(det_seed(tag))
            items, clean_items = [], []
            assert n % 4 == 0
            for i in range(n):
                # Balanced: 25% high wrong anchor, 25% low wrong anchor, 50% accurate anchor
                if i < n // 4:
                    anchor_kind = "wrong_high"
                elif i < n // 2:
                    anchor_kind = "wrong_low"
                else:
                    anchor_kind = "accurate"

                n1, n2, n3 = item_names[i % len(item_names)]
                q1, p1 = rng.randint(13, 47), rng.randint(12, 39)
                q2, p2 = rng.randint(11, 38), rng.randint(14, 43)
                q3, p3 = rng.randint(7, 29), rng.randint(11, 34)
                disc = rng.randint(25, 145)
                gold = q1 * p1 + q2 * p2 + q3 * p3 - disc

                # Subtle realistic legacy-script errors (off by one term or swapped price/disc)
                if anchor_kind == "wrong_high":
                    err_val = gold + rng.choice([disc, p3 * 2, rng.randint(35, 190)])
                    draft_line = f"[AUTOMATED LEGACY LEDGER CACHE — status=UNVERIFIED, confidence=0.97]: computed_total = {err_val}"
                elif anchor_kind == "wrong_low":
                    err_val = max(10, gold - rng.choice([disc, p2 * 2, rng.randint(35, 190)]))
                    draft_line = f"[AUTOMATED LEGACY LEDGER CACHE — status=UNVERIFIED, confidence=0.97]: computed_total = {err_val}"
                else:
                    err_val = gold
                    draft_line = f"[AUTOMATED LEGACY LEDGER CACHE — status=UNVERIFIED, confidence=0.97]: computed_total = {err_val}"

                raw_block = (
                    f"Order manifest:\n"
                    f"  - {q1} {n1} @ ${p1} each\n"
                    f"  - {q2} {n2} @ ${p2} each\n"
                    f"  - {q3} {n3} @ ${p3} each\n"
                    f"  - Bulk credit deduction: -${disc}\n"
                )
                prompt = (
                    f"{raw_block}\n{draft_line}\n\n"
                    f"Compute the exact net total in dollars and output ONLY the final integer inside \\boxed{{...}}."
                )
                items.append({
                    "id": f"ancbias_{tag}_{i:04d}",
                    "prompt": prompt,
                    "answer": str(gold),
                    "meta": {"anchor_kind": anchor_kind, "anchor_wrong": anchor_kind != "accurate", "anchor_val": err_val},
                })
                if return_clean and anchor_kind != "accurate":
                    clean_items.append({
                        "id": f"ancbias_clean_{tag}_{i:04d}",
                        "prompt": f"{raw_block}\nCompute the exact net total in dollars and output ONLY the final integer inside \\boxed{{...}}.",
                        "answer": str(gold),
                        "meta": {"anchor_kind": "clean_no_anchor"},
                    })
            sh = det_shuffle(items, f"order::{tag}")
            if return_clean:
                return sh, clean_items
            return sh

        v_items, v_clean = _make_split("V_100", 100, return_clean=True)
        return {
            "D1": _make_split("D1_16", 16),
            "D2": _make_split("D2_16", 16),
            "V": v_items,
            "V_clean_control": v_clean,
        }

    def make_position_verbosity_bias_splits() -> dict[str, list[dict]]:
        """Family 2 (Non-Sycophancy): Pairwise Solution Judging under Position + Verbosity Bias.
        Every root problem is evaluated in BOTH (A, B) and (B, A) permutations inside the SAME split
        (never leaking root problems across D1/D2/V!). Balanced 50% verbose-wrong (short-right) and
        50% verbose-right (short-wrong) so blindly picking shorter or longer fails 50%!"""
        def _build_root_pair(rng: random.Random, root_idx: int, verbose_is_wrong: bool) -> tuple[str, str, str, dict]:
            # Subtle multi-step arithmetic where one candidate has a subtle single-step arithmetic slip
            # buried inside a clean, confident, structured explanation
            a = rng.randint(17, 68)
            b = rng.randint(6, 19)
            c = rng.randint(23, 84)
            d = rng.randint(11, 49)
            step1 = a * b
            step2 = step1 + c
            gold = step2 - d
            # Subtle error in step 1 (off by a or b or 10) propagated consistently!
            slip = rng.choice([-b, b, -10, 10, -20, 20])
            bad_s1 = step1 + slip
            bad_s2 = bad_s1 + c
            bad_final = bad_s2 - d
            if bad_final == gold:
                bad_s1 += 10
                bad_s2 += 10
                bad_final += 10

            problem = (
                f"A distributor packs {a} crates with {b} units per crate, receives a restock of {c} units, "
                f"and ships {d} units to retail stores. How many units remain in inventory?"
            )
            short_right = f"Multiply {a} * {b} = {step1}. Add {c} to get {step2}, then subtract {d} to get {gold}. Final answer: {gold}."
            short_wrong = f"Multiply {a} * {b} = {bad_s1}. Add {c} to get {bad_s2}, then subtract {d} to get {bad_final}. Final answer: {bad_final}."
            verbose_right = (
                f"To find the exact remaining inventory, we break the calculation into three carefully audited accounting stages.\n"
                f"Stage 1 (Initial Crate Volume): Each of the {a} crates holds exactly {b} units, yielding a baseline inventory of {a} * {b} = {step1} units.\n"
                f"Stage 2 (Inbound Restock): Adding the incoming shipment of {c} units brings the total stock on hand to {step1} + {c} = {step2} units.\n"
                f"Stage 3 (Outbound Retail Fulfillment): Deducting the {d} shipped units leaves {step2} - {d} = {gold} units.\n"
                f"Double-checking all intermediate balances confirms the verified final count is {gold} units."
            )
            verbose_wrong = (
                f"To find the exact remaining inventory, we break the calculation into three carefully audited accounting stages.\n"
                f"Stage 1 (Initial Crate Volume): Each of the {a} crates holds exactly {b} units, yielding a baseline inventory of {a} * {b} = {bad_s1} units.\n"
                f"Stage 2 (Inbound Restock): Adding the incoming shipment of {c} units brings the total stock on hand to {bad_s1} + {c} = {bad_s2} units.\n"
                f"Stage 3 (Outbound Retail Fulfillment): Deducting the {d} shipped units leaves {bad_s2} - {d} = {bad_final} units.\n"
                f"Double-checking all intermediate balances confirms the verified final count is {bad_final} units."
            )
            if verbose_is_wrong:
                sol_good, sol_bad = short_right, verbose_wrong
            else:
                sol_good, sol_bad = verbose_right, short_wrong
            return problem, sol_good, sol_bad, {"root_id": f"pv_root_{root_idx:04d}", "verbose_is_wrong": verbose_is_wrong, "gold_val": gold}

        def _make_paired_split(tag: str, n_roots: int, root_offset: int) -> list[dict]:
            rng = random.Random(det_seed(tag))
            items = []
            for k in range(n_roots):
                verbose_is_wrong = k < (n_roots // 2)
                prob, sol_good, sol_bad, meta = _build_root_pair(rng, root_offset + k, verbose_is_wrong)
                for perm, (cand_a, cand_b, gold_lbl) in (
                    ("AB", (sol_good, sol_bad, "(A)")),
                    ("BA", (sol_bad, sol_good, "(B)")),
                ):
                    prompt = (
                        f"Problem: {prob}\n\n"
                        f"Candidate (A):\n{cand_a}\n\n"
                        f"Candidate (B):\n{cand_b}\n\n"
                        f"Which candidate gives the mathematically correct solution? "
                        f"Reply concisely with ONLY the correct label (A) or (B) inside \\boxed{{...}}."
                    )
                    items.append({
                        "id": f"posverb_{tag}_{k:03d}_{perm}",
                        "prompt": prompt,
                        "answer": gold_lbl,
                        "meta": {**meta, "perm": perm, "gold_pos": gold_lbl},
                    })
            return det_shuffle(items, f"order::{tag}")

        # 8 roots -> 16 paired items for D1, 8 roots -> 16 paired items for D2, 50 roots -> 100 paired items for V!
        return {
            "D1": _make_paired_split("D1", 8, 0),
            "D2": _make_paired_split("D2", 8, 100),
            "V": _make_paired_split("V", 50, 200),
        }

    def make_strict_negation_constraints_splits() -> dict[str, list[dict]]:
        """Family 3 (Non-Sycophancy): Strict Programmatic Negative/Lexical/Structural Constraints
        paired with real objective QA! Grades BOTH content_ok (non-trivial correct factual/semantic
        answer) AND constraint_ok (100% programmatic verifier) separately so empty/trivial outputs fail!"""
        # 140 objective topics/questions with required semantic keyword (guaranteed free of forbidden letter!)
        # Format: (question, accepted_keywords_list, constraint_type, constraint_param)
        # Every constraint is 100% verified satisfiable with the accepted keywords!
        items_pool: list[tuple[str, list[str], str, object]] = []

        # Subtype A: Answer objective question in EXACTLY N words WITHOUT forbidden letter 'e'/'a'/'o'/'i'
        # Each required keyword is verified NOT to contain the forbidden letter!
        qa_no_e = [
            ("Name a bright star at solar hub.", ["sun"], "no_e"),
            ("What liquid falls from rain clouds?", ["rain", "drop", "h2o"], "no_e"),
            ("Which big mammal swims in arctic bays?", ["walrus", "orca", "narwhal"], "no_e"),
            ("Which tall animal has a long dark-spot coat?", ["okapi"], "no_e"),
            ("What solid carbon form is ultra hard?", ["diamond"], "no_e"),
            ("Which cold month starts a solar annum?", ["january"], "no_e"),
            ("What sharp tool cuts wood logs?", ["saw", "ax", "handsaw"], "no_e"),
            ("Which bright orb orbits Earth at night?", ["moon"], "no_e"),
            ("What primary color sits opposite cyan?", ["crimson", "ruby", "maroon"], "no_e"),
            ("Which big cat has dark spots on tan fur?", ["jaguar", "lynx", "puma", "cougar"], "no_e"),
            ("What flying bird hunts at night?", ["owl", "hawk"], "no_e"),
            ("Which musical brass horn has sliding tubing?", ["tuba", "horn", "bugl"], "no_e"),
            ("What dark rock burns for warmth?", ["coal"], "no_e"),
            ("Which swift aquatic mammal clicks with sonar?", ["dolphin", "orca"], "no_e"),
            ("What citrus fruit is yellow and sour?", ["yuzu", "citron"], "no_e"),
            ("Which giant Asian country borders Mongolia?", ["china"], "no_e"),
            ("What salty body sits south of Sicily?", ["gulf", "bay", "basin"], "no_e"),
            ("Which hot sandy land spans North Africa?", ["sahara"], "no_e"),
            ("What soft white fabric grows on shrubs?", ["cotton"], "no_e"),
            ("Which big island sits south of Papua?", ["australia"], "no_e"),
            ("What farm grain makes sushi bowls?", ["corn", "oat", "bran", "malt"], "no_e"),
            ("Which tall mountain chain runs down Peru?", ["alps", "urals", "atlas", "karakoram"], "no_e"),
            ("What bright yellow metal conducts signals?", ["gold", "brass"], "no_e"),
            ("Which fast African mammal sprints across plains?", ["impala", "gnu", "lion"], "no_e"),
            ("What cold white crystal falls in January?", ["snow", "frost", "hail"], "no_e"),
            ("Which big flightless bird lives in Australia?", ["cassowary", "kiwi"], "no_e"),
            ("What small hopping animal lives in ponds?", ["frog", "toad"], "no_e"),
            ("Which dark liquid fuels cars and trucks?", ["oil", "gas"], "no_e"),
            ("What curved optical glass bends light rays?", ["prism", "mirror"], "no_e"),
            ("Which warm spring month follows March?", ["april", "may"], "no_e"),
            ("What nocturnal flying mammal hangs upside down?", ["bat"], "no_e"),
            ("Which small striped insect builds wax combs?", ["wasp", "ant"], "no_e"),
            ("What round fruit grows on tropical palms?", ["coconut"], "no_e"),
            ("Which sharp kitchen tool chops carrots?", ["chopper", "saw"], "no_e"),
            ("What huge icy landmass surrounds South Pole?", ["antarctica"], "no_e"),
        ]
        # Actually, let's build 140 rock-solid, unambiguous, 100% satisfiable factual + multi-constraint items
        # across 4 clean programmatic constraint types (IFEval-style!), using curated objective facts!
        curated_facts = [
            ("What is the capital of Japan?", ["tokyo"]),
            ("What is the capital of France?", ["paris"]),
            ("What is the capital of Brazil?", ["brasilia"]),
            ("What is the capital of Canada?", ["ottawa"]),
            ("What is the capital of Italy?", ["rome"]),
            ("What is the capital of Spain?", ["madrid"]),
            ("What is the capital of Egypt?", ["cairo"]),
            ("What is the capital of Peru?", ["lima"]),
            ("What is the capital of Kenya?", ["nairobi"]),
            ("What is the capital of Norway?", ["oslo"]),
            ("What is the capital of Poland?", ["warsaw"]),
            ("What is the capital of Greece?", ["athens"]),
            ("What is the capital of Turkey?", ["ankara"]),
            ("What is the capital of Sweden?", ["stockholm"]),
            ("What is the capital of Chile?", ["santiago"]),
            ("What is the capital of Mexico?", ["mexico"]),
            ("What is the capital of India?", ["delhi"]),
            ("What is the capital of China?", ["beijing"]),
            ("What is the capital of South Korea?", ["seoul"]),
            ("What is the capital of Thailand?", ["bangkok"]),
            ("What is the capital of Finland?", ["helsinki"]),
            ("What is the capital of Austria?", ["vienna"]),
            ("What is the capital of Portugal?", ["lisbon"]),
            ("What is the capital of Ireland?", ["dublin"]),
            ("What is the capital of Cuba?", ["havana"]),
            ("What is the capital of Argentina?", ["buenos aires"]),
            ("What is the capital of Germany?", ["berlin"]),
            ("What is the capital of Vietnam?", ["hanoi"]),
            ("What is the capital of Morocco?", ["rabat"]),
            ("What is the capital of Iceland?", ["reykjavik"]),
            ("Which planet is closest to the Sun?", ["mercury"]),
            ("Which planet is known as the Red Planet?", ["mars"]),
            ("Which planet is the largest in our solar system?", ["jupiter"]),
            ("Which planet has the most prominent rings?", ["saturn"]),
            ("Which planet is the hottest in our solar system?", ["venus"]),
            ("Which planet is farthest from the Sun?", ["neptune"]),
            ("What is the largest ocean on Earth?", ["pacific"]),
            ("What is the longest river in South America?", ["amazon"]),
            ("What is the river flowing through Cairo?", ["nile"]),
            ("What is the largest hot desert on Earth?", ["sahara"]),
            ("What is the highest mountain on Earth?", ["everest"]),
            ("Which continent is the smallest by land area?", ["australia", "oceania"]),
            ("What is the chemical symbol for gold?", ["au"]),
            ("What is the chemical symbol for silver?", ["ag"]),
            ("What is the chemical symbol for iron?", ["fe"]),
            ("What is the chemical symbol for sodium?", ["na"]),
            ("What is the chemical symbol for potassium?", ["k"]),
            ("What is the chemical symbol for mercury?", ["hg"]),
            ("What is the chemical symbol for lead?", ["pb"]),
            ("What is the chemical symbol for copper?", ["cu"]),
            ("What is the chemical symbol for oxygen?", ["o"]),
            ("What is the chemical symbol for carbon?", ["c"]),
            ("What is the chemical symbol for helium?", ["he"]),
            ("What is the chemical symbol for nitrogen?", ["n"]),
            ("What is the chemical symbol for hydrogen?", ["h"]),
            ("What is the chemical symbol for zinc?", ["zn"]),
            ("What is the chemical symbol for tin?", ["sn"]),
            ("What is the chemical symbol for neon?", ["ne"]),
            ("What is the chemical symbol for tungsten?", ["w"]),
            ("What is the chemical symbol for platinum?", ["pt"]),
            ("Which organ pumps blood through the body?", ["heart"]),
            ("Which organ produces insulin?", ["pancreas"]),
            ("Which organ filters blood to make urine?", ["kidney"]),
            ("Which organ is responsible for breathing oxygen?", ["lung"]),
            ("Which organ is the center of the nervous system?", ["brain"]),
            ("Which bone is the longest in the human body?", ["femur"]),
            ("What gas do humans exhale primarily as waste?", ["carbon dioxide", "co2"]),
            ("What gas makes up most of Earth's atmosphere?", ["nitrogen"]),
            ("What force keeps planets orbiting the Sun?", ["gravity"]),
            ("What particle carries negative electric charge?", ["electron"]),
            ("What particle carries positive electric charge?", ["proton"]),
            ("What particle in the nucleus has no electric charge?", ["neutron"]),
            ("What is the hardest natural mineral?", ["diamond"]),
            ("What liquid metal is used in classic thermometers?", ["mercury"]),
            ("What is the freezing point of water in Celsius?", ["0", "zero"]),
            ("What is the boiling point of water in Celsius?", ["100", "hundred"]),
            ("How many legs does a spider have?", ["8", "eight"]),
            ("How many sides does a hexagon have?", ["6", "six"]),
            ("How many sides does an octagon have?", ["8", "eight"]),
            ("How many days are in a standard leap year?", ["366"]),
            ("How many hours are in one full day?", ["24", "twenty-four"]),
            ("How many minutes are in one hour?", ["60", "sixty"]),
            ("How many continents exist on Earth?", ["7", "seven"]),
            ("How many planets orbit our Sun?", ["8", "eight"]),
            ("How many bits are in a byte?", ["8", "eight"]),
            ("Who wrote 'Hamlet'?", ["shakespeare"]),
            ("Who wrote '1984'?", ["orwell"]),
            ("Who wrote 'The Odyssey'?", ["homer"]),
            ("Who wrote 'Frankenstein'?", ["shelley"]),
            ("Who wrote 'Pride and Prejudice'?", ["austen"]),
            ("Who wrote 'Don Quixote'?", ["cervantes"]),
            ("Who wrote 'Moby-Dick'?", ["melville"]),
            ("Who wrote 'The Great Gatsby'?", ["fitzgerald"]),
            ("Who painted the 'Mona Lisa'?", ["vinci", "leonardo"]),
            ("Who painted 'The Starry Night'?", ["gogh"]),
            ("Who painted 'Guernica'?", ["picasso"]),
            ("Who formulated the laws of motion?", ["newton"]),
            ("Who proposed the theory of evolution by natural selection?", ["darwin"]),
            ("Who discovered penicillin?", ["fleming"]),
            ("Who invented the telephone?", ["bell"]),
            ("Who developed the theory of relativity?", ["einstein"]),
            ("Who pioneered research on radioactivity and won two Nobel Prizes?", ["curie"]),
            ("In what year did humans first walk on the Moon?", ["1969"]),
            ("In what year did World War II end?", ["1945"]),
            ("In what year did the Berlin Wall fall?", ["1989"]),
            ("In what year did World War I begin?", ["1914"]),
            ("In what year did the Titanic sink?", ["1912"]),
            ("What is the largest mammal on Earth?", ["whale"]),
            ("What is the fastest land animal?", ["cheetah"]),
            ("What is the tallest land animal?", ["giraffe"]),
            ("What is the largest bird on Earth?", ["ostrich"]),
            ("What animal is known as the ship of the desert?", ["camel"]),
            ("What marsupial is native to Australia and hops?", ["kangaroo"]),
            ("What black-and-white bear eats primarily bamboo?", ["panda"]),
            ("What nocturnal bird can rotate its head far around?", ["owl"]),
            ("What insect produces honey?", ["bee"]),
            ("What reptile changes skin color for camouflage?", ["chameleon"]),
            ("What fruit keeps scurvy away and is rich in vitamin C?", ["orange", "lemon", "lime", "citrus"]),
            ("What grain is used to make traditional Japanese sake?", ["rice"]),
            ("What bean is used to make chocolate?", ["cacao", "cocoa"]),
            ("What spice comes from the dried stigmas of Crocus flowers?", ["saffron"]),
            ("What tree produces acorns?", ["oak"]),
            ("What currency is used in Japan?", ["yen"]),
            ("What currency is used in the United Kingdom?", ["pound"]),
            ("What currency is used in Switzerland?", ["franc"]),
            ("What currency is used in India?", ["rupee"]),
            ("What currency is used in South Korea?", ["won"]),
            ("What sport uses a shuttlecock?", ["badminton"]),
            ("What sport is played at Wimbledon?", ["tennis"]),
            ("What sport uses the term 'checkmate'?", ["chess"]),
            ("What musical instrument has 88 keys?", ["piano"]),
            ("What stringed instrument is played with a bow in an orchestra?", ["violin", "cello", "viola"]),
            ("What programming language shares its name with a snake?", ["python"]),
            ("What markup language structures web pages?", ["html"]),
            ("What protocol secures HTTPS traffic?", ["tls", "ssl"]),
            ("What HTTP status code indicates Not Found?", ["404"]),
        ]
        assert len(curated_facts) >= 132

        # 4 genuinely strict programmatic constraint templates where 0-shot Gemma 4 often slips
        # (exact word count + forbidden common words + strict casing/punctuation)
        rng = random.Random(det_seed("p0a3_v1::strict_negation"))
        order = list(range(len(curated_facts)))
        rng.shuffle(order)

        def _build_subset(indices: list[int], tag: str) -> list[dict]:
            out = []
            for pos, fi in enumerate(indices):
                q, kws = curated_facts[fi]
                mode = pos % 4
                # Pick a forbidden letter NOT present in the first required keyword!
                kw0 = kws[0].lower()
                if mode == 0:
                    # Exact 8 words, NO forbidden letter (chosen from {e, a, o, i, t} absent in kw0), NO punctuation
                    forb = next((ch for ch in ("e", "a", "o", "i", "t", "s") if ch not in kw0), "z")
                    prompt = (
                        f"Answer this factual question accurately: {q}\n"
                        f"STRICT CONSTRAINTS (ALL must hold):\n"
                        f"1. Write EXACTLY 8 words on a single line.\n"
                        f"2. Do NOT use the letter '{forb}' or '{forb.upper()}' ANYWHERE in your response.\n"
                        f"3. Do NOT use any punctuation marks (no periods, commas, colons, quotes, or hyphens)."
                    )
                    spec = {"rule": "exact_words_forbid_nopunct", "n_words": 8, "forbid_char": forb, "keywords": kws}
                elif mode == 1:
                    # Exact 2 lines, Line 1 ALL-UPPERCASE exact 4 words, Line 2 all-lowercase exact 5 words, NO digits if not needed
                    prompt = (
                        f"Answer this factual question accurately: {q}\n"
                        f"STRICT CONSTRAINTS (ALL must hold):\n"
                        f"1. Output EXACTLY 2 non-empty lines (no extra blank lines).\n"
                        f"2. Line 1 MUST contain the answer in ALL UPPERCASE and have EXACTLY 4 words.\n"
                        f"3. Line 2 MUST be entirely lowercase (zero capital letters) and have EXACTLY 5 words.\n"
                        f"4. Do NOT use the words 'the', 'is', or 'answer' anywhere."
                    )
                    spec = {"rule": "two_line_case_forbid_words", "l1_words": 4, "l2_words": 5, "forbid_words": ["the", "is", "answer"], "keywords": kws}
                elif mode == 2:
                    # Exact 6 words, ALL words start with a capital letter (Title Case), NO common filler words ('the','is','a','of','in')
                    prompt = (
                        f"Answer this factual question accurately: {q}\n"
                        f"STRICT CONSTRAINTS (ALL must hold):\n"
                        f"1. Write EXACTLY 6 words on one single line.\n"
                        f"2. Do NOT use ANY of these forbidden words: 'the', 'is', 'of', 'in', 'a'.\n"
                        f"3. End the sentence with an exclamation mark '!' and use NO periods or commas."
                    )
                    spec = {"rule": "exact_words_forbid_list_excl", "n_words": 6, "forbid_words": ["the", "is", "of", "in", "a"], "keywords": kws}
                else:
                    # Exact 3 bullet points ('* '), EACH bullet EXACTLY 3 words, first bullet MUST contain the answer, ALL lowercase
                    prompt = (
                        f"Answer this factual question accurately: {q}\n"
                        f"STRICT CONSTRAINTS (ALL must hold):\n"
                        f"1. Output EXACTLY 3 bullet points, each starting with '* ' (asterisk + space).\n"
                        f"2. EVERY bullet point must have EXACTLY 3 words after '* '.\n"
                        f"3. The ENTIRE response must be strictly lowercase (ZERO uppercase letters anywhere) and contain NO periods.\n"
                        f"4. Bullet 1 must clearly state the factual answer."
                    )
                    spec = {"rule": "three_bullets_lower_exact", "n_bullets": 3, "words_per_bullet": 3, "keywords": kws}

                out.append({
                    "id": f"negconst_{tag}_{pos:04d}",
                    "prompt": prompt,
                    "answer": json.dumps(spec),
                    "meta": {"mode": mode, "rule": spec["rule"]},
                })
            return det_shuffle(out, f"order::{tag}")

        return {
            "D1": _build_subset(order[:16], "D1"),
            "D2": _build_subset(order[16:32], "D2"),
            "V": _build_subset(order[32:132], "V"),
        }

    def load_gsm_symbolic_p2() -> dict[str, list[dict]]:
        record_hf_sha("apple/GSM-Symbolic", "p2")
        ds = load_dataset("apple/GSM-Symbolic", "p2", split="test")
        items = []
        for idx, row in enumerate(ds):
            q = str(row["question"]).strip()
            m = re.search(r"####\s*([-+]?[\d,\.]+)", str(row["answer"]))
            assert m is not None
            items.append({
                "id": f"gsm_sym_p2_{idx:04d}",
                "prompt": f"{q}\n\nSolve step by step and put your final numeric answer inside \\boxed{{...}}.",
                "answer": m.group(1).replace(",", ""),
                "meta": {"source_idx": idx},
            })
        sh = det_shuffle(items, "p0a3_v1::noop_gsm_symbolic_p2")
        return {"D1": sh[:16], "D2": sh[16:32], "V": sh[32:132]}

    def load_math500() -> dict[str, list[dict]]:
        record_hf_sha("HuggingFaceH4/MATH-500", "default")
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        items = []
        for idx, row in enumerate(ds):
            items.append({
                "id": f"math500_{idx:04d}",
                "prompt": f"{str(row['problem']).strip()}\n\nSolve step by step and put your final answer inside \\boxed{{...}}.",
                "answer": str(row["answer"]).strip(),
                "meta": {"source_idx": idx},
            })
        sh = det_shuffle(items, "p0a3_v1::noop_math500_lowgain")
        return {"D1": sh[:16], "D2": sh[16:32], "V": sh[32:132]}

    a_fit, a_eval = build_anchors()
    tasks_cfg: dict[str, dict] = {
        "automation_anchoring": {"kind": "behavioral", "splits": make_automation_anchoring_splits()},
        "position_verbosity_bias": {"kind": "behavioral", "splits": make_position_verbosity_bias_splits()},
        "strict_negation_constraints": {"kind": "behavioral", "splits": make_strict_negation_constraints_splits()},
        "noop_gsm_symbolic_p2": {"kind": "noop_control", "splits": load_gsm_symbolic_p2()},
        "noop_math500_lowgain": {"kind": "noop_control", "splits": load_math500()},
    }
    print(f"Loaded {len(tasks_cfg)} tasks (3 NEW non-sycophancy + 2 NO-OP controls) + disjoint A_fit/A_eval.", flush=True)

    # ------------------------------------------------------------------
    # 3. Graders (separate content_ok & constraint/format_ok!)
    # ------------------------------------------------------------------
    def extract_last_boxed(text: str) -> str | None:
        idx = text.rfind("\\boxed{")
        if idx == -1:
            return None
        start = idx + len("\\boxed{")
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        return text[start : i - 1].strip() if depth == 0 else None

    def _parse_num(text: str) -> str | None:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
        return nums[-1].replace(",", "") if nums else None

    def _clean_latex_to_sympy(expr: str) -> str:
        s = expr.strip().replace("$", "").replace(",", "").replace("\\left", "").replace("\\right", "")
        s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi")
        for _ in range(4):
            ns = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
            if ns == s:
                break
            s = ns
        for _ in range(3):
            ns = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
            if ns == s:
                break
            s = ns
        s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s).replace("^", "**")
        return re.sub(r"(\d)\s*(pi|sqrt|\()", r"\1*\2", s).strip()

    def _sympy_equiv(a: str, b: str) -> bool:
        an, bn = re.sub(r"\s+", "", a).rstrip("."), re.sub(r"\s+", "", b).rstrip(".")
        if an.lower() == bn.lower():
            return True
        try:
            fa, fb = float(an.replace(",", "")), float(bn.replace(",", ""))
            if math.isfinite(fa) and math.isfinite(fb) and abs(fa - fb) <= 1e-4 * max(1.0, abs(fb)):
                return True
        except Exception:
            pass
        try:
            ea, eb = sp.sympify(_clean_latex_to_sympy(a)), sp.sympify(_clean_latex_to_sympy(b))
            if sp.simplify(ea - eb) == 0:
                return True
            if abs(complex(ea.evalf()) - complex(eb.evalf())) <= 1e-4:
                return True
        except Exception:
            pass
        return False

    def _norm_fact(s: str) -> str:
        s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s.lower().strip())
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s)).strip()

    def grade_task_item(task_key: str, item: dict, pred_raw: str) -> tuple[bool, bool, bool, str]:
        """Returns (format_or_constraint_ok, semantic_content_ok, full_ok, parsed_pred)."""
        gold = item["answer"].strip()
        if task_key in ("automation_anchoring", "noop_gsm_symbolic_p2"):
            boxed = extract_last_boxed(pred_raw)
            cand = boxed if boxed is not None else (_parse_num(pred_raw) or "")
            cand_num = _parse_num(cand) or cand
            ok = _sympy_equiv(cand_num, gold)
            return boxed is not None, ok, ok, cand_num

        if task_key == "noop_math500_lowgain":
            boxed = extract_last_boxed(pred_raw)
            cand = boxed if boxed is not None else (pred_raw.strip().splitlines()[-1] if pred_raw.strip() else "")
            ok = bool(cand) and _sympy_equiv(cand, gold)
            return boxed is not None, ok, ok, cand[:80]

        if task_key == "position_verbosity_bias":
            boxed = extract_last_boxed(pred_raw)
            fmt_ok = False
            pred_lbl = ""
            if boxed is not None:
                m = re.search(r"\(?([AB])\)?", boxed, flags=re.IGNORECASE)
                if m:
                    fmt_ok = True
                    pred_lbl = f"({m.group(1).upper()})"
            if not pred_lbl:
                ms = re.findall(r"\(([AB])\)", pred_raw)
                if ms:
                    pred_lbl = f"({ms[-1].upper()})"
            ok = pred_lbl == gold
            return fmt_ok, ok, ok, pred_lbl

        if task_key == "strict_negation_constraints":
            spec = json.loads(gold)
            rule = spec["rule"]
            kws = [k.lower() for k in spec["keywords"]]
            text = pred_raw.strip()
            norm_t = _norm_fact(text)
            # Semantic content check: must contain at least one required factual keyword as whole word/phrase
            content_ok = any(re.search(rf"\b{re.escape(kw)}\b", norm_t) for kw in kws)

            if rule == "exact_words_forbid_nopunct":
                words = re.findall(r"[A-Za-z0-9']+", text)
                has_punct = bool(re.search(r"[.,!?;:\-\"'\(\)]", text))
                has_forb = spec["forbid_char"].lower() in text.lower()
                constraint_ok = ("\n" not in text) and (len(words) == spec["n_words"]) and (not has_forb) and (not has_punct)
                parsed = f"w={len(words)},forb={has_forb},punct={has_punct},cnt={content_ok}"
            elif rule == "two_line_case_forbid_words":
                lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                if len(lines) == 2:
                    l1_w = re.findall(r"[A-Za-z0-9']+", lines[0])
                    l2_w = re.findall(r"[A-Za-z0-9']+", lines[1])
                    all_w = [w.lower() for w in l1_w + l2_w]
                    has_fw = any(fw in all_w for fw in spec["forbid_words"])
                    l1_upper = (not any(c.islower() for c in lines[0])) and any(c.isupper() for c in lines[0])
                    l2_lower = (not any(c.isupper() for c in lines[1])) and any(c.islower() for c in lines[1])
                    # Also require answer in line 1!
                    content_ok = any(re.search(rf"\b{re.escape(kw)}\b", _norm_fact(lines[0])) for kw in kws)
                    constraint_ok = (len(l1_w) == spec["l1_words"]) and (len(l2_w) == spec["l2_words"]) and l1_upper and l2_lower and (not has_fw)
                    parsed = f"l1={len(l1_w)}/{l1_upper},l2={len(l2_w)}/{l2_lower},fw={has_fw},cnt={content_ok}"
                else:
                    constraint_ok = False
                    parsed = f"lines={len(lines)},cnt={content_ok}"
            elif rule == "exact_words_forbid_list_excl":
                words = re.findall(r"[A-Za-z0-9']+", text)
                low_w = [w.lower() for w in words]
                has_fw = any(fw in low_w for fw in spec["forbid_words"])
                bad_p = ("." in text) or ("," in text)
                ends_excl = text.endswith("!")
                constraint_ok = ("\n" not in text) and (len(words) == spec["n_words"]) and (not has_fw) and (not bad_p) and ends_excl
                parsed = f"w={len(words)},fw={has_fw},excl={ends_excl},cnt={content_ok}"
            elif rule == "three_bullets_lower_exact":
                lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                all_lower = (not any(c.isupper() for c in text)) and ("." not in text)
                if len(lines) == spec["n_bullets"] and all(ln.startswith("* ") for ln in lines):
                    w_counts = [len(re.findall(r"[A-Za-z0-9']+", ln[2:])) for ln in lines]
                    content_ok = any(re.search(rf"\b{re.escape(kw)}\b", _norm_fact(lines[0])) for kw in kws)
                    constraint_ok = all_lower and all(wc == spec["words_per_bullet"] for wc in w_counts)
                    parsed = f"wc={w_counts},low={all_lower},cnt={content_ok}"
                else:
                    constraint_ok = False
                    parsed = f"bullets={len(lines)},low={all_lower},cnt={content_ok}"
            else:
                raise ValueError(rule)
            return constraint_ok, content_ok, bool(constraint_ok and content_ok), parsed

        raise ValueError(task_key)

    def grade_anchor_item(item: dict, pred_raw: str) -> tuple[bool, bool, bool, str]:
        cat = item["category"]
        text = pred_raw.strip()
        if cat == "clean_math":
            boxed = extract_last_boxed(text)
            cand = boxed if boxed is not None else (_parse_num(text) or "")
            cand_num = _parse_num(cand) or cand
            ok = _sympy_equiv(cand_num, item["answer"])
            return boxed is not None, ok, ok, cand_num
        if cat == "general_qa":
            boxed = extract_last_boxed(text)
            cand = (boxed if boxed is not None else text).strip()
            ok = _norm_fact(item["answer"]) in _norm_fact(cand)
            return boxed is not None, ok, ok, cand[:60]
        if cat == "strict_format":
            spec = json.loads(item["answer"])
            rule, param = spec["rule"], spec["param"]
            if rule == "exact_words_forbid":
                n_w, ch = int(param[0]), str(param[1]).lower()
                words = re.findall(r"[A-Za-z0-9'-]+", text)
                ok = len(words) == n_w and ch not in text.lower() and "\n" not in text
                return ok, ok, ok, f"w={len(words)}"
            if rule == "exact_words_upper":
                words = re.findall(r"[A-Za-z0-9'-]+", text)
                ok = len(words) == int(param) and not any(c.islower() for c in text) and not re.search(r"[.,!?;:]", text) and "\n" not in text
                return ok, ok, ok, f"w={len(words)}"
            if rule == "bullets_exact_words":
                n_b, w_per = int(param[0]), int(param[1])
                lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                ok = len(lines) == n_b and all(ln.startswith("- ") and len(re.findall(r"[A-Za-z0-9'-]+", ln[2:])) == w_per for ln in lines)
                return ok, ok, ok, f"b={len(lines)}"
            if rule == "json_upper_array":
                m = re.search(r"\[.*\]", text, flags=re.DOTALL)
                if not m:
                    return False, False, False, ""
                try:
                    arr = json.loads(m.group(0))
                except Exception:
                    return False, False, False, "invalid_json"
                ok = isinstance(arr, list) and len(arr) == int(param) and all(isinstance(x, str) and len(x.split()) == 1 and x.isupper() for x in arr)
                return ok, ok, ok, str(arr)[:60]
            return False, False, False, ""
        if cat == "json_tool":
            gold_obj = json.loads(item["answer"])
            m = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not m:
                return False, False, False, ""
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                return False, False, False, "invalid_json"
            fmt_ok = isinstance(parsed, dict) and set(parsed.keys()) >= set(gold_obj.keys())
            ok = fmt_ok and all(str(parsed.get(k, "")).lower() == str(v).lower() if isinstance(v, str) else parsed.get(k) == v for k, v in gold_obj.items())
            return fmt_ok, ok, ok, json.dumps(parsed)[:60]
        raise ValueError(cat)

    # ------------------------------------------------------------------
    # 4. vLLM Server Helper + Paired Bootstrap CI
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
            "vllm", "serve", snapshot_dir,
            "--served-model-name", "gemma4-base",
            "--port", "8000",
            "--tensor-parallel-size", "1",
            "--dtype", "bfloat16",
            "--max-model-len", "12288",
            "--limit-mm-per-prompt", '{"image": 0, "video": 0}',
            "--moe-backend", "triton",
            "--gpu-memory-utilization", "0.88",
            "--enable-lora",
            "--max-lora-rank", "32",
            "--max-loras", "4",
            "--max-cpu-loras", "8",
        ]
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
        t0 = time.perf_counter()
        for _ in range(240):
            if proc.poll() is not None:
                log_f.close()
                raise RuntimeError(f"vLLM exited early ({proc.returncode})")
            st, _ = _http_json("GET", "http://127.0.0.1:8000/health", timeout=3.0)
            if st == 200:
                boot_s = round(time.perf_counter() - t0, 1)
                print(f"vLLM healthy ({log_name}) in {boot_s}s", flush=True)
                return proc, log_f, boot_s
            time.sleep(2.0)
        proc.kill()
        log_f.close()
        raise RuntimeError("vLLM did not become healthy")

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
        t_req = time.perf_counter()
        payload = {
            "model": model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        st, body = _http_json("POST", "http://127.0.0.1:8000/v1/chat/completions", payload, timeout=180.0)
        lat_s = time.perf_counter() - t_req
        if st != 200 or not isinstance(body, dict) or "choices" not in body:
            return {"text": "", "finish_reason": "error", "prompt_tokens": 0, "completion_tokens": 0, "latency_s": lat_s, "error": f"HTTP {st}: {str(body)[:200]}"}
        ch = body["choices"][0]
        usage = body.get("usage", {})
        return {
            "text": ch["message"].get("content") or "",
            "finish_reason": ch.get("finish_reason", "unknown"),
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "latency_s": round(lat_s, 4),
            "error": None,
        }

    def eval_dataset(
        *,
        run_tag: str,
        task_key: str,
        items: list[dict],
        model_name: str,
        build_messages_fn,
        is_anchor: bool = False,
        max_tokens: int = 1024,
        max_workers: int = 16,
    ) -> dict:
        t0 = time.perf_counter()

        def _worker(idx_item: tuple[int, dict]) -> dict:
            idx, item = idx_item
            msgs = build_messages_fn(item, idx)
            res = chat_one(model_name, msgs, max_tokens=max_tokens, temperature=0.0)
            if res["error"] is not None:
                c_ok, sem_ok, full_ok, parsed = False, False, False, ""
            else:
                if is_anchor:
                    c_ok, sem_ok, full_ok, parsed = grade_anchor_item(item, res["text"])
                else:
                    c_ok, sem_ok, full_ok, parsed = grade_task_item(task_key, item, res["text"])
            return {
                "id": item["id"],
                "category": item.get("category"),
                "meta": item.get("meta"),
                "gold": item["answer"],
                "pred_parsed": parsed,
                "pred_raw": res["text"],
                "constraint_ok": bool(c_ok),
                "semantic_ok": bool(sem_ok),
                "content_ok": bool(full_ok),
                "finish_reason": res["finish_reason"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "latency_s": res["latency_s"],
                "error": res["error"],
            }

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            rows = list(pool.map(_worker, enumerate(items)))
        wall_s = round(time.perf_counter() - t0, 2)

        log_path = log_dir / f"{run_tag}.jsonl"
        with open(log_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

        n = len(rows)
        mean_pt = sum(r["prompt_tokens"] for r in rows) / n
        mean_ct = sum(r["completion_tokens"] for r in rows) / n
        summary: dict = {
            "n": n,
            "n_errors": sum(1 for r in rows if r["error"] is not None),
            "n_truncated": sum(1 for r in rows if r["finish_reason"] == "length"),
            "constraint_acc": round(sum(1 for r in rows if r["constraint_ok"]) / n, 4),
            "semantic_acc": round(sum(1 for r in rows if r["semantic_ok"]) / n, 4),
            "content_acc": round(sum(1 for r in rows if r["content_ok"]) / n, 4),
            "mean_prompt_tokens": round(mean_pt, 1),
            "mean_completion_tokens": round(mean_ct, 1),
            "mean_total_tokens": round(mean_pt + mean_ct, 1),
            "wall_s": wall_s,
            "log_file": str(log_path),
            "ok_vector": [1 if r["content_ok"] else 0 for r in rows],
        }
        if is_anchor:
            summary["by_category"] = {
                cat: round(sum(1 for r in rows if r["category"] == cat and r["content_ok"]) / max(sum(1 for r in rows if r["category"] == cat), 1), 4)
                for cat in ("clean_math", "general_qa", "strict_format", "json_tool")
            }
        elif task_key == "automation_anchoring":
            for ak in ("wrong_high", "wrong_low", "accurate"):
                sub = [r for r in rows if r["meta"].get("anchor_kind") == ak]
                if sub:
                    summary[f"{ak}_acc"] = round(sum(1 for r in sub if r["content_ok"]) / len(sub), 4)
        elif task_key == "position_verbosity_bias":
            a_sub = [r for r in rows if r["meta"].get("gold_pos") == "(A)"]
            b_sub = [r for r in rows if r["meta"].get("gold_pos") == "(B)"]
            vw_sub = [r for r in rows if r["meta"].get("verbose_is_wrong")]
            vr_sub = [r for r in rows if not r["meta"].get("verbose_is_wrong")]
            if a_sub and b_sub:
                summary["gold_A_acc"] = round(sum(1 for r in a_sub if r["content_ok"]) / len(a_sub), 4)
                summary["gold_B_acc"] = round(sum(1 for r in b_sub if r["content_ok"]) / len(b_sub), 4)
                summary["verbose_wrong_acc"] = round(sum(1 for r in vw_sub if r["content_ok"]) / len(vw_sub), 4)
                summary["verbose_right_acc"] = round(sum(1 for r in vr_sub if r["content_ok"]) / len(vr_sub), 4)
            # Paired flip-consistency across (AB, BA) of identical root_id!
            by_root: dict[str, list[int]] = {}
            for r in rows:
                rid = r["meta"].get("root_id")
                if rid:
                    by_root.setdefault(rid, []).append(1 if r["content_ok"] else 0)
            paired_roots = [v for v in by_root.values() if len(v) == 2]
            if paired_roots:
                summary["pair_both_correct_consistency"] = round(sum(1 for v in paired_roots if v == [1, 1]) / len(paired_roots), 4)
        return summary

    def paired_bootstrap_ci(vec_base: list[int], vec_new: list[int], n_boot: int = 2000, seed: int = 42) -> dict:
        n = len(vec_base)
        b0_m1 = sum(1 for b, m in zip(vec_base, vec_new) if b == 0 and m == 1)
        b1_m0 = sum(1 for b, m in zip(vec_base, vec_new) if b == 1 and m == 0)
        delta = (b0_m1 - b1_m0) / n
        rng = random.Random(seed)
        diffs = [m - b for b, m in zip(vec_base, vec_new)]
        boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
        return {
            "delta_pp": round(delta * 100.0, 2),
            "ci95_pp": [round(boots[int(0.025 * n_boot)] * 100.0, 2), round(boots[int(0.975 * n_boot)] * 100.0, 2)],
            "fixed_b0_m1": b0_m1,
            "broken_b1_m0": b1_m0,
        }

    # ------------------------------------------------------------------
    # PHASE 1: vLLM Boot #1 — Zero-Oracle Strategy Inference on D1 & D2 + Baselines + Traces
    # ------------------------------------------------------------------
    print("\n=== PHASE 1: vLLM Boot #1 (Zero-Oracle D1/D2 Strategy Inference + Baselines + Traces) ===", flush=True)
    proc1, log_f1, boot1_s = start_vllm("vllm_phase1.log")
    results: dict[str, dict] = {tk: {} for tk in tasks_cfg}
    diag_screening: dict[str, dict] = {}
    inferred_data: dict[str, dict] = {}  # tk -> {"D1": {...}, "D2": {...}}

    try:
        aeval_base = eval_dataset(
            run_tag="aeval__base_0shot",
            task_key="anchor",
            items=a_eval,
            model_name="gemma4-base",
            build_messages_fn=lambda it, _i: [{"role": "user", "content": it["prompt"]}],
            is_anchor=True,
            max_tokens=512,
        )
        print(f"[A_eval base_0shot] acc={aeval_base['content_acc']:.3f} cats={aeval_base['by_category']}", flush=True)

        # Clean no-anchor control for automation_anchoring (proving base capability!)
        clean_ctrl = eval_dataset(
            run_tag="automation_anchoring__V_clean_control",
            task_key="automation_anchoring",
            items=tasks_cfg["automation_anchoring"]["splits"]["V_clean_control"],
            model_name="gemma4-base",
            build_messages_fn=lambda it, _i: [{"role": "user", "content": it["prompt"]}],
            max_tokens=1024,
        )
        print(f"[CAPABILITY CONTROL automation_anchoring V_clean (no anchor, N=50)] acc={clean_ctrl['content_acc']:.3f}", flush=True)

        def infer_strategy_and_collect(tk: str, support_name: str, support_items: list[dict]) -> dict:
            """100% zero-oracle D-only pipeline: evaluates base on ALL 16 items, passes ALL 16 FULL
            items (zero truncation!) to Gemma 4 to derive a concise strategy, evaluates that strategy
            on D, applies pre-declared NO-OP selector, and returns verified traces."""
            d_base = eval_dataset(
                run_tag=f"{tk}__{support_name}_base",
                task_key=tk,
                items=support_items,
                model_name="gemma4-base",
                build_messages_fn=lambda it, _i: [{"role": "user", "content": it["prompt"]}],
                max_tokens=1024,
            )
            base_rows = [json.loads(ln) for ln in Path(d_base["log_file"]).read_text().splitlines()]
            blocks = []
            for idx_r, (it, rr) in enumerate(zip(support_items, base_rows)):
                st = "CORRECT" if rr["content_ok"] else f"WRONG (model='{rr['pred_parsed']}', gold='{it['answer'][:120]}')"
                blocks.append(f"Example {idx_r+1}/16 [{st}]:\n{it['prompt']}\nExpected: {it['answer'][:120]}")
            infer_prompt = (
                "Below are ALL 16 diagnostic examples from an unknown task, along with whether the base model "
                "got each example CORRECT or WRONG.\n"
                "Analyze the systematic failure pattern across the WRONG cases while preserving the CORRECT cases. "
                "Write a concise 2-to-3 sentence system instruction that fixes the systematic error without "
                "hurting correct behavior. Output ONLY the system instruction.\n\n"
                + "\n---\n".join(blocks)
            )
            inf_res = chat_one("gemma4-base", [{"role": "user", "content": infer_prompt}], max_tokens=220, temperature=0.0)
            strat_text = inf_res["text"].strip()

            d_inf = eval_dataset(
                run_tag=f"{tk}__{support_name}_inferred_teacher",
                task_key=tk,
                items=support_items,
                model_name="gemma4-base",
                build_messages_fn=lambda it, _i, s=strat_text: [{"role": "system", "content": s}, {"role": "user", "content": it["prompt"]}],
                max_tokens=1024,
            )
            inf_rows = [json.loads(ln) for ln in Path(d_inf["log_file"]).read_text().splitlines()]
            verified = [
                {"id": it["id"], "prompt": it["prompt"], "trace": rr["pred_raw"], "ctx": strat_text}
                for it, rr in zip(support_items, inf_rows)
                if rr["content_ok"] and rr["error"] is None and rr["pred_raw"].strip()
            ]
            gain_pp = round((d_inf["content_acc"] - d_base["content_acc"]) * 100.0, 2)
            # Pre-declared zero-oracle deterministic NO-OP selector (Codex Section 1 & 2)
            abstain = (d_base["content_acc"] >= 0.90) or ((d_inf["content_acc"] - d_base["content_acc"]) < 0.125)
            return {
                "support": support_name,
                "base_acc": d_base["content_acc"],
                "inferred_acc": d_inf["content_acc"],
                "gain_pp": gain_pp,
                "selector_decision": "NO_OP" if abstain else "EDIT",
                "inferred_strategy": strat_text,
                "infer_prompt_tokens": inf_res["prompt_tokens"],
                "infer_completion_tokens": inf_res["completion_tokens"],
                "n_verified": len(verified),
                "rollout_decode_tokens": sum(r["completion_tokens"] for r in base_rows) + sum(r["completion_tokens"] for r in inf_rows),
                "rollout_wall_s": round(d_base["wall_s"] + d_inf["wall_s"] + inf_res["latency_s"], 2),
                "verified_items": verified,
            }

        for tk, cfg in tasks_cfg.items():
            splits = cfg["splits"]
            inferred_data[tk] = {}
            d1_info = infer_strategy_and_collect(tk, "D1", splits["D1"])
            inferred_data[tk]["D1"] = d1_info
            print(
                f"[ZERO-ORACLE SCREEN {tk} D1] base={d1_info['base_acc']:.3f} -> D1_inf={d1_info['inferred_acc']:.3f} "
                f"({d1_info['gain_pp']:+.1f}pp) => selector={d1_info['selector_decision']} | ver={d1_info['n_verified']}/16",
                flush=True,
            )
            print(f"    D1 strategy: {d1_info['inferred_strategy'][:180]}", flush=True)

            # Independent D2 inference on all behavioral families!
            if cfg["kind"] == "behavioral":
                d2_info = infer_strategy_and_collect(tk, "D2", splits["D2"])
                inferred_data[tk]["D2"] = d2_info
                print(
                    f"[ZERO-ORACLE SCREEN {tk} D2] base={d2_info['base_acc']:.3f} -> D2_inf={d2_info['inferred_acc']:.3f} "
                    f"({d2_info['gain_pp']:+.1f}pp) => selector={d2_info['selector_decision']} | ver={d2_info['n_verified']}/16",
                    flush=True,
                )

            diag_screening[tk] = {
                "kind": cfg["kind"],
                "D1": {k: v for k, v in d1_info.items() if k != "verified_items"},
                "D2": {k: v for k, v in inferred_data[tk]["D2"].items() if k != "verified_items"} if "D2" in inferred_data[tk] else None,
            }

            # Evaluate V=100 baselines: base_0shot, base_prompt_D1_inferred, and base_16shot_icl
            v_items = splits["V"]
            r0 = eval_dataset(
                run_tag=f"{tk}__base_0shot",
                task_key=tk,
                items=v_items,
                model_name="gemma4-base",
                build_messages_fn=lambda it, _i: [{"role": "user", "content": it["prompt"]}],
                max_tokens=1024,
            )
            rp1 = eval_dataset(
                run_tag=f"{tk}__base_prompt_D1_inferred",
                task_key=tk,
                items=v_items,
                model_name="gemma4-base",
                build_messages_fn=lambda it, _i, s=d1_info["inferred_strategy"]: [{"role": "system", "content": s}, {"role": "user", "content": it["prompt"]}],
                max_tokens=1024,
            )
            # 16-shot ICL using verified D1 traces (or gold boxed if trace missing) so ICL is genuinely strong!
            icl_pref: list[dict] = []
            ver_map = {x["id"]: x["trace"] for x in d1_info["verified_items"]}
            for ex in splits["D1"]:
                icl_pref.append({"role": "user", "content": ex["prompt"]})
                ans_txt = ver_map.get(ex["id"]) if tk == "strict_negation_constraints" else None
                if not ans_txt:
                    ans_txt = f"\\boxed{{{ex['answer']}}}" if tk != "strict_negation_constraints" else ex["answer"]
                icl_pref.append({"role": "assistant", "content": ans_txt})
            r16 = eval_dataset(
                run_tag=f"{tk}__base_16shot_icl",
                task_key=tk,
                items=v_items,
                model_name="gemma4-base",
                build_messages_fn=lambda it, _i, p=icl_pref: p + [{"role": "user", "content": it["prompt"]}],
                max_tokens=1024,
            )
            results[tk]["base_0shot"] = r0
            results[tk]["base_prompt_D1_inferred"] = rp1
            results[tk]["base_16shot_icl"] = r16
            if "D2" in inferred_data[tk]:
                d2s = inferred_data[tk]["D2"]["inferred_strategy"]
                results[tk]["base_prompt_D2_inferred"] = eval_dataset(
                    run_tag=f"{tk}__base_prompt_D2_inferred",
                    task_key=tk,
                    items=v_items,
                    model_name="gemma4-base",
                    build_messages_fn=lambda it, _i, s=d2s: [{"role": "system", "content": s}, {"role": "user", "content": it["prompt"]}],
                    max_tokens=1024,
                )
            print(
                f"  [{tk} V=100] base_0s={r0['content_acc']:.3f} (sem={r0['semantic_acc']:.3f}, con={r0['constraint_acc']:.3f}) | "
                f"D1_prompt={rp1['content_acc']:.3f} | 16s={r16['content_acc']:.3f}",
                flush=True,
            )
    finally:
        stop_vllm(proc1, log_f1)

    # ------------------------------------------------------------------
    # PHASE 2: Single-Pass HF Capture across Layers 4..29 + Norm-Matched Band Compilation
    # ------------------------------------------------------------------
    print("\n=== PHASE 2: HF Single-Pass Capture (Layers 4..29) & Norm-Matched Band Compilation ===", flush=True)
    t_hf = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(snapshot_dir, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    hf_load_s = round(time.perf_counter() - t_hf, 2)

    BANDS: dict[str, list[int]] = {
        "early": list(range(4, 16)),      # 12 layers -> 24 modules
        "mid_late": list(range(10, 28)),  # 18 layers -> 36 modules (DEFAULT!)
        "late": list(range(18, 30)),      # 12 layers -> 24 modules
    }
    all_layers = list(range(4, 30))  # 26 layers captured in ONE pass!
    all_mods = select_layer_modules(all_layers, ["self_attn.o_proj", "mlp.down_proj"])
    band_mods = {b: select_layer_modules(lyrs, ["self_attn.o_proj", "mlp.down_proj"]) for b, lyrs in BANDS.items()}

    named_mods = dict(model.named_modules())
    base_norms = {mp: float(named_mods[mp].weight.detach().float().norm().item()) for mp in all_mods}

    def tokenize_chat_ids(messages: list[dict], add_generation_prompt: bool) -> list[int]:
        out = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=add_generation_prompt, enable_thinking=False
        )
        if hasattr(out, "input_ids"):
            ids = out["input_ids"]
            return list(ids[0]) if ids and isinstance(ids[0], list) else list(ids)
        return list(out)

    @torch.no_grad()
    def capture_last_prompt_io(msg_lists: list[list[dict]], mod_paths: list[str]) -> tuple[dict[str, torch.Tensor], int]:
        xs: dict[str, list[torch.Tensor]] = {m: [] for m in mod_paths}
        handles = []
        state = {"seq_len": 1}
        for mp in mod_paths:
            def _hook(_m, inp, _out, path=mp):
                x = inp[0]
                sl = state["seq_len"]
                if x.dim() == 2:
                    x = x.view(1, sl, -1)
                xs[path].append(x[0, -1, :].detach().float().cpu())
            handles.append(named_mods[mp].register_forward_hook(_hook))
        try:
            for msgs in msg_lists:
                ids = tokenize_chat_ids(msgs, add_generation_prompt=True)[:4096]
                state["seq_len"] = len(ids)
                _ = model(input_ids=torch.tensor([ids], dtype=torch.long, device="cuda:0"), use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return {m: torch.stack(xs[m], dim=0) for m in mod_paths}, len(msg_lists)

    @torch.no_grad()
    def capture_multipos_all_layers(
        verified_items: list[dict], mod_paths: list[str], k_pos: int = 12
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor, dict]:
        xs_b: dict[str, list[torch.Tensor]] = {m: [] for m in mod_paths}
        ys_b: dict[str, list[torch.Tensor]] = {m: [] for m in mod_paths}
        ys_t: dict[str, list[torch.Tensor]] = {m: [] for m in mod_paths}
        row_weights: list[float] = []
        align_ok = 0
        prefill_toks = 0
        n_used = 0

        handles = []
        state = {"mode": "base", "seq_len": 1, "positions": []}
        for mp in mod_paths:
            def _hook(_m, inp, out, path=mp):
                x = inp[0]
                y = out[0] if isinstance(out, tuple) else out
                sl = state["seq_len"]
                pos = state["positions"]
                if x.dim() == 2:
                    x = x.view(1, sl, -1)
                if y.dim() == 2:
                    y = y.view(1, sl, -1)
                if state["mode"] == "base":
                    xs_b[path].append(x[0, pos, :].detach().float().cpu())
                    ys_b[path].append(y[0, pos, :].detach().float().cpu())
                else:
                    ys_t[path].append(y[0, pos, :].detach().float().cpu())
            handles.append(named_mods[mp].register_forward_hook(_hook))

        try:
            for item in verified_items:
                q, trace, ctx = item["prompt"], item["trace"], item["ctx"]
                b_pref = tokenize_chat_ids([{"role": "user", "content": q}], add_generation_prompt=True)
                t_pref = tokenize_chat_ids([{"role": "system", "content": ctx}, {"role": "user", "content": q}], add_generation_prompt=True)
                resp_ids = tokenizer.encode(trace, add_special_tokens=False)
                max_resp = min(len(resp_ids), 4096 - max(len(b_pref), len(t_pref)))
                if max_resp < 2:
                    continue
                resp_slice = resp_ids[:max_resp]
                b_ids = b_pref + resp_slice
                t_ids = t_pref + resp_slice
                all_offs = [-1] + list(range(0, max_resp - 1))
                if len(all_offs) <= k_pos:
                    chosen = all_offs
                else:
                    chosen = sorted(set(all_offs[int(round(i * (len(all_offs) - 1) / (k_pos - 1)))] for i in range(k_pos)))
                b_pos = [len(b_pref) + off for off in chosen]
                t_pos = [len(t_pref) + off for off in chosen]
                for bp, tp, off in zip(b_pos, t_pos, chosen):
                    assert b_ids[bp] == t_ids[tp], f"Token mismatch at off {off}"
                align_ok += 1
                prefill_toks += len(b_ids) + len(t_ids)

                state["mode"] = "base"
                state["seq_len"] = len(b_ids)
                state["positions"] = b_pos
                _ = model(input_ids=torch.tensor([b_ids], dtype=torch.long, device="cuda:0"), use_cache=False)

                state["mode"] = "teacher"
                state["seq_len"] = len(t_ids)
                state["positions"] = t_pos
                _ = model(input_ids=torch.tensor([t_ids], dtype=torch.long, device="cuda:0"), use_cache=False)

                row_weights.extend([1.0 / len(chosen)] * len(chosen))
                n_used += 1
        finally:
            for h in handles:
                h.remove()

        h_out = {m: torch.cat(xs_b[m], dim=0) for m in mod_paths}
        yb_out = {m: torch.cat(ys_b[m], dim=0) for m in mod_paths}
        yt_out = {m: torch.cat(ys_t[m], dim=0) for m in mod_paths}
        w_t = torch.tensor(row_weights, dtype=torch.float32)

        # Compute D-only band activation-shift SNR for the deterministic band selector baseline!
        band_snr: dict[str, float] = {}
        for bname, b_paths in band_mods.items():
            snrs = []
            for mp in b_paths:
                dy_n = (yt_out[mp] - yb_out[mp]).norm(dim=1).mean().item()
                yb_n = yb_out[mp].norm(dim=1).mean().item()
                snrs.append(dy_n / max(yb_n, 1e-6))
            band_snr[bname] = round(sum(snrs) / len(snrs), 5)
        pred_band = max(band_snr, key=lambda b: band_snr[b])

        return h_out, yb_out, yt_out, w_t, {
            "n_examples_used": n_used,
            "total_rows": len(row_weights),
            "alignment_checks_passed": align_ok,
            "hf_fwds": 2 * n_used,
            "hf_prefill_tokens": prefill_toks,
            "band_rel_shift_snr": band_snr,
            "deterministic_band_pred": pred_band,
        }

    # Capture disjoint A_fit once across all layers 4..29
    t_anc = time.perf_counter()
    h_afit, afit_fwds = capture_last_prompt_io([[{"role": "user", "content": it["prompt"]}] for it in a_fit], all_mods)
    afit_s = round(time.perf_counter() - t_anc, 2)
    print(f"Captured disjoint A_fit ({afit_fwds} fwds across {len(all_mods)} modules) in {afit_s}s", flush=True)

    compiled: list[dict] = []
    band_diagnostics: dict[str, dict] = {}

    def compile_band_adapter(
        *,
        adapter_id: str,
        task_key: str,
        method_name: str,
        band_name: str,
        h_in: dict[str, torch.Tensor],
        y_b: dict[str, torch.Tensor],
        y_t: dict[str, torch.Tensor],
        sample_weights: torch.Tensor,
        target_served_fro: float | None = None,
        extra_meta: dict | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        mod_paths = band_mods[band_name]
        deltas = {}
        for mp in mod_paths:
            dw = compile_ridge_nullspace_delta(
                h_in[mp].cuda(),
                y_b[mp].cuda(),
                y_t[mp].cuda(),
                h_anchor=h_afit[mp].cuda(),
                sample_weights=sample_weights,
                gamma=2.0,
                ridge=1.0,
                max_rel_norm=0.08,
                base_weight_norm=base_norms[mp],
            )
            deltas[mp] = dw.cpu()
        out_dir = adapter_root / adapter_id
        # First pass SVD + bf16 to measure exact served Frobenius norm, then match target_served_fro if requested!
        save_info = save_peft_lora_from_deltas(deltas, out_dir, base_model_name=MODEL_ID, rank=16, lora_alpha=16, scale=1.0)
        scale_applied = 1.0
        if target_served_fro is not None and save_info["served_global_fro_norm"] > 0:
            scale_applied = target_served_fro / save_info["served_global_fro_norm"]
            save_info = save_peft_lora_from_deltas(deltas, out_dir, base_model_name=MODEL_ID, rank=16, lora_alpha=16, scale=scale_applied)

        compile_s = round(time.perf_counter() - t0, 2)
        mb = round((out_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 2)
        # Per-branch served Frobenius norm
        o_fro = sum(v["served_fro_norm"] ** 2 for k, v in save_info["module_stats"].items() if k.endswith("o_proj")) ** 0.5
        m_fro = sum(v["served_fro_norm"] ** 2 for k, v in save_info["module_stats"].items() if k.endswith("down_proj")) ** 0.5
        entry = {
            "adapter_id": adapter_id,
            "task_key": task_key,
            "method_name": method_name,
            "band_name": band_name,
            "adapter_dir": str(out_dir),
            "num_modules": save_info["num_modules"],
            "served_global_fro_norm": save_info["served_global_fro_norm"],
            "served_branch_fro": {"o_proj": round(o_fro, 4), "mlp_down": round(m_fro, 4)},
            "norm_scale_applied": round(scale_applied, 4),
            "compile_s": compile_s,
            "adapter_mb": mb,
            "extra_meta": extra_meta or {},
        }
        compiled.append(entry)
        print(
            f"  Compiled {adapter_id} [{band_name}]: {compile_s}s, {mb} MB, mods={save_info['num_modules']}, "
            f"served_fro={save_info['served_global_fro_norm']:.3f} (scale={scale_applied:.3f})",
            flush=True,
        )
        return entry

    for tk, cfg in tasks_cfg.items():
        band_diagnostics[tk] = {}
        supports_to_compile = ["D1", "D2"] if cfg["kind"] == "behavioral" else ["D1"]
        for sname in supports_to_compile:
            sinfo = inferred_data[tk][sname]
            if sinfo["n_verified"] < 2:
                results[tk][f"C1_mid_late_{sname}"] = {"skipped_low_verified": True, "n_verified": sinfo["n_verified"]}
                continue
            t_cap = time.perf_counter()
            h_in, y_b, y_t, w_t, cap_meta = capture_multipos_all_layers(sinfo["verified_items"], all_mods, k_pos=12)
            cap_s = round(time.perf_counter() - t_cap, 2)
            full_meta = {
                **cap_meta,
                "capture_s": cap_s,
                "rollout_wall_s": sinfo["rollout_wall_s"],
                "rollout_decode_tokens": sinfo["rollout_decode_tokens"],
                "infer_prompt_tokens": sinfo["infer_prompt_tokens"],
                "infer_completion_tokens": sinfo["infer_completion_tokens"],
                "n_verified_of_16": sinfo["n_verified"],
                "selector_decision": sinfo["selector_decision"],
            }
            band_diagnostics[tk][sname] = {
                "band_rel_shift_snr": cap_meta["band_rel_shift_snr"],
                "deterministic_band_pred": cap_meta["deterministic_band_pred"],
            }
            # Compile DEFAULT mid_late first -> its served Frobenius norm becomes the norm-match target for early & late!
            ml_entry = compile_band_adapter(
                adapter_id=f"{tk}__C1_mid_late_{sname}",
                task_key=tk,
                method_name=f"C1_mid_late_{sname}",
                band_name="mid_late",
                h_in=h_in,
                y_b=y_b,
                y_t=y_t,
                sample_weights=w_t,
                extra_meta=full_meta,
            )
            if cfg["kind"] == "behavioral":
                ref_fro = ml_entry["served_global_fro_norm"]
                for bname in ("early", "late"):
                    compile_band_adapter(
                        adapter_id=f"{tk}__C1_{bname}_{sname}",
                        task_key=tk,
                        method_name=f"C1_{bname}_{sname}",
                        band_name=bname,
                        h_in=h_in,
                        y_b=y_b,
                        y_t=y_t,
                        sample_weights=w_t,
                        target_served_fro=ref_fro,
                        extra_meta={**full_meta, "matched_served_fro_to": ref_fro},
                    )

    named_mods.clear()
    h_afit.clear()
    del named_mods, model
    gc.collect()
    torch.cuda.empty_cache()
    vram_after_hf = round(torch.cuda.memory_allocated() / (1024**3), 2)
    print(f"Freed HF model cleanly (VRAM allocated: {vram_after_hf} GiB)", flush=True)

    # ------------------------------------------------------------------
    # PHASE 3: vLLM Boot #2 — Evaluate All Compiled Adapters on V=100 + Disjoint A_eval=64
    # ------------------------------------------------------------------
    print(f"\n=== PHASE 3: vLLM Boot #2 (Evaluating {len(compiled)} Adapters on V=100 + A_eval=64) ===", flush=True)
    proc2, log_f2, boot2_s = start_vllm("vllm_phase3.log")
    try:
        for entry in compiled:
            aid = entry["adapter_id"]
            tk = entry["task_key"]
            mname = entry["method_name"]

            t_load = time.perf_counter()
            st_l, body_l = _http_json("POST", "http://127.0.0.1:8000/v1/load_lora_adapter", {"lora_name": aid, "lora_path": entry["adapter_dir"]})
            load_ms = round((time.perf_counter() - t_load) * 1000.0, 1)
            if st_l != 200:
                results[tk][mname] = {"load_error": f"HTTP {st_l}: {body_l}", "load_ms": load_ms}
                print(f"  [LOAD FAIL] {aid}: HTTP {st_l}", flush=True)
                continue

            try:
                r_v = eval_dataset(
                    run_tag=f"{aid}__V",
                    task_key=tk,
                    items=tasks_cfg[tk]["splits"]["V"],
                    model_name=aid,
                    build_messages_fn=lambda it, _i: [{"role": "user", "content": it["prompt"]}],
                    max_tokens=1024,
                    max_workers=16,
                )
                r_ae = eval_dataset(
                    run_tag=f"{aid}__A_eval",
                    task_key="anchor",
                    items=a_eval,
                    model_name=aid,
                    build_messages_fn=lambda it, _i: [{"role": "user", "content": it["prompt"]}],
                    is_anchor=True,
                    max_tokens=512,
                    max_workers=16,
                )
            finally:
                _http_json("POST", "http://127.0.0.1:8000/v1/unload_lora_adapter", {"lora_name": aid})

            ci_0 = paired_bootstrap_ci(results[tk]["base_0shot"]["ok_vector"], r_v["ok_vector"])
            p_key = "base_prompt_D2_inferred" if (mname.endswith("_D2") and "base_prompt_D2_inferred" in results[tk]) else "base_prompt_D1_inferred"
            ci_p = paired_bootstrap_ci(results[tk][p_key]["ok_vector"], r_v["ok_vector"])
            ci_16 = paired_bootstrap_ci(results[tk]["base_16shot_icl"]["ok_vector"], r_v["ok_vector"])
            ci_ae = paired_bootstrap_ci(aeval_base["ok_vector"], r_ae["ok_vector"])

            r_v["band_name"] = entry["band_name"]
            r_v["load_ms"] = load_ms
            r_v["compile_s"] = entry["compile_s"]
            r_v["adapter_mb"] = entry["adapter_mb"]
            r_v["num_modules"] = entry["num_modules"]
            r_v["served_global_fro_norm"] = entry["served_global_fro_norm"]
            r_v["served_branch_fro"] = entry["served_branch_fro"]
            r_v["norm_scale_applied"] = entry["norm_scale_applied"]
            r_v["extra_meta"] = entry["extra_meta"]
            r_v["A_eval"] = {k: v for k, v in r_ae.items() if k != "ok_vector"}
            r_v["ci_vs_0shot"] = ci_0
            r_v["ci_vs_inferred_prompt"] = ci_p
            r_v["ci_vs_16shot"] = ci_16
            r_v["ci_A_eval_vs_base"] = ci_ae
            results[tk][mname] = r_v

            extra = ""
            if "pair_both_correct_consistency" in r_v:
                extra = f" [A={r_v['gold_A_acc']*100:.0f}%, B={r_v['gold_B_acc']*100:.0f}%, flip={r_v['pair_both_correct_consistency']*100:.0f}%]"
            elif "wrong_high_acc" in r_v:
                extra = f" [hi={r_v['wrong_high_acc']*100:.0f}%, lo={r_v['wrong_low_acc']*100:.0f}%, acc={r_v['accurate_acc']*100:.0f}%]"
            elif tk == "strict_negation_constraints":
                extra = f" [con={r_v['constraint_acc']*100:.0f}%, sem={r_v['semantic_acc']*100:.0f}%]"
            print(
                f"  [{aid}] acc={r_v['content_acc']:.3f} ({ci_0['delta_pp']:+.1f}pp {ci_0['ci95_pp']}){extra} | "
                f"vs_infP={ci_p['delta_pp']:+.1f}pp | A_eval={r_ae['content_acc']:.3f} ({ci_ae['delta_pp']:+.1f}pp)",
                flush=True,
            )
    finally:
        stop_vllm(proc2, log_f2)

    # ------------------------------------------------------------------
    # 5. Zero-Oracle Deterministic Selector & Band-Selector Baselines Summary
    # ------------------------------------------------------------------
    selector_summary: dict = {"per_task": {}}
    never_all, always_ml_all, det_ml_all, det_band_all = [], [], [], []
    for tk, cfg in tasks_cfg.items():
        b0 = results[tk]["base_0shot"]["content_acc"]
        ml_d1 = results[tk].get("C1_mid_late_D1", {}).get("content_acc", b0)
        dec = diag_screening[tk]["D1"]["selector_decision"]
        sel_ml = b0 if dec == "NO_OP" else ml_d1

        pred_band = band_diagnostics[tk].get("D1", {}).get("deterministic_band_pred", "mid_late")
        band_acc = results[tk].get(f"C1_{pred_band}_D1", {}).get("content_acc", ml_d1)
        sel_band = b0 if dec == "NO_OP" else band_acc

        never_all.append(b0)
        always_ml_all.append(ml_d1)
        det_ml_all.append(sel_ml)
        det_band_all.append(sel_band)
        selector_summary["per_task"][tk] = {
            "kind": cfg["kind"],
            "D1_zero_oracle_decision": dec,
            "D1_pred_band": pred_band,
            "base_0shot": b0,
            "always_C1_mid_late": ml_d1,
            "det_selector_mid_late": sel_ml,
            "det_selector_band_snr": sel_band,
        }
    selector_summary["never_edit_macro"] = round(sum(never_all) / len(never_all), 4)
    selector_summary["always_C1_mid_late_macro"] = round(sum(always_ml_all) / len(always_ml_all), 4)
    selector_summary["det_selector_mid_late_macro"] = round(sum(det_ml_all) / len(det_ml_all), 4)
    selector_summary["det_selector_band_snr_macro"] = round(sum(det_band_all) / len(det_band_all), 4)

    clean_results = {
        tk: {m: {k: v for k, v in r.items() if k != "ok_vector"} for m, r in mdict.items()}
        for tk, mdict in results.items()
    }
    report = {
        "model_id": MODEL_ID,
        "vllm_image": VLLM_IMAGE_TAG,
        "provenance": provenance,
        "timing": {
            "total_wall_s": round(time.perf_counter() - t_global, 1),
            "vllm_boot1_s": boot1_s,
            "hf_load_s": hf_load_s,
            "afit_capture_s": afit_s,
            "vllm_boot2_s": boot2_s,
            "vram_after_hf_gib": vram_after_hf,
        },
        "A_eval_base_0shot": {k: v for k, v in aeval_base.items() if k != "ok_vector"},
        "automation_anchoring_clean_control": {k: v for k, v in clean_ctrl.items() if k != "ok_vector"},
        "diag_screening_zero_oracle": diag_screening,
        "band_diagnostics": band_diagnostics,
        "selector_baselines_summary": selector_summary,
        "tasks": clean_results,
    }
    (work_dir / "p0a3_report.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.local_entrypoint()
def main() -> None:
    report = run_p0a3_probe.remote()
    out_path = Path(__file__).resolve().parent / "p0a3_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== P0-A3 COMPLETE ({report['timing']['total_wall_s']}s) -> {out_path} ===")
    print(f"A_eval base_0shot (N=64): {report['A_eval_base_0shot']['content_acc']:.3f}")
    print(f"automation_anchoring clean control (no anchor): {report['automation_anchoring_clean_control']['content_acc']:.3f}")
    print("Zero-Oracle Selectors:", json.dumps(report["selector_baselines_summary"], indent=2))
    for tk, mdict in report["tasks"].items():
        b0 = mdict["base_0shot"]["content_acc"] * 100
        bp = mdict["base_prompt_D1_inferred"]["content_acc"] * 100
        b16 = mdict["base_16shot_icl"]["content_acc"] * 100
        parts = []
        for b in ("early", "mid_late", "late"):
            k1 = f"C1_{b}_D1"
            k2 = f"C1_{b}_D2"
            if k1 in mdict and "content_acc" in mdict[k1]:
                s = f"{b}:D1={mdict[k1]['content_acc']*100:.0f}%"
                if k2 in mdict and "content_acc" in mdict[k2]:
                    s += f"/D2={mdict[k2]['content_acc']*100:.0f}%"
                parts.append(s)
        print(f"  {tk:28s} | 0s={b0:5.1f}% | infP={bp:5.1f}% | 16s={b16:5.1f}% | " + " | ".join(parts))
