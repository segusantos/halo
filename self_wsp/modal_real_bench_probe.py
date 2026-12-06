"""Real-Benchmark Diagnostic Probe on Modal (1x B200) for Gemma 4 26B-A4B.

Tests 100% REAL PUBLIC BENCHMARKS with ZERO hand-written system hints:
  - 10 BIG-Bench Hard (BBH) tasks (official suzgunmirac/BIG-Bench-Hard JSONs)
  - HuggingFaceH4/MATH-500
  - openai/gsm8k (test)
  - apple/GSM-Symbolic (p2 distractors, fallback p1/main)
  - google/IFEval (verifiable instruction constraints)

For each benchmark:
  - Uses ONLY 16 diagnostic items (4 raw few-shot pairs + 12 contrast targets, NO human hints)
  - Evaluates Base 0-shot, Base 4-shot, Ridge (o_proj + dense mlp), and MoE-Native (router + o_proj + dense mlp)
    on up to 100 unseen test items per benchmark.

Run from repo root:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_real_bench_probe.py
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

BBH_TASKS = [
    "tracking_shuffled_objects_five_objects",
    "logical_deduction_five_objects",
    "web_of_lies",
    "navigate",
    "boolean_expressions",
    "multistep_arithmetic_two",
    "date_understanding",
    "dyck_languages",
    "causal_judgement",
    "temporal_sequences",
]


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


app = modal.App("self-wsp-real-bench-probe")

probe_image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' datasets",
    )
    .env(
        {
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
def run_real_bench_probe() -> dict:
    import gc
    import math
    import random
    import re
    import subprocess
    import sys
    import time
    import urllib.error
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    sys.path.insert(0, "/root")

    import torch
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from self_wsp.primitives.analytical_lora import (
        compile_ridge_nullspace_delta,
        save_peft_lora_from_deltas,
    )

    root = Path("/mnt/halo")
    work_dir = root / "real_bench_probe"
    adapters_dir = work_dir / "adapters"
    bbh_cache_dir = work_dir / "bbh_cache"
    for d in (root / "vllm_cache", root / "triton_cache", work_dir, adapters_dir, bbh_cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    snapshot_dir = Path(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))

    # ------------------------------------------------------------------
    # 1. Load REAL public benchmarks (16 diag + up to 100 eval each)
    # ------------------------------------------------------------------
    rng = random.Random(2026)
    benchmarks: dict[str, dict] = {}

    def _fetch_bbh(task_name: str) -> list[dict]:
        local_p = bbh_cache_dir / f"{task_name}.json"
        if not local_p.is_file():
            url = f"https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/bbh/{task_name}.json"
            urllib.request.urlretrieve(url, str(local_p))
        data = json.loads(local_p.read_text())["examples"]
        rows = []
        for idx, ex in enumerate(data):
            rows.append(
                {
                    "id": f"bbh_{task_name}_{idx}",
                    "prompt": f"{ex['input']}\n\nGive the final exact answer inside \\boxed{{}}.",
                    "answer": str(ex["target"]).strip(),
                    "kind": "bbh",
                }
            )
        rng_t = random.Random(hash(task_name) & 0xFFFFFFFF)
        rng_t.shuffle(rows)
        return rows

    for tname in BBH_TASKS:
        try:
            rows = _fetch_bbh(tname)
            benchmarks[f"bbh:{tname}"] = {"diag": rows[:16], "eval": rows[16:116], "kind": "bbh"}
            print(f"Loaded bbh:{tname} ({len(rows)} rows)", flush=True)
        except Exception as exc:
            print(f"SKIP bbh:{tname}: {exc}", flush=True)

    # MATH-500
    try:
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        rows = [
            {
                "id": f"math500_{i}",
                "prompt": f"{r['problem']}\n\nPut your final answer inside \\boxed{{}}.",
                "answer": str(r["answer"]).strip(),
                "kind": "math",
            }
            for i, r in enumerate(ds)
        ]
        rng.Random(101).shuffle(rows) if hasattr(rng, "Random") else random.Random(101).shuffle(rows)
        benchmarks["hf:MATH-500"] = {"diag": rows[:16], "eval": rows[16:116], "kind": "math"}
        print(f"Loaded hf:MATH-500 ({len(rows)} rows)", flush=True)
    except Exception as exc:
        print(f"SKIP MATH-500: {exc}", flush=True)

    # GSM8K
    try:
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = []
        for i, r in enumerate(ds):
            ans = r["answer"].split("####")[-1].strip().replace(",", "")
            rows.append(
                {
                    "id": f"gsm8k_{i}",
                    "prompt": f"{r['question']}\n\nPut only the final number inside \\boxed{{}}.",
                    "answer": ans,
                    "kind": "math",
                }
            )
        random.Random(102).shuffle(rows)
        benchmarks["hf:GSM8K"] = {"diag": rows[:16], "eval": rows[16:116], "kind": "math"}
        print(f"Loaded hf:GSM8K ({len(rows)} rows)", flush=True)
    except Exception as exc:
        print(f"SKIP GSM8K: {exc}", flush=True)

    # Apple GSM-Symbolic (p2 = 2 distractor clauses, fallback p1 -> main)
    for cfg_name in ("p2", "p1", "main"):
        try:
            ds = load_dataset("apple/GSM-Symbolic", cfg_name, split="test")
            rows = []
            for i, r in enumerate(ds):
                q = r.get("question") or r.get("problem")
                a_raw = str(r.get("answer", ""))
                ans = a_raw.split("####")[-1].strip().replace(",", "")
                rows.append(
                    {
                        "id": f"gsmsym_{cfg_name}_{i}",
                        "prompt": f"{q}\n\nPut only the final number inside \\boxed{{}}.",
                        "answer": ans,
                        "kind": "math",
                    }
                )
            random.Random(103).shuffle(rows)
            benchmarks[f"hf:GSM-Symbolic-{cfg_name}"] = {"diag": rows[:16], "eval": rows[16:116], "kind": "math"}
            print(f"Loaded hf:GSM-Symbolic-{cfg_name} ({len(rows)} rows)", flush=True)
            break
        except Exception as exc:
            print(f"GSM-Symbolic {cfg_name} unavailable: {exc}", flush=True)

    # Google IFEval (verifiable instruction-following constraints)
    try:
        ds = load_dataset("google/IFEval", split="train")
        rows = [
            {
                "id": f"ifeval_{i}",
                "prompt": r["prompt"],
                "instruction_id_list": r["instruction_id_list"],
                "kwargs": r["kwargs"],
                "answer": "",
                "kind": "ifeval",
            }
            for i, r in enumerate(ds)
        ]
        random.Random(104).shuffle(rows)
        benchmarks["hf:IFEval"] = {"diag": rows[:16], "eval": rows[16:116], "kind": "ifeval"}
        print(f"Loaded hf:IFEval ({len(rows)} rows)", flush=True)
    except Exception as exc:
        print(f"SKIP IFEval: {exc}", flush=True)

    # Graders
    def _extract_boxed_nested(text: str) -> str | None:
        idx = text.rfind("\\boxed{")
        if idx == -1:
            return None
        depth = 0
        start = idx + len("\\boxed{")
        for j in range(start, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                if depth == 0:
                    return text[start:j].strip()
                depth -= 1
        return None

    def _norm_ans(s: str) -> str:
        s = s.strip().replace(",", "").replace("$", "").strip()
        if s.endswith("."):
            s = s[:-1].strip()
        return s.lower()

    def _grade_ifeval_constraint(resp: str, cid: str, kw: dict) -> bool | None:
        """Deterministic checker for core IFEval constraints; returns None if unsupported."""
        kw = {k: v for k, v in (kw or {}).items() if v is not None}
        text = resp.strip()
        words = re.findall(r"\b\w+\b", text)
        if cid == "punctuation:no_comma":
            return "," not in text
        if cid == "change_case:english_lowercase":
            return text == text.lower()
        if cid == "change_case:english_capital":
            return text == text.upper()
        if cid == "keywords:forbidden_words":
            fws = kw.get("forbidden_words", [])
            low = text.lower()
            return all(re.search(rf"\b{re.escape(w.lower())}\b", low) is None for w in fws)
        if cid == "keywords:existence":
            kws = kw.get("keywords", [])
            low = text.lower()
            return all(w.lower() in low for w in kws)
        if cid == "keywords:frequency":
            w = kw.get("keyword", "")
            n = int(kw.get("frequency", 1))
            rel = kw.get("relation", "at least")
            cnt = len(re.findall(rf"\b{re.escape(w.lower())}\b", text.lower()))
            return (cnt >= n) if rel == "at least" else (cnt < n)
        if cid == "keywords:letter_frequency":
            ch = kw.get("letter", "").lower()
            n = int(kw.get("let_frequency", 1))
            rel = kw.get("let_relation", "at least")
            cnt = text.lower().count(ch)
            return (cnt >= n) if rel == "at least" else (cnt < n)
        if cid == "length_constraints:number_words":
            n = int(kw.get("num_words", 0))
            rel = kw.get("relation", "at least")
            return (len(words) >= n) if rel == "at least" else (len(words) < n)
        if cid == "length_constraints:number_paragraphs":
            n = int(kw.get("num_paragraphs", 1))
            paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
            return len(paras) == n
        if cid == "length_constraints:number_sentences":
            n = int(kw.get("num_sentences", 1))
            rel = kw.get("relation", "at least")
            sents = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
            return (len(sents) >= n) if rel == "at least" else (len(sents) < n)
        if cid == "detectable_format:json_format":
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
            try:
                json.loads(cleaned)
                return True
            except Exception:
                return False
        if cid == "detectable_format:number_bullet_lists":
            n = int(kw.get("num_bullets", 1))
            bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+", text)
            return len(bullets) == n
        if cid == "detectable_format:number_highlighted_sections":
            n = int(kw.get("num_highlights", 1))
            hl = re.findall(r"\*[^*\n]+\*", text)
            return len(hl) >= n
        if cid == "startend:end_checker":
            end_phrase = str(kw.get("end_phrase", "")).strip()
            return text.rstrip().endswith(end_phrase)
        if cid == "startend:quotation":
            return len(text) >= 2 and text[0] == '"' and text[-1] == '"'
        if cid == "detectable_format:title":
            return bool(re.search(r"<<[^<>\n]+>>", text))
        return None

    def _grade_item(it: dict, resp: str) -> bool:
        if it["kind"] == "ifeval":
            checks = []
            for cid, kw in zip(it["instruction_id_list"], it["kwargs"]):
                res = _grade_ifeval_constraint(resp, cid, kw)
                if res is not None:
                    checks.append(res)
            return bool(checks) and all(checks)
        pred = _extract_boxed_nested(resp)
        if pred is None:
            return False
        return _norm_ans(pred) == _norm_ans(it["answer"])

    # ------------------------------------------------------------------
    # 2. Phase 1: HF PyTorch — compile 2 zero-hint Task LoRAs per benchmark
    # ------------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
    tokenizer.padding_side = "left"

    def _render_chat(messages: list[dict]) -> str:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        snapshot_dir,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    model.eval()
    print(f"HF Gemma 4 loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    named_mods = dict(model.named_modules())
    layer_prefix = "model.language_model.layers"
    edit_layers = list(range(10, 26))
    hook_suffixes = ("self_attn.o_proj", "mlp.down_proj", "router.proj")
    hook_mod_paths = [f"{layer_prefix}.{i}.{s}" for i in edit_layers for s in hook_suffixes]

    @torch.no_grad()
    def _capture_last_k_io(prompts_text: list[str], k_tokens: int = 8) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        enc = tokenizer(prompts_text, return_tensors="pt", padding=True).to("cuda:0")
        bsz, seq_len = enc["input_ids"].shape
        captured: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        handles = []

        def _make_hook(mpath: str):
            def _hook(_mod, inp, out):
                x = inp[0]
                y = out[0] if isinstance(out, tuple) else out
                if x.ndim == 2:
                    x = x.view(bsz, seq_len, -1)
                if y.ndim == 2:
                    y = y.view(bsz, seq_len, -1)
                xk = x[:, -k_tokens:, :].reshape(-1, x.shape[-1]).detach().float().cpu()
                yk = y[:, -k_tokens:, :].reshape(-1, y.shape[-1]).detach().float().cpu()
                captured[mpath] = (xk, yk)

            return _hook

        for mp in hook_mod_paths:
            handles.append(named_mods[mp].register_forward_hook(_make_hook(mp)))
        try:
            _ = model(**enc)
            torch.cuda.synchronize()
        finally:
            for h in handles:
                h.remove()
        return captured

    # General preservation anchor: 16 diverse GSM8K/general prompts from a disjoint slice
    anchor_prompts = [
        f"What is {17 + i * 7} * {11 + i} + {23 + i * 3}? Put only the final integer inside \\boxed{{}}."
        for i in range(16)
    ]
    anchor_io = _capture_last_k_io([_render_chat([{"role": "user", "content": p}]) for p in anchor_prompts], k_tokens=8)

    def _raw_fewshot_msgs(shots: list[dict], prompt: str) -> list[dict]:
        """Pure raw 4-shot from diagnostic examples — ZERO hand-written hints!"""
        msgs = []
        for ex in shots[:4]:
            msgs.append({"role": "user", "content": ex["prompt"]})
            ans_str = f"\\boxed{{{ex['answer']}}}" if ex["answer"] else "Understood. I will follow every constraint exactly."
            msgs.append({"role": "assistant", "content": ans_str})
        msgs.append({"role": "user", "content": prompt})
        return msgs

    compiled_adapters: list[dict] = []
    t_comp = time.perf_counter()
    for bname, bdata in benchmarks.items():
        if bdata["kind"] == "ifeval":
            # IFEval has no ground-truth reference response string for raw 4-shot; measure baseline only here
            continue
        shots = bdata["diag"][:4]
        targets = bdata["diag"][4:]
        base_texts = [_render_chat([{"role": "user", "content": it["prompt"]}]) for it in targets]
        ctx_texts = [_render_chat(_raw_fewshot_msgs(shots, it["prompt"])) for it in targets]

        base_io = _capture_last_k_io(base_texts, k_tokens=8)
        ctx_io = _capture_last_k_io(ctx_texts, k_tokens=8)

        safe_b = bname.replace(":", "_").replace("/", "_")
        for variant, suffixes, scale_mult in (
            ("ridge_o_mlp", ("self_attn.o_proj", "mlp.down_proj"), 0.35),
            ("moe_router_o_mlp", ("self_attn.o_proj", "mlp.down_proj", "router.proj"), 0.40),
        ):
            deltas = {}
            for i in edit_layers:
                for suf in suffixes:
                    mp = f"{layer_prefix}.{i}.{suf}"
                    hin, yb = base_io[mp]
                    _, yc = ctx_io[mp]
                    hanc = anchor_io[mp][0]
                    wnorm = named_mods[mp].weight.float().norm().item()
                    dw = compile_ridge_nullspace_delta(
                        hin.cuda(),
                        yb.cuda(),
                        yc.cuda(),
                        h_anchor=hanc.cuda(),
                        gamma=2.0,
                        ridge=1.0,
                        max_rel_norm=0.08,
                        base_weight_norm=wnorm,
                    )
                    deltas[mp] = dw.cpu()
            aname = f"{safe_b}__{variant}"
            meta = save_peft_lora_from_deltas(
                deltas,
                adapters_dir / aname,
                base_model_name=MODEL_ID,
                rank=16,
                scale=scale_mult / math.sqrt(len(edit_layers)),
            )
            compiled_adapters.append({"name": aname, "bench": bname, "variant": variant, **meta})

    print(f"Compiled {len(compiled_adapters)} zero-hint adapters in {time.perf_counter() - t_comp:.1f}s (with svd_lowrank)!", flush=True)

    named_mods.clear()
    del named_mods, model, anchor_io
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 3. Phase 2: vLLM --enable-lora Evaluation
    # ------------------------------------------------------------------
    vllm_log_path = work_dir / "vllm_real_bench.log"
    vllm_cmd = [
        "vllm",
        "serve",
        str(snapshot_dir),
        "--served-model-name",
        "gemma4-base",
        "--port",
        "8000",
        "--tensor-parallel-size",
        "1",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8192",
        "--limit-mm-per-prompt",
        '{"image": 0, "video": 0}',
        "--moe-backend",
        "triton",
        "--gpu-memory-utilization",
        "0.85",
        "--enable-lora",
        "--max-lora-rank",
        "64",
        "--max-loras",
        "4",
        "--max-cpu-loras",
        "8",
    ]
    log_f = open(vllm_log_path, "w")
    proc = subprocess.Popen(vllm_cmd, stdout=log_f, stderr=subprocess.STDOUT)

    def _http_json(method: str, url: str, payload: dict | None = None, timeout: float = 120.0) -> tuple[int, dict | str]:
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

    report: dict = {"model_id": MODEL_ID, "benchmarks": {}}

    try:
        t_boot = time.perf_counter()
        healthy = False
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited early with code {proc.returncode}")
            try:
                st, _ = _http_json("GET", "http://127.0.0.1:8000/health", timeout=3.0)
                if st == 200:
                    healthy = True
                    break
            except Exception:
                pass
            time.sleep(2.0)
        if not healthy:
            raise RuntimeError("vLLM failed to become healthy within 480s")
        report["vllm_boot_seconds"] = round(time.perf_counter() - t_boot, 1)
        print(f"vLLM healthy in {report['vllm_boot_seconds']}s", flush=True)

        def _eval_items(model_name: str, items: list[dict], prompt_fn, max_tokens: int = 512) -> dict:
            def _one(it: dict) -> tuple[bool, int]:
                st, body = _http_json(
                    "POST",
                    "http://127.0.0.1:8000/v1/completions",
                    {
                        "model": model_name,
                        "prompt": prompt_fn(it),
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                        "stop": ["<turn|>", "<eos>"],
                    },
                    timeout=120.0,
                )
                if st != 200 or not isinstance(body, dict):
                    return False, 0
                txt = body["choices"][0]["text"]
                return _grade_item(it, txt), len(txt)

            with ThreadPoolExecutor(max_workers=32) as ex:
                outs = list(ex.map(_one, items))
            n = len(items)
            return {
                "n": n,
                "acc": round(sum(1 for ok, _ in outs if ok) / max(n, 1), 4),
                "avg_chars": round(sum(c for _, c in outs) / max(n, 1), 1),
            }

        def _zshot(it: dict) -> str:
            return _render_chat([{"role": "user", "content": it["prompt"]}])

        # Base 0-shot and raw 4-shot on every real benchmark
        for bname, bdata in benchmarks.items():
            r0 = _eval_items("gemma4-base", bdata["eval"], _zshot, max_tokens=512)
            entry = {"base_0shot": r0}
            if bdata["kind"] != "ifeval":
                shots = bdata["diag"][:4]
                r4 = _eval_items(
                    "gemma4-base",
                    bdata["eval"],
                    lambda it, s=shots: _render_chat(_raw_fewshot_msgs(s, it["prompt"])),
                    max_tokens=512,
                )
                entry["base_raw_4shot"] = r4
                gap = r4["acc"] - r0["acc"]
                print(
                    f"BENCH {bname:42s} | 0-shot={r0['acc']:.3f} | raw 4-shot={r4['acc']:.3f} ({gap:+.3f})",
                    flush=True,
                )
            else:
                print(f"BENCH {bname:42s} | 0-shot={r0['acc']:.3f} (verifiable subset)", flush=True)
            report["benchmarks"][bname] = entry

        # Evaluate each zero-hint compiled Task LoRA 0-shot
        for ad in compiled_adapters:
            bname = ad["bench"]
            aname = ad["name"]
            st_l, _ = _http_json(
                "POST",
                "http://127.0.0.1:8000/v1/load_lora_adapter",
                {"lora_name": aname, "lora_path": ad["adapter_dir"]},
            )
            if st_l != 200:
                continue
            r_ad = _eval_items(aname, benchmarks[bname]["eval"], _zshot, max_tokens=512)
            _http_json("POST", "http://127.0.0.1:8000/v1/unload_lora_adapter", {"lora_name": aname})
            base_acc = report["benchmarks"][bname]["base_0shot"]["acc"]
            delta = round(r_ad["acc"] - base_acc, 4)
            report["benchmarks"][bname][ad["variant"]] = {**r_ad, "delta": delta}
            print(
                f"  LORA {ad['variant']:18s} on {bname:38s}: {r_ad['acc']:.3f} ({delta:+.3f})",
                flush=True,
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()
        (work_dir / "real_bench_report.json").write_text(json.dumps(report, indent=2))
        volume.commit()

    return report


@app.local_entrypoint()
def main() -> None:
    report = run_real_bench_probe.remote()
    out_path = Path(__file__).resolve().parent / "real_bench_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== Saved Real-Benchmark Report to {out_path} ===")
    print(f"{'Benchmark':42s} | {'0-shot':>6s} | {'4-shot':>6s} | {'Ridge':>12s} | {'MoE-Router':>12s}")
    print("-" * 92)
    for bname, d in report["benchmarks"].items():
        b0 = f"{d['base_0shot']['acc']:.3f}"
        b4 = f"{d['base_raw_4shot']['acc']:.3f}" if "base_raw_4shot" in d else "  n/a "
        rg = f"{d['ridge_o_mlp']['acc']:.3f}({d['ridge_o_mlp']['delta']:+.2f})" if "ridge_o_mlp" in d else "     n/a    "
        mr = (
            f"{d['moe_router_o_mlp']['acc']:.3f}({d['moe_router_o_mlp']['delta']:+.2f})"
            if "moe_router_o_mlp" in d
            else "     n/a    "
        )
        print(f"{bname:42s} | {b0:>6s} | {b4:>6s} | {rg:>12s} | {mr:>12s}")
