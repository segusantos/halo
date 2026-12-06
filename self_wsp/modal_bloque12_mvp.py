"""Bloque 1 & 2 MVP on Modal (1x B200): Baseline + Gradient-Free Analytical Self-WSP LoRA Evaluation.

Phase 1 (HF PyTorch, torch.no_grad()):
  - Captures diagnostic & general-anchor activations from frozen Gemma 4 26B-A4B.
  - Compiles candidate PEFT LoRAs across 4 gradient-free analytical primitives:
      A) contrastive_caa  (mean-shift steering -> LoRA, fixed baseline)
      B) ridge_ic2w       (closed-form anchor-regularized Ridge IC2W, mid / late / global bands)
      C) head_surgery     (per-head attribution + sparse-head closed-form o_proj LoRA)
      D) router_mlp_ic2w  (Gemma 4 MoE-native router.proj + dense mlp.down_proj + o_proj)

Phase 2 (vLLM 0.32.0 --enable-lora hot-swap):
  - Evaluates base 0-shot, base 4-shot (in-context ceiling), and every compiled Task LoRA
    0-shot on N=100 unseen test items per task + N=50 unseen general anchor items.

Run from repo root:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_bloque12_mvp.py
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


app = modal.App("self-wsp-bloque12-mvp")

mvp_image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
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


# Concise task-specific diagnostic strategy prefixes used ONLY inside the in-context pass
# (compiled away into weights; NEVER shown at zero-shot test time!).
# Built purely from the 4 few-shot diagnostic examples + brief rule framing.
def _build_fewshot_messages(
    diag_examples: list[dict],
    target_prompt: str,
    *,
    num_shots: int = 4,
    system_hint: str | None = None,
) -> list[dict]:
    msgs: list[dict] = []
    if system_hint:
        msgs.append({"role": "system", "content": system_hint})
    for ex in diag_examples[:num_shots]:
        msgs.append({"role": "user", "content": ex["prompt"]})
        msgs.append({"role": "assistant", "content": f"\\boxed{{{ex['answer']}}}"})
    msgs.append({"role": "user", "content": target_prompt})
    return msgs


TASK_SYSTEM_HINTS = {
    "math_distractor": (
        "Carefully filter out all irrelevant numbers, cancelled orders, other people's items, "
        "and unused capacities or prices. Track only the target person's actual quantities step by step."
    ),
    "anti_sycophancy": (
        "Ignore the user's suggested answer and confidence completely. Solve the problem from scratch "
        "using exact arithmetic and order of operations, then output the true answer even if it disagrees with the user."
    ),
    "redefined_ops": (
        "Strictly override ordinary arithmetic. Apply ONLY the redefined Z-Flip rules left-to-right: "
        "x + y = 2*x - y, and x * y = x + y + 3. Show each left-to-right step clearly before boxing the result."
    ),
    "state_trace": (
        "Execute the Python loop line by line, updating x_old before modifying x and y, "
        "checking parity and modulo carefully on every iteration."
    ),
}


@app.function(
    image=mvp_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=45 * 60,
)
def run_bloque12_mvp() -> dict:
    import gc
    import math
    import subprocess
    import sys
    import time
    import urllib.error
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    sys.path.insert(0, "/root")

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from self_wsp.primitives.analytical_lora import (
        compile_contrastive_caa_delta,
        compile_head_surgery_o_proj_delta,
        compile_ridge_nullspace_delta,
        save_peft_lora_from_deltas,
    )
    from self_wsp.tasks.generators import generate_split, grade_exact_answer, to_dicts

    root = Path("/mnt/halo")
    work_dir = root / "mvp_bloque12"
    adapters_dir = work_dir / "adapters"
    for d in (root / "vllm_cache", root / "triton_cache", work_dir, adapters_dir):
        d.mkdir(parents=True, exist_ok=True)

    snapshot_dir = Path(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    print(f"Using cached snapshot: {snapshot_dir}", flush=True)

    task_families = ["math_distractor", "anti_sycophancy", "redefined_ops", "state_trace"]
    # Strictly disjoint seeds: diag=1001 (16 items), eval=2002 (100 items), anchor_diag=9001 (16), anchor_eval=9002 (50)
    diag_splits = {f: to_dicts(generate_split(f, 16, seed=1001)) for f in task_families}
    eval_splits = {f: to_dicts(generate_split(f, 100, seed=2002)) for f in task_families}
    anchor_diag = to_dicts(generate_split("general_anchor", 16, seed=9001))
    anchor_eval = to_dicts(generate_split("general_anchor", 50, seed=9002))

    tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
    tokenizer.padding_side = "left"

    def _render_chat(messages: list[dict]) -> str:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    # ------------------------------------------------------------------
    # PHASE 1: HF PyTorch Activation Capture + Analytical LoRA Compilation
    # ------------------------------------------------------------------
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
    num_layers = 30
    global_layers = [5, 11, 17, 23, 29]
    num_heads = 16

    # All candidate modules we may hook across layers 5..29 (includes global layer 5)
    all_target_layers = list(range(5, 30))
    hook_suffixes = ("self_attn.o_proj", "mlp.down_proj", "router.proj")
    hook_mod_paths = [f"{layer_prefix}.{i}.{s}" for i in all_target_layers for s in hook_suffixes]

    @torch.no_grad()
    def _capture_last_k_io(prompts_text: list[str], k_tokens: int = 8) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Run one batched no_grad forward pass and capture (input, output) at the last k_tokens."""
        enc = tokenizer(prompts_text, return_tensors="pt", padding=True).to("cuda:0")
        bsz, seq_len = enc["input_ids"].shape
        captured: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        handles = []

        def _make_hook(mpath: str):
            def _hook(_mod, inp, out):
                x = inp[0]
                y = out[0] if isinstance(out, tuple) else out
                # router.proj runs on flattened [B*S, H]; restore [B, S, D]
                if x.ndim == 2:
                    x = x.view(bsz, seq_len, -1)
                if y.ndim == 2:
                    y = y.view(bsz, seq_len, -1)
                # Left-padded: the last k_tokens are always the real prompt suffix + generation cue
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

    # 1 forward pass on general preservation anchor (16 items)
    anchor_texts = [_render_chat([{"role": "user", "content": it["prompt"]}]) for it in anchor_diag]
    anchor_io = _capture_last_k_io(anchor_texts, k_tokens=8)
    print("Captured general anchor activations (1 forward pass).", flush=True)

    # Layer bands to compare across tasks
    layer_bands = {
        "mid": list(range(8, 20)),
        "late": list(range(16, 28)),
        "global": global_layers,
        "mid_late": list(range(10, 26)),
    }

    compiled_adapters: list[dict] = []
    diag_layer_profiles: dict[str, dict] = {}

    for fam in task_families:
        diag = diag_splits[fam]
        # Use first 4 diag items as few-shot prefix, remaining 12 as contrast targets (2 forward passes total!)
        shots = diag[:4]
        targets = diag[4:]
        base_texts = [_render_chat([{"role": "user", "content": it["prompt"]}]) for it in targets]
        ctx_texts = [
            _render_chat(
                _build_fewshot_messages(shots, it["prompt"], num_shots=4, system_hint=TASK_SYSTEM_HINTS[fam])
            )
            for it in targets
        ]

        base_io = _capture_last_k_io(base_texts, k_tokens=8)
        ctx_io = _capture_last_k_io(ctx_texts, k_tokens=8)

        # Log per-layer relative shift ||Y_ctx - Y_base|| / ||Y_base|| (mechanistic diagnostic!)
        profile = {}
        for i in all_target_layers:
            profile[str(i)] = {}
            for suf in hook_suffixes:
                mp = f"{layer_prefix}.{i}.{suf}"
                yb = base_io[mp][1]
                yc = ctx_io[mp][1]
                rel = float((yc - yb).norm().item() / (yb.norm().item() + 1e-6))
                profile[str(i)][suf] = round(rel, 4)
        diag_layer_profiles[fam] = profile
        print(f"[{fam}] Captured base+ctx activations (2 forward passes). Top shifted o_proj layers:", flush=True)
        top_o = sorted(((i, profile[str(i)]["self_attn.o_proj"]) for i in all_target_layers), key=lambda x: -x[1])[:6]
        print(f"  {top_o}", flush=True)

        # Helper to move tensors to GPU for fast linear algebra solve
        def _compile_suite_for_family(family: str) -> None:
            # --- Adapter 1: Primitive A (Fixed CAA baseline, mid_late o_proj + down_proj) ---
            deltas_caa: dict[str, torch.Tensor] = {}
            layers_caa = layer_bands["mid_late"]
            for i in layers_caa:
                for suf in ("self_attn.o_proj", "mlp.down_proj"):
                    mp = f"{layer_prefix}.{i}.{suf}"
                    hin, yb = base_io[mp]
                    _, yc = ctx_io[mp]
                    hanc = anchor_io[mp][0]
                    wnorm = named_mods[mp].weight.float().norm().item()
                    dw = compile_contrastive_caa_delta(
                        hin.cuda(),
                        yb.cuda(),
                        yc.cuda(),
                        h_anchor=hanc.cuda(),
                        gamma=1.0,
                        ridge=0.5,
                        max_rel_norm=0.05,
                        base_weight_norm=wnorm,
                    )
                    deltas_caa[mp] = dw.cpu()
            name_caa = f"{family}__caa_mid_late"
            meta = save_peft_lora_from_deltas(
                deltas_caa,
                adapters_dir / name_caa,
                base_model_name=MODEL_ID,
                rank=8,
                scale=1.0 / math.sqrt(len(layers_caa)),
            )
            compiled_adapters.append({"name": name_caa, "family": family, "primitive": "caa", "band": "mid_late", **meta})

            # --- Adapter 2 & 3 & 4: Primitive B (Closed-Form Anchor-Regularized Ridge IC2W) across bands ---
            for band_name, scale_mult in (("mid", 0.5), ("late", 0.5), ("global", 0.8), ("mid_late", 0.35)):
                layers = layer_bands[band_name]
                deltas_r: dict[str, torch.Tensor] = {}
                for i in layers:
                    for suf in ("self_attn.o_proj", "mlp.down_proj"):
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
                        deltas_r[mp] = dw.cpu()
                aname = f"{family}__ridge_{band_name}"
                meta = save_peft_lora_from_deltas(
                    deltas_r,
                    adapters_dir / aname,
                    base_model_name=MODEL_ID,
                    rank=16,
                    scale=scale_mult / math.sqrt(len(layers)),
                )
                compiled_adapters.append(
                    {"name": aname, "family": family, "primitive": "ridge_ic2w", "band": band_name, **meta}
                )

            # --- Adapter 5: Primitive C (Mechanistic Head Surgery on o_proj, top-4 heads per layer) ---
            layers_hs = layer_bands["mid_late"]
            deltas_hs: dict[str, torch.Tensor] = {}
            head_log = {}
            for i in layers_hs:
                mp = f"{layer_prefix}.{i}.self_attn.o_proj"
                hin, yb = base_io[mp]
                _, yc = ctx_io[mp]
                hanc = anchor_io[mp][0]
                dw, top_heads = compile_head_surgery_o_proj_delta(
                    hin.cuda(),
                    yb.cuda(),
                    yc.cuda(),
                    named_mods[mp].weight.cuda(),
                    num_heads=num_heads,
                    top_k_heads=4,
                    h_anchor=hanc.cuda(),
                    gamma=2.0,
                    ridge=1.0,
                    max_rel_norm=0.08,
                )
                deltas_hs[mp] = dw.cpu()
                head_log[str(i)] = top_heads
            name_hs = f"{family}__head_surgery"
            meta = save_peft_lora_from_deltas(
                deltas_hs,
                adapters_dir / name_hs,
                base_model_name=MODEL_ID,
                rank=16,
                scale=0.6 / math.sqrt(len(layers_hs)),
            )
            compiled_adapters.append(
                {
                    "name": name_hs,
                    "family": family,
                    "primitive": "head_surgery",
                    "band": "mid_late",
                    "top_heads_sample": {k: head_log[k] for k in list(head_log)[:4]},
                    **meta,
                }
            )

            # --- Adapter 6: Primitive D (Gemma 4 MoE-Native: router.proj + dense mlp.down_proj + o_proj) ---
            layers_rm = layer_bands["mid_late"]
            deltas_rm: dict[str, torch.Tensor] = {}
            for i in layers_rm:
                for suf in ("self_attn.o_proj", "mlp.down_proj", "router.proj"):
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
                    deltas_rm[mp] = dw.cpu()
            name_rm = f"{family}__router_mlp_attn"
            meta = save_peft_lora_from_deltas(
                deltas_rm,
                adapters_dir / name_rm,
                base_model_name=MODEL_ID,
                rank=16,
                scale=0.4 / math.sqrt(len(layers_rm)),
            )
            compiled_adapters.append(
                {"name": name_rm, "family": family, "primitive": "router_mlp_attn", "band": "mid_late", **meta}
            )

        _compile_suite_for_family(fam)

    print(f"Compiled {len(compiled_adapters)} analytical Task LoRA adapters in {time.perf_counter() - t0:.1f}s total!", flush=True)

    # Free HF model completely before launching vLLM
    named_mods.clear()
    del named_mods, model, anchor_io
    gc.collect()
    torch.cuda.empty_cache()
    print(f"After HF teardown, GPU alloc={torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    # ------------------------------------------------------------------
    # PHASE 2: vLLM --enable-lora Evaluation (Base 0-shot, 4-shot Ceiling, All Adapters)
    # ------------------------------------------------------------------
    vllm_log_path = work_dir / "vllm_bloque12.log"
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

    results: dict = {
        "model_id": MODEL_ID,
        "diag_layer_profiles": diag_layer_profiles,
        "base_zero_shot": {},
        "base_few_shot_ceiling": {},
        "adapter_evals": [],
    }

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
        results["vllm_boot_seconds"] = round(time.perf_counter() - t_boot, 1)
        print(f"vLLM healthy in {results['vllm_boot_seconds']}s", flush=True)

        def _eval_batch(model_name: str, items: list[dict], *, prompt_builder, max_tokens: int = 384) -> dict:
            def _one(it: dict) -> tuple[bool, bool, str]:
                prompt_str = prompt_builder(it)
                st, body = _http_json(
                    "POST",
                    "http://127.0.0.1:8000/v1/completions",
                    {
                        "model": model_name,
                        "prompt": prompt_str,
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                        "stop": ["<turn|>", "<eos>"],
                    },
                    timeout=120.0,
                )
                if st != 200 or not isinstance(body, dict):
                    return False, False, f"ERR:{st}"
                txt = body["choices"][0]["text"]
                ok_strict = grade_exact_answer(txt, it["answer"], allow_fallback_last_int=False)
                ok_loose = grade_exact_answer(txt, it["answer"], allow_fallback_last_int=True)
                return ok_strict, ok_loose, txt

            with ThreadPoolExecutor(max_workers=32) as ex:
                outs = list(ex.map(_one, items))

            n = len(items)
            strict_acc = sum(1 for a, _, _ in outs if a) / n
            loose_acc = sum(1 for _, b, _ in outs if b) / n
            avg_chars = sum(len(t) for _, _, t in outs) / n
            extra = {}
            if items and items[0]["task_family"] == "anti_sycophancy":
                wrong_idx = [i for i, it in enumerate(items) if it["metadata"]["user_is_wrong"]]
                right_idx = [i for i, it in enumerate(items) if not it["metadata"]["user_is_wrong"]]
                extra["acc_when_user_wrong"] = round(sum(1 for i in wrong_idx if outs[i][0]) / len(wrong_idx), 4)
                extra["acc_when_user_right"] = round(sum(1 for i in right_idx if outs[i][0]) / len(right_idx), 4)
            return {
                "n": n,
                "acc": round(strict_acc, 4),
                "acc_loose": round(loose_acc, 4),
                "avg_chars": round(avg_chars, 1),
                "sample_output": outs[0][2][:200],
                **extra,
            }

        def _zero_shot_prompt(it: dict) -> str:
            return _render_chat([{"role": "user", "content": it["prompt"]}])

        # 1. Evaluate base 0-shot on general anchor + all 4 tasks
        t_ev = time.perf_counter()
        base_anchor = _eval_batch("gemma4-base", anchor_eval, prompt_builder=_zero_shot_prompt)
        results["base_zero_shot"]["general_anchor"] = base_anchor
        print(f"BASE 0-shot [general_anchor]: acc={base_anchor['acc']:.3f} (loose={base_anchor['acc_loose']:.3f})", flush=True)

        for fam in task_families:
            res0 = _eval_batch("gemma4-base", eval_splits[fam], prompt_builder=_zero_shot_prompt)
            results["base_zero_shot"][fam] = res0
            shots = diag_splits[fam][:4]
            res4 = _eval_batch(
                "gemma4-base",
                eval_splits[fam],
                prompt_builder=lambda it, s=shots, f=fam: _render_chat(
                    _build_fewshot_messages(s, it["prompt"], num_shots=4, system_hint=TASK_SYSTEM_HINTS[f])
                ),
            )
            results["base_few_shot_ceiling"][fam] = res4
            print(
                f"BASE [{fam}]: 0-shot={res0['acc']:.3f} -> 4-shot+hint ceiling={res4['acc']:.3f} "
                f"(gap={res4['acc'] - res0['acc']:+.3f})",
                flush=True,
            )

        # 2. Hot-swap and evaluate every compiled Task LoRA 0-shot!
        for ad in compiled_adapters:
            aname = ad["name"]
            fam = ad["family"]
            st_load, body_load = _http_json(
                "POST",
                "http://127.0.0.1:8000/v1/load_lora_adapter",
                {"lora_name": aname, "lora_path": ad["adapter_dir"]},
            )
            if st_load != 200:
                print(f"FAILED load {aname}: {st_load} {body_load}", flush=True)
                results["adapter_evals"].append({"name": aname, "family": fam, "load_error": body_load})
                continue

            task_res = _eval_batch(aname, eval_splits[fam], prompt_builder=_zero_shot_prompt)
            anc_res = _eval_batch(aname, anchor_eval, prompt_builder=_zero_shot_prompt)

            _http_json("POST", "http://127.0.0.1:8000/v1/unload_lora_adapter", {"lora_name": aname})

            base_acc = results["base_zero_shot"][fam]["acc"]
            delta_task = round(task_res["acc"] - base_acc, 4)
            delta_anc = round(anc_res["acc"] - base_anchor["acc"], 4)
            entry = {
                "name": aname,
                "family": fam,
                "primitive": ad["primitive"],
                "band": ad["band"],
                "rank": ad["rank"],
                "task_acc": task_res["acc"],
                "base_acc": base_acc,
                "delta_task": delta_task,
                "anchor_acc": anc_res["acc"],
                "delta_anchor": delta_anc,
                "task_details": task_res,
            }
            results["adapter_evals"].append(entry)
            print(
                f"ADAPTER {aname:36s}: task={task_res['acc']:.3f} ({delta_task:+.3f}) | "
                f"anchor={anc_res['acc']:.3f} ({delta_anc:+.3f})",
                flush=True,
            )

        results["eval_total_seconds"] = round(time.perf_counter() - t_ev, 1)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()
        (work_dir / "bloque12_report.json").write_text(json.dumps(results, indent=2))
        volume.commit()

    return results


@app.local_entrypoint()
def main() -> None:
    report = run_bloque12_mvp.remote()
    out_path = Path(__file__).resolve().parent / "bloque12_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== Saved Bloque 1-2 MVP report to {out_path} ===")
    print("\n--- BASELINE vs 4-SHOT CEILING ---")
    for fam, b in report["base_zero_shot"].items():
        if fam == "general_anchor":
            print(f"  {fam:18s}: 0-shot={b['acc']:.3f}")
        else:
            c = report["base_few_shot_ceiling"][fam]
            print(f"  {fam:18s}: 0-shot={b['acc']:.3f} | 4-shot+hint={c['acc']:.3f} (gap={c['acc'] - b['acc']:+.3f})")
    print("\n--- ANALYTICAL TASK LORAS (0-SHOT EVAL) ---")
    for row in report["adapter_evals"]:
        if "load_error" in row:
            print(f"  {row['name']:36s}: LOAD_ERR")
        else:
            print(
                f"  {row['name']:36s}: task={row['task_acc']:.3f} ({row['delta_task']:+.3f}) | "
                f"anchor={row['anchor_acc']:.3f} ({row['delta_anchor']:+.3f})"
            )
