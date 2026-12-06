"""Bloque 0 MVP Probe on Modal (1x B200): Gemma 4 26B-A4B anatomy + vLLM LoRA hot-swap verification.

Run from repo root:
    modal run self_wsp/modal_bloque0_probe.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

MODEL_ID = "google/gemma-4-26B-A4B-it"
VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_NAME = "halo-runs"


def _load_hf_token() -> str:
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    env_path = Path(__file__).resolve().parents[1] / ".env"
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
    raise RuntimeError("HF_TOKEN not found in env, repo .env, or ~/.cache/huggingface/token")


app = modal.App("self-wsp-bloque0-probe")

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        "ln -sf \"$(command -v python3)\" /usr/local/bin/python",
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
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
hf_secret = modal.Secret.from_dict({"HF_TOKEN": _load_hf_token() if modal.is_local() else ""})


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=45 * 60,
)
def run_bloque0_probe() -> dict:
    import gc
    import subprocess
    import time
    import urllib.error
    import urllib.request

    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    root = Path("/mnt/halo")
    for sub in ("hf", "hf/datasets", "vllm_cache", "triton_cache", "mvp_probe", "mvp_probe/adapters"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    report: dict = {"model_id": MODEL_ID, "gpu": torch.cuda.get_device_name(0)}
    print(f"=== GPU: {report['gpu']} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB) ===", flush=True)

    # ------------------------------------------------------------------
    # Step A: Download/cache snapshot into Modal Volume v2 & inspect anatomy
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    snapshot_dir = Path(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    dl_s = time.perf_counter() - t0
    print(f"Snapshot ready at {snapshot_dir} in {dl_s:.1f}s", flush=True)
    volume.commit()

    cfg_raw = json.loads((snapshot_dir / "config.json").read_text())
    text_cfg = cfg_raw.get("text_config", cfg_raw)
    anatomy_keys = [
        "model_type",
        "num_hidden_layers",
        "hidden_size",
        "intermediate_size",
        "moe_intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "num_global_key_value_heads",
        "head_dim",
        "global_head_dim",
        "num_kv_shared_layers",
        "attention_k_eq_v",
        "sliding_window",
        "enable_moe_block",
        "num_experts",
        "top_k_experts",
        "vocab_size",
        "tie_word_embeddings",
        "layer_types",
    ]
    report["text_config"] = {k: text_cfg.get(k) for k in anatomy_keys if k in text_cfg}
    print("Text config summary:", json.dumps(report["text_config"], indent=2), flush=True)

    index_path = snapshot_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        num_layers = text_cfg.get("num_hidden_layers", 30)
        sample_layers = sorted({0, 4, 15, num_layers - 1})
        layer_keys: dict[str, list[str]] = {}
        for idx in sample_layers:
            pat = f".layers.{idx}."
            layer_keys[str(idx)] = sorted(k for k in weight_map if pat in k)
        report["sample_layer_tensor_keys"] = layer_keys
        for idx, ks in layer_keys.items():
            print(f"Layer {idx} tensors ({len(ks)}): {ks}", flush=True)

    # ------------------------------------------------------------------
    # Step B: Load in HF PyTorch (bf16), measure forward speed + branch RMS norms,
    # and build synthetic PEFT adapters from real module shapes
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
    hf_cfg = AutoConfig.from_pretrained(snapshot_dir)
    print(f"AutoConfig class: {type(hf_cfg).__name__}", flush=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            snapshot_dir,
            torch_dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
        )
    except Exception as exc:
        print(f"AutoModelForCausalLM failed ({exc}); trying AutoModelForImageTextToText", flush=True)
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            snapshot_dir,
            torch_dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
        )
    model.eval()
    load_s = time.perf_counter() - t0
    report["hf_load_seconds"] = round(load_s, 2)
    report["hf_model_class"] = type(model).__name__
    print(f"Loaded {type(model).__name__} in {load_s:.1f}s (alloc={torch.cuda.memory_allocated() / 1e9:.1f} GB)", flush=True)

    # Find language model layers container (specifically language_model, never vision_tower)
    named_mods = dict(model.named_modules())
    layer_prefix = None
    for name in named_mods:
        if "language_model" in name and name.endswith(".layers.0"):
            layer_prefix = name[: -len(".0")]
            break
    assert layer_prefix is not None, "Could not locate language_model decoder layers container"
    report["layer_prefix"] = layer_prefix

    # Inspect nn.Linear submodules inside layer 10 (sliding) and layer 14/15 (check global)
    sample_linears: dict[str, dict[str, list[int]]] = {}
    layer_types = text_cfg.get("layer_types", [])
    global_idxs = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    probe_idx_a = 10
    probe_idx_b = global_idxs[len(global_idxs) // 2] if global_idxs else 14
    probe_idx_last = text_cfg.get("num_hidden_layers", 30) - 1
    for idx in sorted({probe_idx_a, probe_idx_b, probe_idx_last}):
        pref = f"{layer_prefix}.{idx}."
        sample_linears[str(idx)] = {
            k[len(pref) :]: list(m.weight.shape)
            for k, m in named_mods.items()
            if k.startswith(pref) and isinstance(m, torch.nn.Linear)
        }
    report["sample_layer_linears"] = sample_linears
    print("Sample layer nn.Linear modules:", json.dumps(sample_linears, indent=2), flush=True)

    # Measure branch output RMS norms (self_attn vs dense mlp vs experts) and forward latency
    branch_norms: dict[str, dict[str, float]] = {}
    hooks = []
    num_layers = text_cfg.get("num_hidden_layers", 30)
    hook_layers = [0, 5, 10, 15, 20, 25, num_layers - 1]

    def _make_norm_hook(layer_idx: int, branch: str):
        def _hook(_mod, _inp, out):
            tensor = out[0] if isinstance(out, tuple) else out
            if isinstance(tensor, torch.Tensor):
                rms = tensor.float().pow(2).mean().sqrt().item()
                branch_norms.setdefault(str(layer_idx), {})[branch] = round(rms, 4)

        return _hook

    for idx in hook_layers:
        for branch in ("self_attn", "mlp", "experts", "router"):
            full_name = f"{layer_prefix}.{idx}.{branch}"
            if full_name in named_mods:
                hooks.append(named_mods[full_name].register_forward_hook(_make_norm_hook(idx, branch)))

    test_prompt = "Question: A farmer has 17 sheep. All but 9 run away. How many sheep are left?\nAnswer:"
    batch_prompts = [test_prompt + f" (case {i})" for i in range(16)]
    enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to("cuda:0")
    with torch.no_grad():
        # Warmup
        _ = model(**enc)
        torch.cuda.synchronize()
        t_fwd = time.perf_counter()
        out = model(**enc)
        torch.cuda.synchronize()
        fwd_s = time.perf_counter() - t_fwd

    for h in hooks:
        h.remove()

    report["branch_rms_norms"] = branch_norms
    report["hf_forward_batch16_seconds"] = round(fwd_s, 4)
    print(f"Batch-16 forward latency: {fwd_s:.3f}s", flush=True)
    print("Branch RMS norms (self_attn vs dense mlp vs experts):", json.dumps(branch_norms, indent=2), flush=True)

    # Compute HF base top-5 next-token logprobs for single test_prompt
    single_enc = tokenizer(test_prompt, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        base_logits = model(**single_enc).logits[0, -1, :].float()
        base_lps = torch.log_softmax(base_logits, dim=-1)
        topv, topi = torch.topk(base_lps, 5)
        hf_base_top5 = [
            {"token": tokenizer.decode([int(i)]), "id": int(i), "logprob": round(float(v), 4)}
            for v, i in zip(topv.tolist(), topi.tolist())
        ]
    report["hf_base_top5"] = hf_base_top5
    print("HF base top-5:", hf_base_top5, flush=True)

    # Build 4 synthetic rank-8 PEFT adapters over layers 10..19
    adapters_root = root / "mvp_probe" / "adapters"
    target_layers = list(range(10, 20))
    rank = 8
    alpha = 16

    def _build_synthetic_lora(
        name: str,
        suffixes: list[str],
        scale: float = 0.03,
        seed: int = 42,
    ) -> dict:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        tensors: dict[str, torch.Tensor] = {}
        matched_leaf_names: set[str] = set()
        matched_paths: list[str] = []
        for idx in target_layers:
            for suf in suffixes:
                mod_path = f"{layer_prefix}.{idx}.{suf}"
                mod = named_mods.get(mod_path)
                if not isinstance(mod, torch.nn.Linear):
                    continue
                out_f, in_f = mod.weight.shape
                # Unit-norm random low-rank perturbation with controlled magnitude
                a = torch.randn((rank, in_f), generator=gen, dtype=torch.float32) / (in_f**0.5)
                b = torch.randn((out_f, rank), generator=gen, dtype=torch.float32) * (scale / (rank**0.5))
                peft_prefix = f"base_model.model.{mod_path}"
                tensors[f"{peft_prefix}.lora_A.weight"] = a.to(torch.bfloat16)
                tensors[f"{peft_prefix}.lora_B.weight"] = b.to(torch.bfloat16)
                matched_leaf_names.add(suf.split(".")[-1])
                matched_paths.append(mod_path)

        adapter_dir = adapters_root / name
        adapter_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "peft_type": "LORA",
            "auto_mapping": None,
            "base_model_name_or_path": MODEL_ID,
            "bias": "none",
            "fan_in_fan_out": False,
            "inference_mode": True,
            "lora_alpha": alpha,
            "lora_dropout": 0.0,
            "modules_to_save": None,
            "r": rank,
            "target_modules": sorted(matched_leaf_names),
            "task_type": "CAUSAL_LM",
        }
        (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
        save_file(tensors, str(adapter_dir / "adapter_model.safetensors"))
        return {
            "dir": str(adapter_dir),
            "num_modules": len(matched_paths),
            "target_modules": sorted(matched_leaf_names),
            "sample_keys": sorted(tensors.keys())[:4],
        }

    # Discover exact router Linear suffix in layer 10
    layer10_linears = sample_linears[str(probe_idx_a)]
    router_suffixes = [k for k in layer10_linears if "router" in k]
    mlp_suffixes = [k for k in layer10_linears if k.startswith("mlp.")]
    attn_suffixes = [k for k in layer10_linears if k.startswith("self_attn.")]

    adapter_specs = {
        "probe_attn": _build_synthetic_lora("probe_attn", attn_suffixes, scale=0.05, seed=101),
        "probe_dense_mlp": _build_synthetic_lora("probe_dense_mlp", mlp_suffixes, scale=0.05, seed=202),
        "probe_attn_mlp": _build_synthetic_lora(
            "probe_attn_mlp", attn_suffixes + mlp_suffixes, scale=0.04, seed=303
        ),
    }
    if router_suffixes:
        adapter_specs["probe_router"] = _build_synthetic_lora("probe_router", router_suffixes, scale=0.15, seed=404)
    report["built_adapters"] = adapter_specs
    print("Built synthetic adapters:", json.dumps(adapter_specs, indent=2), flush=True)

    # Free HF model cleanly before starting vLLM (drop named_mods references too!)
    named_mods.clear()
    hooks.clear()
    del named_mods, hooks, model, out, enc, single_enc, base_logits, base_lps
    gc.collect()
    torch.cuda.empty_cache()
    print(f"After HF teardown, GPU alloc={torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    # ------------------------------------------------------------------
    # Step C: Start vLLM 0.32.0 with --enable-lora + runtime LoRA updating
    # ------------------------------------------------------------------
    vllm_log_path = root / "mvp_probe" / "vllm_bloque0.log"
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
    print("Starting vLLM:", " ".join(vllm_cmd), flush=True)
    log_f = open(vllm_log_path, "w")
    proc = subprocess.Popen(vllm_cmd, stdout=log_f, stderr=subprocess.STDOUT)

    def _http_json(method: str, url: str, payload: dict | None = None, timeout: float = 60.0) -> tuple[int, dict | str]:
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
            body = err.read().decode("utf-8", errors="replace")
            return err.code, body

    try:
        # Poll /health up to 480s
        t_boot = time.perf_counter()
        healthy = False
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited early with code {proc.returncode}")
            try:
                status, _ = _http_json("GET", "http://127.0.0.1:8000/health", timeout=3.0)
                if status == 200:
                    healthy = True
                    break
            except Exception:
                pass
            time.sleep(2.0)
        boot_s = time.perf_counter() - t_boot
        if not healthy:
            raise RuntimeError("vLLM failed to become healthy within 480s")
        report["vllm_boot_seconds"] = round(boot_s, 1)
        print(f"vLLM healthy in {boot_s:.1f}s", flush=True)

        def _query_completion(model_name: str) -> dict:
            status, body = _http_json(
                "POST",
                "http://127.0.0.1:8000/v1/completions",
                {
                    "model": model_name,
                    "prompt": test_prompt,
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "logprobs": 5,
                },
            )
            if status != 200 or not isinstance(body, dict):
                return {"status": status, "error": body}
            choice = body["choices"][0]
            top_lp = choice.get("logprobs", {}).get("top_logprobs", [{}])[0]
            return {
                "status": 200,
                "text": choice["text"],
                "first_token_top_logprobs": {k: round(v, 4) for k, v in top_lp.items()},
            }

        base_res = _query_completion("gemma4-base")
        report["vllm_base_result"] = base_res
        print("vLLM base result:", json.dumps(base_res, indent=2), flush=True)

        hotswap_results: dict[str, dict] = {}
        for name, spec in adapter_specs.items():
            t_load = time.perf_counter()
            load_status, load_body = _http_json(
                "POST",
                "http://127.0.0.1:8000/v1/load_lora_adapter",
                {"lora_name": name, "lora_path": spec["dir"]},
            )
            load_ms = (time.perf_counter() - t_load) * 1000.0
            res_entry: dict = {
                "load_status": load_status,
                "load_ms": round(load_ms, 1),
                "load_body": load_body,
            }
            if load_status == 200:
                comp = _query_completion(name)
                res_entry["completion"] = comp
                # Compare top logprobs vs base to detect silent ignore
                base_lps_map = base_res.get("first_token_top_logprobs", {})
                adap_lps_map = comp.get("first_token_top_logprobs", {})
                shared = set(base_lps_map) & set(adap_lps_map)
                max_abs_diff = max((abs(base_lps_map[k] - adap_lps_map[k]) for k in shared), default=None)
                res_entry["changed_text"] = comp.get("text") != base_res.get("text")
                res_entry["max_shared_logprob_diff"] = round(max_abs_diff, 4) if max_abs_diff is not None else None
                res_entry["effectively_applied"] = bool(
                    res_entry["changed_text"] or (max_abs_diff is not None and max_abs_diff > 1e-3) or (set(adap_lps_map) != set(base_lps_map))
                )

                t_unload = time.perf_counter()
                unload_status, unload_body = _http_json(
                    "POST",
                    "http://127.0.0.1:8000/v1/unload_lora_adapter",
                    {"lora_name": name},
                )
                res_entry["unload_status"] = unload_status
                res_entry["unload_ms"] = round((time.perf_counter() - t_unload) * 1000.0, 1)
                res_entry["unload_body"] = unload_body
            hotswap_results[name] = res_entry
            print(f"Adapter {name}:", json.dumps(res_entry, indent=2), flush=True)

        # Quick 5-cycle hot-swap latency benchmark on probe_attn
        if hotswap_results.get("probe_attn", {}).get("load_status") == 200:
            cycle_ms = []
            for c in range(5):
                cname = f"cycle_{c}"
                t_c = time.perf_counter()
                s1, _ = _http_json(
                    "POST",
                    "http://127.0.0.1:8000/v1/load_lora_adapter",
                    {"lora_name": cname, "lora_path": adapter_specs["probe_attn"]["dir"]},
                )
                _ = _query_completion(cname)
                s2, _ = _http_json(
                    "POST",
                    "http://127.0.0.1:8000/v1/unload_lora_adapter",
                    {"lora_name": cname},
                )
                cycle_ms.append({"cycle": c, "load": s1, "unload": s2, "total_ms": round((time.perf_counter() - t_c) * 1000.0, 1)})
            report["hotswap_5cycle_benchmark"] = cycle_ms
            print("5-cycle hot-swap benchmark:", json.dumps(cycle_ms, indent=2), flush=True)

        report["hotswap_results"] = hotswap_results
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()
        # Capture tail of vLLM logs for diagnostics (e.g., PunicaWrapper warnings)
        log_tail = vllm_log_path.read_text(errors="replace").splitlines()[-80:]
        report["vllm_log_tail"] = log_tail
        (root / "mvp_probe" / "bloque0_report.json").write_text(json.dumps(report, indent=2))
        volume.commit()

    return report


@app.local_entrypoint()
def main() -> None:
    report = run_bloque0_probe.remote()
    out_path = Path(__file__).resolve().parent / "bloque0_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== Saved report to {out_path} ===")
    print("Built adapters:", list(report.get("built_adapters", {}).keys()))
    for name, res in report.get("hotswap_results", {}).items():
        print(
            f"  {name}: load={res.get('load_status')} ({res.get('load_ms')}ms), "
            f"applied={res.get('effectively_applied')}, "
            f"max_lp_diff={res.get('max_shared_logprob_diff')}, "
            f"changed_text={res.get('changed_text')}"
        )
