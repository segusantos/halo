"""P0-B2 Micro-Smoke on Modal (1x B200): Expressive Surgeon LoRA (r=64, Text Attention + Dense MLP).

Validates every criterion from Codex's ACK in DESIGN_RFC.md (2026-12-07 02:26 UTC):
  1. Uses exact regex target_modules:
     'model\\.language_model\\.layers\\.\\d+\\.(self_attn\\.(q|k|v|o)_proj|mlp\\.(gate|up|down)_proj)$'
     so Halo's split_expert_lora_targets peels NOTHING into grouped experts and PEFT wraps ONLY
     the language_model text attention + dense MLP Linear layers (ZERO vision_tower, ZERO experts).
  2. Verifies exact tensor counts (230 attn + 180 dense MLP = 410 tensors across 30 layers),
     trainable parameter count, zero non-LM/vision/expert keys.
  3. Verifies fixed prompt_input_ids / completion_input_ids + collated batch0 completion_mask + EOS/<turn|>.
  4. Runs realistic sequence lengths (~2,000-2,600 tokens) with batch_size=1, grad_accum=4,
     SFT (6 steps) -> Offline GRPO warm-start via restore_adapters() (4 steps, kl_beta=0.04, grpo),
     checking Step-0 tensor parity (0.0), adapters-off == theta_0 before & after GRPO, VRAM, sec/step.
  5. Hot-swaps exported attention+dense-MLP GRPO adapter in vLLM 0.32.0 (--enable-lora --max-lora-rank 64)
     and confirms HTTP 200 + real logit/text shift vs frozen theta_0.

Run from repo root:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_p0b2_dense_mlp_smoke.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

MODEL_ID = "google/gemma-4-26B-A4B-it"
TRAIN_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_NAME = "halo-runs"
REPO_ROOT = Path(__file__).resolve().parents[1]

SURGEON_LORA_REGEX = r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"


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


app = modal.App("self-wsp-p0b2-dense-mlp-smoke")

train_image = (
    modal.Image.from_registry(TRAIN_IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env(
        {
            "PYTHONPATH": "/workspace:/root",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(str(REPO_ROOT / "self_wsp"), remote_path="/root/self_wsp")
)

vllm_image = (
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
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
hf_secret = modal.Secret.from_dict({"HF_TOKEN": _load_hf_token() if modal.is_local() else ""})

PROBE_TEXT = "Write synthesize_adapter(env) for a Self-WSP episode with 16 diagnostic examples and an optional specification:"


def _make_realistic_program(variant: int) -> str:
    return (
        "```python\n"
        f"# Self-WSP Programmer v1 candidate {variant}\n"
        "import random\n\n"
        "def generate_practice_prompts(n: int, seed: int = 42) -> list[str]:\n"
        "    rng = random.Random(seed)\n"
        "    depts = ['ENG', 'FIN', 'OPS', 'MED', 'LEG']\n"
        "    tags = ['VIP', 'REFUND', 'RETRY', 'HOLD', 'AUDIT', 'CANCEL']\n"
        "    vals = [40, 99, 100, 101, 299, 300, 499, 500, 501, 750]\n"
        "    out = []\n"
        "    for i in range(n):\n"
        "        d = depts[i % len(depts)]\n"
        "        v = vals[i % len(vals)]\n"
        "        fl = sorted(rng.sample(tags, k=rng.choice([0, 1, 2, 3])))\n"
        "        t_str = ', '.join(fl) if fl else 'NONE'\n"
        "        out.append(f'Normalize event: dept={d}, actor=user{i}, dollars={v}, tags=[{t_str}]')\n"
        "    return out\n\n"
        "def synthesize_adapter(env):\n"
        "    diag = env.diagnose_support()\n"
        "    if diag['base_acc'] >= 0.90:\n"
        "        return env.noop(reason='Support already saturated')\n"
        "    if env.has_spec:\n"
        f"        prompts = generate_practice_prompts({48 + 12 * variant})\n"
        f"        return env.run_micro_lora(practice_prompts=prompts, steps={45 + 10 * variant}, lr=3e-4, anchor_kl=0.5)\n"
        "    strat = env.infer_strategy()\n"
        "    if env.eval_strategy_on_support(strat) - diag['base_acc'] < 0.125:\n"
        "        return env.noop(reason='No reliable strategy gain')\n"
        "    return env.compile_c1(strategy=strat, layer_band='mid_late', ridge=1.0, gamma=2.0)\n"
        "```\n"
    )


@app.function(
    image=train_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=35 * 60,
)
def run_p0b2_train() -> dict:
    import subprocess
    import time

    import torch
    import yaml
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    root = Path("/mnt/halo")
    smoke_dir = root / "p0b2_dense_mlp_smoke"
    sft_out = smoke_dir / "sft_ckpt"
    grpo_out = smoke_dir / "grpo_ckpt"
    for d in (smoke_dir, sft_out, grpo_out):
        d.mkdir(parents=True, exist_ok=True)

    snapshot_dir = str(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    print(f"Using cached Gemma 4 snapshot: {snapshot_dir}", flush=True)

    # Realistic long prompt (~1,800-2,200 tokens: 16 full diagnostic examples + 1,000-token spec!)
    long_diag = "\n".join(
        f"Example {i+1}/16 [WRONG]: Normalize event dept=LEG, actor=user{i}, dollars={295+i*25}, tags=[VIP, AUDIT] -> gold={{\"actor_code\":\"L5-USER{i}\",\"cents\":{(295+i*25)*100},\"status\":\"ACTIVE\",\"route\":\"REVIEW\"}}"
        for i in range(16)
    )
    long_spec = "\n".join(f"RULE {r}: Deterministic schema normalization and precedence clause #{r} with explicit thresholds and edge boundaries." for r in range(1, 25))

    sft_data_path = smoke_dir / "sft_train.jsonl"
    with open(sft_data_path, "w") as f:
        for i in range(32):
            prompt = (
                f"Episode #{i} — Self-WSP Programmer SDK v1.\n"
                f"Specification P:\n{long_spec}\n\n"
                f"Support D (16 examples):\n{long_diag}\n\n"
                "Write a compliant Python module implementing synthesize_adapter(env)."
            )
            f.write(json.dumps({"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": _make_realistic_program(i % 4)}]}) + "\n")

    sft_cfg = {
        "model_name_or_path": snapshot_dir,
        "attn_implementation": "sdpa",
        "moe_balancing": "none",
        "expert_parallel_size": 1,
        "dataset": [str(sft_data_path)],
        "conversation_field": "messages",
        "test_size": 0.1,
        "use_peft": True,
        "lora_r": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.0,
        "lora_target_modules": SURGEON_LORA_REGEX,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "max_steps": 6,
        "max_length": 4096,
        "packing": True,
        "learning_rate": 1.0e-4,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 1,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "output_dir": str(sft_out),
        "save_strategy": "steps",
        "save_steps": 6,
        "save_only_model": True,
        "eval_strategy": "no",
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_num_workers": 2,
        "assistant_message_template": "<|turn>model\n",
        "pad_token": "<pad>",
    }
    sft_cfg_path = smoke_dir / "sft_smoke.yaml"
    sft_cfg_path.write_text(yaml.safe_dump(sft_cfg, sort_keys=False))

    t_sft = time.perf_counter()
    print("=== STAGE 1: Halo SFT LoRA (r=64, Text Attention + Dense MLP regex, 6 steps) ===", flush=True)
    subprocess.run(["python", "/workspace/scripts/training/sft.py", str(sft_cfg_path)], cwd="/workspace", check=True)
    sft_s = round(time.perf_counter() - t_sft, 2)

    sft_ckpt = sft_out / "checkpoint-6"
    sft_tensors = load_file(str(sft_ckpt / "adapter_model.safetensors"))
    keys = sorted(sft_tensors.keys())
    non_lm = [k for k in keys if "language_model" not in k]
    vision_k = [k for k in keys if "vision" in k]
    expert_k = [k for k in keys if "expert" in k]
    attn_k = [k for k in keys if "self_attn" in k]
    mlp_k = [k for k in keys if ".mlp." in k]
    trainable_params = sum(int(v.numel()) for v in sft_tensors.values())
    b_norms = [float(v.float().norm().item()) for k, v in sft_tensors.items() if "lora_B" in k]
    assert len(non_lm) == 0 and len(vision_k) == 0 and len(expert_k) == 0, f"Unexpected keys: non_lm={non_lm[:5]}, expert={expert_k[:5]}"
    assert len(attn_k) == 230 and len(mlp_k) == 180, f"Expected 230 attn + 180 dense MLP tensors, got {len(attn_k)} + {len(mlp_k)}"

    report: dict = {
        "lora_target_regex": SURGEON_LORA_REGEX,
        "gpu": torch.cuda.get_device_name(0),
        "stage1_sft": {
            "wall_seconds": sft_s,
            "ckpt_dir": str(sft_ckpt),
            "num_tensors": len(keys),
            "attn_tensors": len(attn_k),
            "dense_mlp_tensors": len(mlp_k),
            "non_lm_keys": non_lm,
            "vision_keys": vision_k,
            "expert_keys": expert_k,
            "trainable_params": trainable_params,
            "max_lora_B_norm": round(max(b_norms), 6),
            "min_lora_B_norm": round(min(b_norms), 6),
        },
    }
    print("Stage 1 SFT verified:", json.dumps(report["stage1_sft"], indent=2), flush=True)

    # Stage 2: Offline GRPO warm-start on realistic ~2,000-token prompts + ~350-token programs
    grpo_data_path = smoke_dir / "grpo_train.jsonl"
    with open(grpo_data_path, "w") as f:
        for i in range(12):
            p_msgs = [{
                "role": "user",
                "content": (
                    f"Episode #{i} — Self-WSP Programmer SDK v1.\n"
                    f"Specification P:\n{long_spec}\n\n"
                    f"Support D (16 examples):\n{long_diag}\n\n"
                    "Write a compliant Python module implementing synthesize_adapter(env)."
                ),
            }]
            comps = [[{"role": "assistant", "content": _make_realistic_program(k)}] for k in range(4)]
            rewards = [0.45, 0.25, 0.0, -0.15]
            f.write(json.dumps({"prompt": p_msgs, "completions": comps, "rewards": rewards}) + "\n")

    grpo_cfg = {
        "model_name_or_path": snapshot_dir,
        "attn_implementation": "sdpa",
        "moe_balancing": "none",
        "expert_parallel_size": 1,
        "dataset": [str(grpo_data_path)],
        "test_size": 0.2,
        "use_peft": True,
        "lora_r": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.0,
        "lora_target_modules": SURGEON_LORA_REGEX,
        "loss_type": "grpo",
        "advantage_method": "z_norm",
        "kl_beta": 0.04,
        "use_chunked_grpo_logprobs": True,
        "initial_min_log_prob": -0.5,
        "max_prompt_length": 3072,
        "max_completion_length": 1024,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "max_steps": 4,
        "learning_rate": 1.0e-5,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 1,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "output_dir": str(grpo_out),
        "save_strategy": "steps",
        "save_steps": 4,
        "save_only_model": True,
        "eval_strategy": "no",
        "generate_eval_examples": False,
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_num_workers": 2,
        "dataloader_drop_last": True,
    }
    grpo_cfg_path = smoke_dir / "grpo_smoke.yaml"
    grpo_cfg_path.write_text(yaml.safe_dump(grpo_cfg, sort_keys=False))

    verify_json = smoke_dir / "grpo_verify.json"
    env = os.environ.copy()
    env["SELF_WSP_INIT_ADAPTER_DIR"] = str(sft_ckpt)
    env["SELF_WSP_VERIFY_JSON"] = str(verify_json)
    env["SELF_WSP_PROBE_TEXT"] = PROBE_TEXT

    print("=== STAGE 2: Halo Offline GRPO Warm-Start (410 attn+dense-MLP tensors, 4 steps) ===", flush=True)
    subprocess.run(["python", "/root/self_wsp/train_offline_grpo_from_sft.py", str(grpo_cfg_path)], cwd="/workspace", env=env, check=True)

    grpo_ckpt = grpo_out / "checkpoint-4"
    assert (grpo_ckpt / "adapter_model.safetensors").is_file()
    report["stage2_offline_grpo"] = json.loads(verify_json.read_text())
    report["stage2_offline_grpo"]["ckpt_dir"] = str(grpo_ckpt)
    (smoke_dir / "p0b2_train_report.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=20 * 60,
)
def run_p0b2_vllm_verify(grpo_ckpt_dir: str, sft_ckpt_dir: str) -> dict:
    import subprocess
    import time
    import urllib.error
    import urllib.request

    from huggingface_hub import snapshot_download

    snapshot_dir = str(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    work_dir = Path("/mnt/halo/p0b2_dense_mlp_smoke")
    log_f = open(work_dir / "vllm_p0b2.log", "w")
    proc = subprocess.Popen([
        "vllm", "serve", snapshot_dir, "--served-model-name", "gemma4-base", "--port", "8000",
        "--tensor-parallel-size", "1", "--dtype", "bfloat16", "--max-model-len", "8192",
        "--limit-mm-per-prompt", '{"image": 0, "video": 0}', "--moe-backend", "triton",
        "--gpu-memory-utilization", "0.85", "--enable-lora", "--max-lora-rank", "64",
        "--max-loras", "4", "--max-cpu-loras", "8",
    ], stdout=log_f, stderr=subprocess.STDOUT)

    def _http_json(method: str, url: str, payload: dict | None = None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                try:
                    return resp.status, json.loads(body)
                except json.JSONDecodeError:
                    return resp.status, body
        except urllib.error.HTTPError as err:
            return err.code, err.read().decode("utf-8", errors="replace")

    out: dict = {}
    try:
        t0 = time.perf_counter()
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited ({proc.returncode})")
            try:
                st, _ = _http_json("GET", "http://127.0.0.1:8000/health")
                if st == 200:
                    out["vllm_boot_s"] = round(time.perf_counter() - t0, 1)
                    break
            except Exception:
                pass
            time.sleep(2.0)

        def _q(m: str) -> dict:
            st, b = _http_json("POST", "http://127.0.0.1:8000/v1/chat/completions", {
                "model": m, "messages": [{"role": "user", "content": PROBE_TEXT}],
                "max_tokens": 24, "temperature": 0.0, "logprobs": True, "top_logprobs": 5,
                "chat_template_kwargs": {"enable_thinking": False},
            })
            if st != 200 or not isinstance(b, dict):
                return {"status": st, "error": b}
            ch = b["choices"][0]
            return {
                "status": 200,
                "text": ch["message"]["content"],
                "top_logprobs": {x["token"]: round(x["logprob"], 4) for x in ch["logprobs"]["content"][0]["top_logprobs"]},
            }

        out["base"] = _q("gemma4-base")
        for lbl, adir in (("sft_adapter", sft_ckpt_dir), ("grpo_adapter", grpo_ckpt_dir)):
            st_l, body_l = _http_json("POST", "http://127.0.0.1:8000/v1/load_lora_adapter", {"lora_name": lbl, "lora_path": adir})
            entry = {"load_status": st_l, "load_body": body_l}
            if st_l == 200:
                entry["response"] = _q(lbl)
                blp, alp = out["base"]["top_logprobs"], entry["response"]["top_logprobs"]
                sh = set(blp) & set(alp)
                entry["max_shared_lp_diff_vs_base"] = round(max(abs(blp[k] - alp[k]) for k in sh), 4) if sh else None
                entry["changed_text_vs_base"] = entry["response"]["text"] != out["base"]["text"]
                _http_json("POST", "http://127.0.0.1:8000/v1/unload_lora_adapter", {"lora_name": lbl})
            out[lbl] = entry
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()
        volume.commit()
    return out


@app.local_entrypoint()
def main() -> None:
    tr = run_p0b2_train.remote()
    vl = run_p0b2_vllm_verify.remote(
        grpo_ckpt_dir=tr["stage2_offline_grpo"]["ckpt_dir"],
        sft_ckpt_dir=tr["stage1_sft"]["ckpt_dir"],
    )
    full = {"train": tr, "vllm_verify": vl}
    out_path = Path(__file__).resolve().parent / "p0b2_report.json"
    out_path.write_text(json.dumps(full, indent=2))
    g = tr["stage2_offline_grpo"]
    print(f"\n=== P0-B2 DENSE MLP SMOKE COMPLETE -> {out_path} ===")
    print(f"  Tensors (attn+mlp) / params   : {tr['stage1_sft']['attn_tensors']}+{tr['stage1_sft']['dense_mlp_tensors']}={tr['stage1_sft']['num_tensors']} ({tr['stage1_sft']['trainable_params']/1e6:.1f}M params)")
    print(f"  row0 prompt/comp len / EOS    : {g.get('row0_prompt_len')} / {g.get('row0_completion_len')} / eos={g.get('row0_ends_with_eos_or_turn')}")
    print(f"  batch0 mask shape / sum       : {g.get('batch0_completion_mask_shape')} / {g.get('batch0_completion_mask_sum')}")
    print(f"  Step-0 tensor parity / base   : {g['step0_tensor_parity']['max_abs_diff']:.6f} / disabled={g['step0_disabled_vs_base_max_diff']:.6f}")
    print(f"  Post-GRPO base / vs SFT diff  : disabled={g['post_disabled_vs_base_max_diff']:.6f} / moved={g['post_adapted_vs_step0_max_diff']:.4f}")
    print(f"  Peak VRAM (GiB) / sec per step: {g['peak_vram_gib']} GiB / {g['sec_per_step']} s")
    print(f"  vLLM GRPO load / lp diff      : {vl['grpo_adapter']['load_status']} / {vl['grpo_adapter'].get('max_shared_lp_diff_vs_base')}")
