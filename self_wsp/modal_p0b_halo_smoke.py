"""P0-B Smoke Test on Modal (1x B200): Halo 1.3.0 SFT LoRA -> Offline GRPO Warm-Start -> vLLM Serve.

Validates every criterion from DESIGN_RFC.md (Codex 6.C7):
  1. Halo SFT LoRA (r=64, attention q/k/v/o_proj, EP1, SDPA, moe_balancing=none) for 10 steps on Gemma 4 26B-A4B.
  2. Verifies SFT adapter keys, non-zero lora_B, and logit delta vs frozen base theta_0.
  3. Halo Offline GRPO warm-started via restore_adapters() (kl_beta=0.04, loss_type=grpo,
     use_chunked_grpo_logprobs=true) for 6 steps on 16 groups x 4 completions (up to ~1.5k-2k tokens).
  4. Verifies Step-0 tensor/logit parity with SFT, adapters-off == theta_0 before & after GRPO,
     fresh optimizer (global_step 0 -> 6), finite grads/KL, peak VRAM, sec/step, and delta moved.
  5. Loads the exported GRPO adapter in vLLM 0.32.0 (--enable-lora --max-lora-rank 64) and confirms
     HTTP 200 + real logit/generation change vs frozen base theta_0.

Run from repo root:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_p0b_halo_smoke.py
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


app = modal.App("self-wsp-p0b-halo-smoke")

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

PROBE_TEXT = "Inspect layer 12 o_proj activations and compile a rank-16 PEFT LoRA without gradients:"


def _make_sample_code(variant: int) -> str:
    return (
        "```python\n"
        f"# Analytical Self-WSP patch variant {variant}\n"
        "import torch\n"
        "def build_patch(diag_io, anchor_io, layers=(12, 13, 14, 15)):\n"
        "    deltas = {}\n"
        "    for layer in layers:\n"
        "        h_in, y_base, y_tgt = diag_io[layer]\n"
        "        h_anc = anchor_io[layer]\n"
        "        gram = (h_in.T @ h_in) / len(h_in) + 2.0 * (h_anc.T @ h_anc) / len(h_anc)\n"
        f"        ridge = {0.5 + 0.25 * variant:.2f} * gram.diagonal().mean().clamp_min(1e-6)\n"
        "        gram = gram + ridge * torch.eye(gram.shape[0], device=gram.device)\n"
        "        dw = torch.linalg.solve(gram, ((y_tgt - y_base).T @ h_in / len(h_in)).T).T\n"
        "        deltas[f'model.language_model.layers.{layer}.self_attn.o_proj'] = dw\n"
        "    return deltas\n"
        "```\n"
    )


@app.function(
    image=train_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=45 * 60,
)
def run_p0b_train() -> dict:
    import subprocess
    import time

    import torch
    import yaml
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    root = Path("/mnt/halo")
    smoke_dir = root / "p0b_smoke"
    sft_out = smoke_dir / "sft_ckpt"
    grpo_out = smoke_dir / "grpo_ckpt"
    for d in (smoke_dir, sft_out, grpo_out):
        d.mkdir(parents=True, exist_ok=True)

    snapshot_dir = str(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    print(f"Using cached Gemma 4 snapshot: {snapshot_dir}", flush=True)

    # Record installed Halo info in the Blackwell 1.3.0 image
    halo_git = subprocess.check_output(
        ["bash", "-lc", "cd /workspace && git rev-parse --short HEAD 2>/dev/null || echo no-git"], text=True
    ).strip()
    report: dict = {
        "train_image": TRAIN_IMAGE_TAG,
        "halo_workspace_git": halo_git,
        "gpu": torch.cuda.get_device_name(0),
        "snapshot_dir": snapshot_dir,
    }

    # Check required Halo symbols exist in the container's Halo 1.3.0
    from halo.checkpoint.parallel.adapters import restore_adapters
    from halo.model_loading.parallel.peft_setup import build_peft_model, configure_adapter_training

    report["symbols_present"] = {
        "restore_adapters": callable(restore_adapters),
        "build_peft_model": callable(build_peft_model),
        "configure_adapter_training": callable(configure_adapter_training),
    }
    print("Halo symbols verified:", report["symbols_present"], flush=True)

    # 1. Build small realistic SFT dataset (64 rows, ~700-1500 tokens including long diagnostic tables)
    sft_data_path = smoke_dir / "sft_train.jsonl"
    diag_table = "\n".join(
        f"layer={i:02d} type={'global' if i in (5,11,17,23,29) else 'sliding'} "
        f"o_proj_shift={0.12 + 0.03 * (i % 7):.3f} mlp_shift={0.09 + 0.02 * (i % 5):.3f} router_kl={0.04 + 0.01 * (i % 4):.3f}"
        for i in range(30)
    )
    with open(sft_data_path, "w") as f:
        for i in range(64):
            prompt = (
                f"Task #{i}: Self-WSP diagnostic report for Gemma 4 26B-A4B (16 diagnostic examples).\n"
                f"Observed base accuracy: 0.56 (sycophantic errors on wrong user hints).\n"
                f"Per-layer activation shift profile:\n{diag_table}\n\n"
                "Write a gradient-free Python script that compiles a rank-64/16 surgical PEFT LoRA."
            )
            row = {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": _make_sample_code(i % 4)},
                ]
            }
            f.write(json.dumps(row) + "\n")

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
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "max_steps": 10,
        "max_length": 4096,
        "packing": True,
        "learning_rate": 1.0e-4,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 2,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "output_dir": str(sft_out),
        "save_strategy": "steps",
        "save_steps": 10,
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
    print("=== STAGE 1: Running Halo SFT LoRA (10 steps) ===", flush=True)
    subprocess.run(
        ["python", "/workspace/scripts/training/sft.py", str(sft_cfg_path)],
        cwd="/workspace",
        check=True,
    )
    sft_s = time.perf_counter() - t_sft
    sft_ckpt = sft_out / "checkpoint-10"
    assert (sft_ckpt / "adapter_model.safetensors").is_file(), f"Missing SFT adapter at {sft_ckpt}"

    sft_tensors = load_file(str(sft_ckpt / "adapter_model.safetensors"))
    lora_b_norms = [float(v.float().norm().item()) for k, v in sft_tensors.items() if "lora_B" in k]
    non_lm_keys = [k for k in sft_tensors if "language_model" not in k]
    report["stage1_sft"] = {
        "wall_seconds": round(sft_s, 2),
        "ckpt_dir": str(sft_ckpt),
        "num_tensors": len(sft_tensors),
        "non_language_model_keys": non_lm_keys,
        "max_lora_B_norm": round(max(lora_b_norms), 6) if lora_b_norms else 0.0,
        "min_lora_B_norm": round(min(lora_b_norms), 6) if lora_b_norms else 0.0,
        "adapter_config": json.loads((sft_ckpt / "adapter_config.json").read_text()),
    }
    print("Stage 1 SFT summary:", json.dumps(report["stage1_sft"], indent=2), flush=True)

    # 2. Build 20 Offline GRPO groups x 4 completions (train 16 groups, test 4 groups) with realistic lengths
    grpo_data_path = smoke_dir / "grpo_train.jsonl"
    with open(grpo_data_path, "w") as f:
        for i in range(20):
            prompt_msgs = [
                {
                    "role": "user",
                    "content": (
                        f"Group #{i}: Self-WSP diagnostic report for Gemma 4 26B-A4B (16 examples).\n"
                        f"Per-layer profile:\n{diag_table}\n\n"
                        "Write a gradient-free Python script compiling a surgical PEFT LoRA."
                    ),
                }
            ]
            comps = [[{"role": "assistant", "content": _make_sample_code(k)}] for k in range(4)]
            rewards = [0.12, 0.05, 0.0, -0.08]
            f.write(json.dumps({"prompt": prompt_msgs, "completions": comps, "rewards": rewards}) + "\n")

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
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "loss_type": "grpo",
        "advantage_method": "z_norm",
        "kl_beta": 0.04,
        "use_chunked_grpo_logprobs": True,
        "initial_min_log_prob": -0.5,
        "max_prompt_length": 2048,
        "max_completion_length": 1024,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "max_steps": 6,
        "learning_rate": 1.0e-5,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 1,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "output_dir": str(grpo_out),
        "save_strategy": "steps",
        "save_steps": 6,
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

    print("=== STAGE 2: Running Halo Offline GRPO Warm-Start from SFT Adapter (6 steps) ===", flush=True)
    subprocess.run(
        ["python", "/root/self_wsp/train_offline_grpo_from_sft.py", str(grpo_cfg_path)],
        cwd="/workspace",
        env=env,
        check=True,
    )

    grpo_ckpt = grpo_out / "checkpoint-6"
    assert (grpo_ckpt / "adapter_model.safetensors").is_file(), f"Missing GRPO adapter at {grpo_ckpt}"
    report["stage2_offline_grpo"] = json.loads(verify_json.read_text())
    report["stage2_offline_grpo"]["ckpt_dir"] = str(grpo_ckpt)
    print("Stage 2 Offline GRPO verification:", json.dumps(report["stage2_offline_grpo"], indent=2), flush=True)

    (smoke_dir / "p0b_train_report.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.function(
    image=vllm_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=25 * 60,
)
def run_p0b_vllm_verify(grpo_ckpt_dir: str, sft_ckpt_dir: str) -> dict:
    import subprocess
    import time
    import urllib.error
    import urllib.request

    from huggingface_hub import snapshot_download

    snapshot_dir = str(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    work_dir = Path("/mnt/halo/p0b_smoke")
    vllm_log = work_dir / "vllm_p0b.log"
    vllm_cmd = [
        "vllm",
        "serve",
        snapshot_dir,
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
    log_f = open(vllm_log, "w")
    proc = subprocess.Popen(vllm_cmd, stdout=log_f, stderr=subprocess.STDOUT)

    def _http_json(method: str, url: str, payload: dict | None = None, timeout: float = 60.0):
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

    out: dict = {"vllm_image": VLLM_IMAGE_TAG}
    try:
        t0 = time.perf_counter()
        healthy = False
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited early ({proc.returncode})")
            try:
                st, _ = _http_json("GET", "http://127.0.0.1:8000/health", timeout=3.0)
                if st == 200:
                    healthy = True
                    break
            except Exception:
                pass
            time.sleep(2.0)
        if not healthy:
            raise RuntimeError("vLLM did not become healthy")
        out["vllm_boot_seconds"] = round(time.perf_counter() - t0, 1)

        def _query(model_name: str) -> dict:
            st, body = _http_json(
                "POST",
                "http://127.0.0.1:8000/v1/completions",
                {
                    "model": model_name,
                    "prompt": PROBE_TEXT,
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "logprobs": 5,
                },
            )
            if st != 200 or not isinstance(body, dict):
                return {"status": st, "error": body}
            ch = body["choices"][0]
            return {
                "status": 200,
                "text": ch["text"],
                "top_logprobs": {k: round(v, 4) for k, v in ch["logprobs"]["top_logprobs"][0].items()},
            }

        out["base"] = _query("gemma4-base")
        for label, adir in (("sft_adapter", sft_ckpt_dir), ("grpo_adapter", grpo_ckpt_dir)):
            st_l, body_l = _http_json(
                "POST",
                "http://127.0.0.1:8000/v1/load_lora_adapter",
                {"lora_name": label, "lora_path": adir},
            )
            entry = {"load_status": st_l, "load_body": body_l}
            if st_l == 200:
                entry["response"] = _query(label)
                base_lp = out["base"]["top_logprobs"]
                adap_lp = entry["response"]["top_logprobs"]
                shared = set(base_lp) & set(adap_lp)
                entry["max_shared_lp_diff_vs_base"] = (
                    round(max(abs(base_lp[k] - adap_lp[k]) for k in shared), 4) if shared else None
                )
                entry["changed_text_vs_base"] = entry["response"]["text"] != out["base"]["text"]
                _http_json("POST", "http://127.0.0.1:8000/v1/unload_lora_adapter", {"lora_name": label})
            out[label] = entry
        if "response" in out.get("sft_adapter", {}) and "response" in out.get("grpo_adapter", {}):
            s_lp = out["sft_adapter"]["response"]["top_logprobs"]
            g_lp = out["grpo_adapter"]["response"]["top_logprobs"]
            shared = set(s_lp) & set(g_lp)
            out["grpo_vs_sft_max_shared_lp_diff"] = (
                round(max(abs(s_lp[k] - g_lp[k]) for k in shared), 4) if shared else None
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()
        (work_dir / "p0b_vllm_report.json").write_text(json.dumps(out, indent=2))
        volume.commit()

    return out


@app.local_entrypoint()
def main() -> None:
    train_res = run_p0b_train.remote()
    sft_dir = train_res["stage1_sft"]["ckpt_dir"]
    grpo_dir = train_res["stage2_offline_grpo"]["ckpt_dir"]
    vllm_res = run_p0b_vllm_verify.remote(grpo_ckpt_dir=grpo_dir, sft_ckpt_dir=sft_dir)

    full = {"train": train_res, "vllm_verify": vllm_res}
    out_path = Path(__file__).resolve().parent / "p0b_report.json"
    out_path.write_text(json.dumps(full, indent=2))
    print(f"\n=== P0-B COMPLETE -> {out_path} ===")
    g = train_res["stage2_offline_grpo"]
    print(f"  Step-0 tensor max_abs_diff vs SFT : {g['step0_tensor_parity']['max_abs_diff']:.6f}")
    print(f"  Step-0 disabled vs base max_diff  : {g['step0_disabled_vs_base_max_diff']:.6f}")
    print(f"  Step-0 adapted vs base max_diff   : {g['step0_adapted_vs_base_max_diff']:.6f}")
    print(f"  Post-GRPO disabled vs base diff   : {g['post_disabled_vs_base_max_diff']:.6f}")
    print(f"  Post-GRPO adapted vs SFT diff     : {g['post_adapted_vs_step0_max_diff']:.6f}")
    print(f"  Peak VRAM (GiB) / sec per step    : {g['peak_vram_gib']} GiB / {g['sec_per_step']} s")
    print(f"  vLLM GRPO load status / lp diff   : {vllm_res['grpo_adapter']['load_status']} / {vllm_res['grpo_adapter'].get('max_shared_lp_diff_vs_base')}")
