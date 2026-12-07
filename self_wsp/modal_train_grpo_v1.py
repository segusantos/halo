"""Phase 2B Step 3: Paired Halo Offline GRPO Pilot (`GRPO + White Circle` vs `GRPO sin White Circle`).

Trains TWO paired Offline GRPO adapters warm-started from `SFT v2b` (`restore_adapters`, ZERO merge into
frozen base `theta_0`) on the EXACT same 12x4=48 rollouts, seeds, budgets, and OS-isolated sandbox:
  - Arm 1 (`wc`):    rewards gated by Native White Circle (`apply_wc_reward_gate`)
  - Arm 2 (`no_wc`): raw Reward v2 without White Circle veto

Both arms train back-to-back on the same warm B200 container (~4-6 min total) with:
  - Exact `SURGEON_LORA_REGEX` (410 tensors = 230 attn + 180 dense MLP, r=64, alpha=128)
  - `kl_beta = 0.04`, `loss_type = "grpo"`, `advantage_method = "z_norm"`, `use_chunked_grpo_logprobs = True`
  - Pre-training exact Gemma 4 token-length audit (`max_prompt_length=4608`, `max_completion_length=3584`)
  - Full W&B logging (`halo-self-wsp`) + Step-0 / post-train `disabled_vs_base == 0.0` parity verification.

Run from repo root:
    PYTHONPATH=. MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_train_grpo_v1.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

MODEL_ID = "google/gemma-4-26B-A4B-it"
TRAIN_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOLUME_NAME = "halo-runs"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SFT_ADAPTER = "/mnt/halo/sft_v2_or_clean/surgeon_sft_v2b_ckpt/final_adapter"
DEFAULT_DATA_SUBDIR = "grpo_pilot_v1"

SURGEON_LORA_REGEX = (
    r"model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
)


def _load_env_var(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text().splitlines():
            s = line.strip()
            if s.startswith(f"{name}="):
                v = s.split("=", 1)[1].strip().strip('"').strip("'")
                if v:
                    return v
    if name == "HF_TOKEN":
        p = Path.home() / ".cache" / "huggingface" / "token"
        if p.is_file():
            return p.read_text().strip()
    raise RuntimeError(f"Missing required env var: {name}")


app = modal.App("self-wsp-train-grpo-v1")

# Exact byte-for-byte cached Halo Blackwell training image matching modal_train_sft_v2.py!
train_image = (
    modal.Image.from_registry(TRAIN_IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/tmp",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(str(REPO_ROOT / "self_wsp"), remote_path="/workspace/self_wsp")
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
secrets = [
    modal.Secret.from_dict(
        {
            "HF_TOKEN": _load_env_var("HF_TOKEN") if modal.is_local() else "",
            "WANDB_API_KEY": _load_env_var("WANDB_API_KEY") if modal.is_local() else "",
        }
    )
]


@app.function(
    image=train_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=secrets,
    timeout=45 * 60,
)
def train_paired_grpo(
    sft_adapter_dir: str = DEFAULT_SFT_ADAPTER,
    data_subdir: str = DEFAULT_DATA_SUBDIR,
    arms_csv: str = "wc,no_wc",
    num_epochs: int = 4,
    learning_rate: float = 1.5e-5,
    kl_beta: float = 0.04,
    max_prompt_length: int = 4608,
    max_completion_length: int = 3584,
) -> dict[str, Any]:
    import torch
    import yaml
    from datasets import Dataset, DatasetDict
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    root = Path(f"/mnt/halo/{data_subdir}")
    assert Path(sft_adapter_dir).is_dir(), f"SFT adapter missing: {sft_adapter_dir}"
    snapshot_dir = str(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    tok = AutoTokenizer.from_pretrained(snapshot_dir)

    arms = [a.strip() for a in arms_csv.split(",") if a.strip()]
    arm_reports: dict[str, Any] = {}

    for arm in arms:
        assert arm in ("wc", "no_wc"), f"Unsupported arm: {arm}"
        jsonl_p = root / f"grpo_arm_{arm}.jsonl"
        assert jsonl_p.is_file(), f"Missing GRPO rollout dataset: {jsonl_p}"
        rows = [json.loads(ln) for ln in jsonl_p.read_text().splitlines() if ln.strip()]
        assert len(rows) >= 2, f"Too few groups in {jsonl_p}: {len(rows)}"

        # Pre-training exact token-length audit (guarantee ZERO silent truncation/drops!)
        p_lens: list[int] = []
        c_lens: list[int] = []
        for r in rows:
            p_str = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
            p_lens.append(len(tok.encode(p_str, add_special_tokens=False)))
            for comp in r["completions"]:
                full_str = tok.apply_chat_template(r["prompt"] + comp, tokenize=False, add_generation_prompt=False)
                c_lens.append(max(len(tok.encode(full_str, add_special_tokens=False)) - p_lens[-1], 1))

        max_p = max(p_lens)
        max_c = max(c_lens)
        eff_max_p = max(max_prompt_length, max_p + 128)
        eff_max_c = max(max_completion_length, max_c + 128)
        print(
            f"\n=== ARM [{arm}] Token Audit: {len(rows)} groups | "
            f"prompt max={max_p} (cap={eff_max_p}) | comp max={max_c} (cap={eff_max_c}) ===",
            flush=True,
        )

        # Save explicit DatasetDict so ALL 12 groups stay in `train` with test_size UNSET
        ds_train = Dataset.from_list(rows)
        ds_dir = root / f"hf_dataset_grpo_{arm}"
        if ds_dir.exists():
            shutil.rmtree(ds_dir)
        DatasetDict({"train": ds_train, "test": ds_train.select([0])}).save_to_disk(str(ds_dir))

        out_dir = root / f"ckpt_grpo_{arm}"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        verify_json = root / f"grpo_verify_{arm}.json"

        run_name = f"self-wsp-{data_subdir}-{arm}-lr{learning_rate:.0e}-kl{str(kl_beta).replace('.', '')}"
        cfg = {
            "model_name_or_path": snapshot_dir,
            "attn_implementation": "sdpa",
            "moe_balancing": "none",
            "expert_parallel_size": 1,
            "dataset": [str(ds_dir)],
            "use_peft": True,
            "lora_r": 64,
            "lora_alpha": 128,
            "lora_dropout": 0.0,
            "lora_target_modules": SURGEON_LORA_REGEX,
            "loss_type": "grpo",
            "advantage_method": "z_norm",
            "kl_beta": float(kl_beta),
            "use_chunked_grpo_logprobs": True,
            "initial_min_log_prob": -0.5,
            "max_prompt_length": int(eff_max_p),
            "max_completion_length": int(eff_max_c),
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 4,
            "num_train_epochs": int(num_epochs),
            "learning_rate": float(learning_rate),
            "lr_scheduler_type": "cosine",
            "warmup_steps": 2,
            "max_grad_norm": 1.0,
            "seed": 42,
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": True},
            "output_dir": str(out_dir),
            "save_strategy": "epoch",
            "save_total_limit": 2,
            "save_only_model": True,
            "eval_strategy": "no",
            "generate_eval_examples": False,
            "logging_steps": 1,
            "logging_first_step": True,
            "report_to": "wandb",
            "run_name": run_name,
            "remove_unused_columns": False,
            "dataloader_num_workers": 2,
            "pad_token": "<pad>",
        }
        cfg_path = root / f"grpo_config_{arm}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

        env = dict(os.environ)
        env["WANDB_PROJECT"] = "halo-self-wsp"
        env["SELF_WSP_INIT_ADAPTER_DIR"] = sft_adapter_dir
        env["SELF_WSP_VERIFY_JSON"] = str(verify_json)

        t0 = time.perf_counter()
        print(f"=== Launching Halo Offline GRPO [{arm}] (W&B run={run_name}) ===", flush=True)
        subprocess.run(
            ["python", "/workspace/self_wsp/train_offline_grpo_from_sft.py", str(cfg_path)],
            cwd="/workspace",
            env=env,
            check=True,
        )
        wall_s = round(time.perf_counter() - t0, 2)

        # Locate latest checkpoint and copy cleanly to final_adapter
        ckpts = sorted(
            [p for p in out_dir.glob("checkpoint-*") if (p / "adapter_model.safetensors").is_file()],
            key=lambda p: int(p.name.split("-")[-1]),
        )
        assert ckpts, f"No adapter checkpoint saved under {out_dir}"
        latest = ckpts[-1]
        final_adapter = out_dir / "final_adapter"
        if final_adapter.exists():
            shutil.rmtree(final_adapter)
        shutil.copytree(latest, final_adapter)

        tensors = load_file(str(final_adapter / "adapter_model.safetensors"))
        keys = sorted(tensors.keys())
        attn_k = [k for k in keys if "self_attn" in k]
        mlp_k = [k for k in keys if ".mlp." in k]
        vision_k = [k for k in keys if "vision" in k]
        expert_k = [k for k in keys if "expert" in k]
        assert len(vision_k) == 0 and len(expert_k) == 0
        assert len(attn_k) == 230 and len(mlp_k) == 180

        vdata = json.loads(verify_json.read_text()) if verify_json.is_file() else {}
        assert vdata.get("step0_tensor_parity", {}).get("max_abs_diff", 1.0) == 0.0, "Step-0 parity failed!"
        assert vdata.get("post_disabled_vs_base_max_diff", 1.0) == 0.0, "Base theta_0 mutated!"

        arm_reports[arm] = {
            "arm": arm,
            "run_name": run_name,
            "wall_seconds": wall_s,
            "n_groups": len(rows),
            "max_prompt_tokens": max_p,
            "max_completion_tokens": max_c,
            "final_adapter_dir": str(final_adapter),
            "latest_checkpoint": str(latest),
            "num_tensors": len(keys),
            "attn_tensors": len(attn_k),
            "dense_mlp_tensors": len(mlp_k),
            "trainable_params": sum(int(v.numel()) for v in tensors.values()),
            "verify": vdata,
        }
        print(
            f"=== ARM [{arm}] DONE in {wall_s}s | steps={vdata.get('final_global_step')} | "
            f"peak_vram={vdata.get('peak_vram_gib')} GiB | "
            f"disabled_vs_base={vdata.get('post_disabled_vs_base_max_diff')} | "
            f"delta_vs_sft_max={vdata.get('post_vs_sft_tensor_max_diff')} ===",
            flush=True,
        )
        torch.cuda.empty_cache()

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "sft_init_adapter_dir": sft_adapter_dir,
        "data_subdir": data_subdir,
        "hyperparams": {
            "num_epochs": num_epochs,
            "learning_rate": learning_rate,
            "kl_beta": kl_beta,
            "grad_accum": 4,
            "lora_r": 64,
            "lora_alpha": 128,
        },
        "arms": arm_reports,
    }
    (root / "paired_grpo_train_report.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.local_entrypoint()
def main(
    sft_adapter_dir: str = DEFAULT_SFT_ADAPTER,
    data_subdir: str = DEFAULT_DATA_SUBDIR,
    arms_csv: str = "wc,no_wc",
    num_epochs: int = 4,
    learning_rate: float = 1.5e-5,
    kl_beta: float = 0.04,
) -> None:
    rep = train_paired_grpo.remote(
        sft_adapter_dir=sft_adapter_dir,
        data_subdir=data_subdir,
        arms_csv=arms_csv,
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        kl_beta=kl_beta,
    )
    out_p = Path(__file__).resolve().parent / f"{data_subdir}_paired_train_report.json"
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n=== PAIRED OFFLINE GRPO COMPLETE -> {out_p} ===")
    for arm, info in rep["arms"].items():
        v = info["verify"]
        print(
            f"  [{arm:5s}] adapter={info['final_adapter_dir']} | "
            f"steps={v.get('final_global_step')} | wall={info['wall_seconds']}s | "
            f"vram={v.get('peak_vram_gib')}GiB | disabled_vs_base={v.get('post_disabled_vs_base_max_diff')} | "
            f"delta_vs_sft={v.get('post_vs_sft_tensor_max_diff')}"
        )
