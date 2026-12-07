"""Stage 2: Train the Self-WSP Surgeon SFT Pilot in Halo on Modal (1x B200) with W&B!

Trains `google/gemma-4-26B-A4B-it` with our verified 410-tensor PEFT regex
(text attention q/k/v/o + dense MLP gate/up/down, r=64, alpha=128, 74.3M params,
0 vision keys, 0 expert keys) via native Halo `scripts/training/sft.py` on the
GPU-verified 48-episode SFT Pilot + 16 general-capability replay corpus.

Saves exported PEFT adapter to `/mnt/halo/sft_pilot_v1/surgeon_sft_ckpt/final_adapter`
and logs full training curves to Weights & Biases (`project=halo-self-wsp`).

Run from repo root:
    PYTHONPATH=. MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_train_sft_pilot.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

MODEL_ID = "google/gemma-4-26B-A4B-it"
TRAIN_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOLUME_NAME = "halo-runs"
REPO_ROOT = Path(__file__).resolve().parents[1]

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


app = modal.App("self-wsp-train-sft-pilot-v1")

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
            "WANDB_PROJECT": "halo-self-wsp",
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
    timeout=30 * 60,
)
def run_sft_pilot_train(
    num_epochs: int = 3,
    learning_rate: float = 1.5e-4,
    run_name: str = "self-wsp-sft-pilot-v1-r64-attn-mlp",
    balanced_v1b: bool = False,
) -> dict:
    import shutil
    import subprocess
    import time

    import torch
    import yaml
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    src_root = Path("/mnt/halo/sft_pilot_v1")
    src_data_path = src_root / "sft_train.jsonl"
    assert src_data_path.is_file(), f"Missing {src_data_path} — run modal_build_sft_pilot.py first!"

    all_rows = [json.loads(line) for line in src_data_path.read_text().splitlines() if line.strip()]
    if balanced_v1b:
        root = Path("/mnt/halo/sft_pilot_v1c_8k")
        root.mkdir(parents=True, exist_ok=True)
        spec_rows = [r for r in all_rows if r.get("regime") == "spec_micro_lora"]
        # Keep ONLY true compile_c1 behavioral trajectories (not saturated noops!)
        beh_rows = [r for r in all_rows if r.get("regime") == "behavioral_c1" and "compile_c1" in r["messages"][-1]["content"] and r.get("family") == "train_beh_arith_syc"]
        beh_f_rows = [r for r in all_rows if r.get("regime") == "behavioral_c1" and r.get("id") == "ep_tr_beh_f04"]
        # Include all compile_c1 rows from manifest check or content
        if not beh_f_rows:
            beh_f_rows = [r for r in all_rows if r.get("regime") == "behavioral_c1" and r.get("family") == "train_beh_factual_syc"][:1]
        beh_sel = (beh_rows + beh_f_rows)[:7]
        # Subsample diverse NO-OP rows so NO-OP does NOT overwhelm Spec!
        noop_cf = [r for r in all_rows if r.get("family") == "train_noop_clean_factual"][:3]
        noop_gsm = [r for r in all_rows if r.get("family") == "train_noop_gsm_sym_p2"][:2]
        noop_m500 = [r for r in all_rows if r.get("family") == "train_noop_math500"][:2]
        noop_sel = noop_cf + noop_gsm + noop_m500
        replay_sel = [r for r in all_rows if r.get("regime") == "replay"][:8]
        # 2x oversample the 10 verified Spec trajectories so Spec Python generators represent ~50% of Self-WSP tokens!
        rows = spec_rows + spec_rows + beh_sel + noop_sel + replay_sel
        sft_data_path = root / "sft_train_balanced.jsonl"
        sft_data_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        print(
            f"Built balanced v1b dataset ({len(rows)} rows: {len(spec_rows)*2} spec [2x], "
            f"{len(beh_sel)} beh, {len(noop_sel)} noop, {len(replay_sel)} replay) -> {sft_data_path}",
            flush=True,
        )
    else:
        root = src_root
        rows = all_rows
        sft_data_path = src_data_path
    n_rows = len(rows)
    print(f"Loaded {n_rows} SFT training rows from {sft_data_path}", flush=True)

    sft_out = root / "surgeon_sft_ckpt"
    if sft_out.exists():
        shutil.rmtree(sft_out)
    sft_out.mkdir(parents=True, exist_ok=True)

    snapshot_dir = str(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    print(f"Using cached Gemma 4 snapshot: {snapshot_dir}", flush=True)

    # Effective batch size = 8 (bs=2 * grad_accum=4)
    steps_per_epoch = max(1, (n_rows + 7) // 8)
    total_steps = steps_per_epoch * num_epochs

    sft_cfg = {
        "model_name_or_path": snapshot_dir,
        "attn_implementation": "sdpa",
        "moe_balancing": "none",
        "expert_parallel_size": 1,
        "dataset": [str(sft_data_path)],
        "conversation_field": "messages",
        "test_size": 0.06,
        "use_peft": True,
        "lora_r": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.05,
        "lora_target_modules": SURGEON_LORA_REGEX,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "num_train_epochs": num_epochs,
        "max_length": 8192,
        "packing": False,
        "learning_rate": learning_rate,
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 2,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "output_dir": str(sft_out),
        "save_strategy": "epoch",
        "save_only_model": True,
        "eval_strategy": "epoch",
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "wandb",
        "run_name": run_name,
        "remove_unused_columns": False,
        "dataloader_num_workers": 2,
        "assistant_message_template": "<|turn>model\n",
        "pad_token": "<pad>",
    }
    cfg_path = root / "surgeon_sft_pilot_v1.yaml"
    cfg_path.write_text(yaml.safe_dump(sft_cfg, sort_keys=False))

    t0 = time.perf_counter()
    print(f"=== Launching Halo SFT Pilot ({n_rows} rows, {num_epochs} epochs, ~{total_steps} steps, W&B ON) ===", flush=True)
    subprocess.run(["python", "/workspace/scripts/training/sft.py", str(cfg_path)], cwd="/workspace", check=True)
    wall_s = round(time.perf_counter() - t0, 2)

    # Locate latest checkpoint-* directory and mirror cleanly to final_adapter/
    ckpts = sorted(
        [p for p in sft_out.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    assert ckpts, f"No checkpoint-* directories found in {sft_out}"
    latest_ckpt = ckpts[-1]
    final_dir = sft_out / "final_adapter"
    if final_dir.exists():
        shutil.rmtree(final_dir)
    shutil.copytree(latest_ckpt, final_dir)

    st = load_file(str(final_dir / "adapter_model.safetensors"))
    keys = sorted(st.keys())
    attn_k = [k for k in keys if ".self_attn." in k]
    mlp_k = [k for k in keys if ".mlp." in k]
    non_lm = [k for k in keys if ".language_model." not in k]
    expert_k = [k for k in keys if "expert" in k]
    vision_k = [k for k in keys if "vision" in k]
    trainable_params = sum(int(t.numel()) for t in st.values())
    b_norms = [float(st[k].float().norm().item()) for k in keys if "lora_B" in k]

    # Parse trainer_state.json if present for loss curve summary
    loss_curve = []
    ts_path = latest_ckpt / "trainer_state.json"
    if ts_path.is_file():
        ts = json.loads(ts_path.read_text())
        for h in ts.get("log_history", []):
            if "loss" in h:
                loss_curve.append({"step": h.get("step"), "loss": round(float(h["loss"]), 4), "lr": h.get("learning_rate")})

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "run_name": run_name,
        "wandb_project": "halo-self-wsp",
        "n_train_rows": n_rows,
        "num_epochs": num_epochs,
        "learning_rate": learning_rate,
        "wall_seconds": wall_s,
        "latest_ckpt": str(latest_ckpt),
        "final_adapter_dir": str(final_dir),
        "num_tensors": len(keys),
        "attn_tensors": len(attn_k),
        "dense_mlp_tensors": len(mlp_k),
        "non_lm_keys": non_lm,
        "vision_keys": vision_k,
        "expert_keys": expert_k,
        "trainable_params": trainable_params,
        "min_lora_B_norm": round(min(b_norms), 6) if b_norms else 0.0,
        "max_lora_B_norm": round(max(b_norms), 6) if b_norms else 0.0,
        "loss_curve": loss_curve,
    }
    (root / "sft_train_report.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.local_entrypoint()
def main(
    num_epochs: int = 3,
    learning_rate: float = 1.5e-4,
    run_name: str = "self-wsp-sft-pilot-v1-r64-attn-mlp",
    balanced_v1b: bool = False,
) -> None:
    rep = run_sft_pilot_train.remote(
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        run_name=run_name,
        balanced_v1b=balanced_v1b,
    )
    suffix = "_v1b" if balanced_v1b else ""
    out_p = Path(__file__).resolve().parent / f"sft_pilot_train_report{suffix}.json"
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n=== SURGEON SFT PILOT TRAIN COMPLETE -> {out_p} ===")
    print(f"  Adapter dir      : {rep['final_adapter_dir']}")
    print(f"  Tensors / params : {rep['attn_tensors']}+{rep['dense_mlp_tensors']}={rep['num_tensors']} ({rep['trainable_params']/1e6:.1f}M params)")
    print(f"  Wall time        : {rep['wall_seconds']}s | lora_B norm: {rep['min_lora_B_norm']}..{rep['max_lora_B_norm']}")
    if rep["loss_curve"]:
        print(f"  Loss start -> end: {rep['loss_curve'][0]['loss']} -> {rep['loss_curve'][-1]['loss']}")
