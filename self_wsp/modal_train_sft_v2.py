"""Phase 2A Step 2: Train Self-WSP Surgeon SFT v2 in Halo (1x B200, W&B ON) with Strict Retention Gates.

Implements ALL Codex Phase 2A training hygiene rules (DESIGN_RFC.md 2026-12-07 04:33 UTC):
  - ZERO row duplication.
  - Explicit episode-level `DatasetDict({"train": ..., "test": ...})` saved to disk and passed to Halo
    with `test_size` UNSET so Halo preserves our exact train/val split without leakage!
  - Pre-training exact Gemma 4 tokenization audit measuring unique rows, prompt tokens, supervised
    completion tokens, and `<= max_length` retention per regime, per family, AND per OpenRouter teacher.
  - Hard fail-closed assertion if ANY regime/family drops rows or loses > 0% examples to `max_length=8192`.
  - Reports exact supervised completion-token share of `general_replay` vs Self-WSP regimes.

Run from repo root:
    PYTHONPATH=. MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_train_sft_v2.py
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


app = modal.App("self-wsp-train-sft-v2")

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
    timeout=30 * 60,
)
def run_sft_v2_train(
    num_epochs: int = 3,
    learning_rate: float = 6.0e-5,
    max_length: int = 8192,
    run_name: str = "self-wsp-sft-v2-openrouter-8k-r64",
    max_noop_train: int = 99,
    ckpt_subdir: str = "surgeon_sft_v2_ckpt",
) -> dict:
    import shutil
    import subprocess
    import time
    from collections import defaultdict

    import torch
    import yaml
    from datasets import Dataset, DatasetDict
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    root = Path("/mnt/halo/sft_v2_or_clean")
    train_p = root / "sft_v2_train.jsonl"
    val_p = root / "sft_v2_val.jsonl"
    assert train_p.is_file() and val_p.is_file(), f"Missing {train_p} or {val_p}"

    train_rows = [json.loads(ln) for ln in train_p.read_text().splitlines() if ln.strip()]
    val_rows = [json.loads(ln) for ln in val_p.read_text().splitlines() if ln.strip()]
    if max_noop_train < 99:
        # Balance unique rows WITHOUT duplication: keep ALL unique specs & compile_c1, cap noop cleanly
        spec_r = [r for r in train_rows if r.get("regime") == "spec_micro_lora"]
        c1_r = [r for r in train_rows if r.get("action") == "compile_c1"]
        noop_r = [r for r in train_rows if r.get("action") == "noop"]
        # Keep diverse NO-OP across all 3 families (clean_factual, gsm_sym_p2, math500)
        by_fam_n: dict[str, list[dict]] = defaultdict(list)
        for r in noop_r:
            by_fam_n[r.get("family", "")].append(r)
        noop_sel: list[dict] = []
        idx_f = 0
        fams_n = sorted(by_fam_n.keys())
        while len(noop_sel) < max_noop_train and any(by_fam_n.values()):
            f = fams_n[idx_f % len(fams_n)]
            if by_fam_n[f]:
                noop_sel.append(by_fam_n[f].pop(0))
            idx_f += 1
        replay_r = [r for r in train_rows if r.get("regime") == "replay"][:16]
        train_rows = spec_r + c1_r + noop_sel + replay_r
        print(f"[Balanced Unique Filter] train={len(train_rows)} (spec={len(spec_r)}, c1={len(c1_r)}, noop={len(noop_sel)}, replay={len(replay_r)})", flush=True)

    # Verify zero ID overlap and zero duplicate IDs!
    tr_ids = [r["id"] for r in train_rows]
    va_ids = [r["id"] for r in val_rows]
    assert len(tr_ids) == len(set(tr_ids)), "Duplicate episode IDs in train_rows!"
    assert len(va_ids) == len(set(va_ids)), "Duplicate episode IDs in val_rows!"
    assert len(set(tr_ids) & set(va_ids)) == 0, "Episode ID overlap between train and val!"

    snapshot_dir = str(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    tok = AutoTokenizer.from_pretrained(snapshot_dir)

    # ------------------------------------------------------------------
    # STRICT PRE-TRAINING TOKENIZATION & RETENTION AUDIT (by regime, family, teacher!)
    # ------------------------------------------------------------------
    def _audit_split(rows: list[dict], split_name: str) -> dict:
        by_reg = defaultdict(lambda: {"rows": 0, "retained": 0, "prompt_toks": 0, "comp_toks": 0, "max_tot": 0})
        by_fam = defaultdict(lambda: {"rows": 0, "retained": 0, "comp_toks": 0})
        by_tch = defaultdict(lambda: {"rows": 0, "retained": 0, "comp_toks": 0})
        total_comp_toks = 0
        dropped_ids = []
        for r in rows:
            msgs = r["messages"]
            full_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False, enable_thinking=False)
            pref_ids = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True, enable_thinking=False)
            if hasattr(full_ids, "input_ids"):
                full_ids = full_ids["input_ids"]
                if full_ids and isinstance(full_ids[0], list):
                    full_ids = full_ids[0]
            if hasattr(pref_ids, "input_ids"):
                pref_ids = pref_ids["input_ids"]
                if pref_ids and isinstance(pref_ids[0], list):
                    pref_ids = pref_ids[0]
            tot = len(full_ids)
            pt = len(pref_ids)
            ct = max(0, tot - pt)
            ok = tot <= max_length
            if not ok:
                dropped_ids.append((r["id"], tot))
            reg = r.get("regime", "unknown")
            fam = r.get("family", "unknown")
            tch = r.get("teacher_requested", "unknown")
            by_reg[reg]["rows"] += 1
            by_reg[reg]["prompt_toks"] += pt
            by_reg[reg]["comp_toks"] += ct
            by_reg[reg]["max_tot"] = max(by_reg[reg]["max_tot"], tot)
            by_fam[fam]["rows"] += 1
            by_fam[fam]["comp_toks"] += ct
            by_tch[tch]["rows"] += 1
            by_tch[tch]["comp_toks"] += ct
            if ok:
                by_reg[reg]["retained"] += 1
                by_fam[fam]["retained"] += 1
                by_tch[tch]["retained"] += 1
                total_comp_toks += ct
        comp_share = {k: round(v["comp_toks"] / max(total_comp_toks, 1), 4) for k, v in by_reg.items()}
        return {
            "split": split_name,
            "n_rows": len(rows),
            "n_dropped_over_max_length": len(dropped_ids),
            "dropped_ids": dropped_ids,
            "total_supervised_comp_tokens": total_comp_toks,
            "comp_token_share_by_regime": comp_share,
            "by_regime": dict(by_reg),
            "by_family": dict(by_fam),
            "by_teacher": dict(by_tch),
        }

    tr_audit = _audit_split(train_rows, "train")
    va_audit = _audit_split(val_rows, "val")
    print(f"[Token Audit TRAIN] rows={tr_audit['n_rows']}, dropped={tr_audit['n_dropped_over_max_length']}, comp_share={tr_audit['comp_token_share_by_regime']}", flush=True)
    print(f"[Token Audit VAL  ] rows={va_audit['n_rows']}, dropped={va_audit['n_dropped_over_max_length']}", flush=True)
    assert tr_audit["n_dropped_over_max_length"] == 0, f"Train rows exceed max_length={max_length}: {tr_audit['dropped_ids']}"
    assert va_audit["n_dropped_over_max_length"] == 0, f"Val rows exceed max_length={max_length}: {va_audit['dropped_ids']}"

    # Save explicit DatasetDict so Halo uses EXACTLY our train/test split (NO test_size re-split!)
    ds_dir = root / "hf_dataset_explicit"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    ds_dict = DatasetDict({
        "train": Dataset.from_list([{"messages": r["messages"]} for r in train_rows]),
        "test": Dataset.from_list([{"messages": r["messages"]} for r in val_rows]),
    })
    ds_dict.save_to_disk(str(ds_dir))

    sft_out = root / ckpt_subdir
    if sft_out.exists():
        shutil.rmtree(sft_out)
    sft_out.mkdir(parents=True, exist_ok=True)

    sft_cfg = {
        "model_name_or_path": snapshot_dir,
        "attn_implementation": "sdpa",
        "moe_balancing": "none",
        "expert_parallel_size": 1,
        "dataset": [str(ds_dir)],
        "conversation_field": "messages",
        "project_name": "halo-self-wsp",
        "use_peft": True,
        "lora_r": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.05,
        "lora_target_modules": SURGEON_LORA_REGEX,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "num_train_epochs": num_epochs,
        "max_length": max_length,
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
    cfg_path = root / "surgeon_sft_v2.yaml"
    cfg_path.write_text(yaml.safe_dump(sft_cfg, sort_keys=False))

    t0 = time.perf_counter()
    print(f"=== Launching Halo SFT v2 ({len(train_rows)} train / {len(val_rows)} val, 8K context, W&B ON) ===", flush=True)
    subprocess.run(["python", "/workspace/scripts/training/sft.py", str(cfg_path)], cwd="/workspace", check=True)
    wall_s = round(time.perf_counter() - t0, 2)

    ckpts = sorted(
        [p for p in sft_out.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    assert ckpts, f"No checkpoints found in {sft_out}"
    latest_ckpt = ckpts[-1]
    final_dir = sft_out / "final_adapter"
    if final_dir.exists():
        shutil.rmtree(final_dir)
    shutil.copytree(latest_ckpt, final_dir)

    st = load_file(str(final_dir / "adapter_model.safetensors"))
    keys = sorted(st.keys())
    b_norms = [float(st[k].float().norm().item()) for k in keys if "lora_B" in k]
    loss_curve, eval_curve = [], []
    ts_p = latest_ckpt / "trainer_state.json"
    if ts_p.is_file():
        for h in json.loads(ts_p.read_text()).get("log_history", []):
            if "loss" in h:
                loss_curve.append({"step": h.get("step"), "loss": round(float(h["loss"]), 4), "acc": round(float(h.get("mean_token_accuracy", 0.0)), 4)})
            if "eval_loss" in h:
                eval_curve.append({"step": h.get("step"), "eval_loss": round(float(h["eval_loss"]), 4), "eval_acc": round(float(h.get("eval_mean_token_accuracy", 0.0)), 4)})

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "run_name": run_name,
        "wandb_project": "halo-self-wsp",
        "max_length": max_length,
        "learning_rate": learning_rate,
        "num_epochs": num_epochs,
        "wall_seconds": wall_s,
        "final_adapter_dir": str(final_dir),
        "num_tensors": len(keys),
        "attn_tensors": sum(1 for k in keys if ".self_attn." in k),
        "dense_mlp_tensors": sum(1 for k in keys if ".mlp." in k),
        "vision_keys": [k for k in keys if "vision" in k],
        "expert_keys": [k for k in keys if "expert" in k],
        "trainable_params": sum(int(t.numel()) for t in st.values()),
        "min_lora_B_norm": round(min(b_norms), 6) if b_norms else 0.0,
        "max_lora_B_norm": round(max(b_norms), 6) if b_norms else 0.0,
        "train_token_audit": tr_audit,
        "val_token_audit": va_audit,
        "loss_curve": loss_curve,
        "eval_curve": eval_curve,
    }
    (root / "sft_v2_train_report.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.local_entrypoint()
def main(
    num_epochs: int = 3,
    learning_rate: float = 6.0e-5,
    run_name: str = "self-wsp-sft-v2-openrouter-8k-r64",
    max_noop_train: int = 99,
    ckpt_subdir: str = "surgeon_sft_v2_ckpt",
) -> None:
    rep = run_sft_v2_train.remote(
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        run_name=run_name,
        max_noop_train=max_noop_train,
        ckpt_subdir=ckpt_subdir,
    )
    tag = ckpt_subdir.replace("surgeon_", "")
    out_p = Path(__file__).resolve().parent / f"{tag}_train_report.json"
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n=== SURGEON SFT V2 TRAIN COMPLETE -> {out_p} ===")
    print(f"  Adapter dir      : {rep['final_adapter_dir']}")
    print(f"  Tensors / params : {rep['attn_tensors']}+{rep['dense_mlp_tensors']}={rep['num_tensors']} ({rep['trainable_params']/1e6:.1f}M params)")
    print(f"  Token share      : {rep['train_token_audit']['comp_token_share_by_regime']}")
    if rep["loss_curve"]:
        print(f"  Train loss       : {rep['loss_curve'][0]['loss']} -> {rep['loss_curve'][-1]['loss']}")
    if rep["eval_curve"]:
        print(f"  Explicit val loss: {rep['eval_curve'][-1]}")
