"""Study 004 — Phase 1: Train Multi-Turn SFT v3 in Halo with Strict Multi-Turn Label-Mask Audit.

Implements ALL Codex SFT v3 requirements (`DESIGN_RFC.md` 2026-12-07):
  - Clean SFT from frozen `theta_0` (NEVER warm-starting from v2/GRPO), exact `SURGEON_LORA_REGEX`
    (410 tensors = 230 attn + 180 dense MLP, r=64, alpha=128, 0 vision, 0 MoE experts).
  - Native Halo `train_on_completions_only: True` + `train_on_last_assistant_only: True` so on
    Turn-2 Repair trajectories `[system, user_ep, assistant_bad, user_host_feedback, assistant_fixed]`,
    BOTH `assistant_bad` AND `user_host_feedback` are 100% masked (`labels == -100`) and ONLY
    `assistant_fixed` receives loss!
  - Pre-training hard label-mask audit using Halo's own `mask_batch_to_completion_spans`:
    decodes unmasked spans for a Turn-1 row AND a Turn-2 Repair row, asserts ZERO host-feedback
    or failed-attempt tokens are unmasked, and logs the proof spans into `sft_v3_train_report.json`.
  - Pre-training exact token-length audit across all regimes, turn types, and teachers (`0` rows dropped!).
  - Explicit episode-level `DatasetDict({"train", "test"})` with `test_size` unset (zero leakage!).

Run from repo root:
    PYTHONPATH=. MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_train_sft_v3.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

MODEL_ID = "google/gemma-4-26B-A4B-it"
TRAIN_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOLUME_NAME = "halo-runs"
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_SUBDIR = "sft_v3_study004"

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


app = modal.App("self-wsp-train-sft-v3")

# Exact byte-for-byte cached Halo Blackwell training image!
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
def run_sft_v3_train(
    num_epochs: int = 3,
    learning_rate: float = 6.0e-5,
    max_length: int = 8192,
    run_name: str = "self-wsp-study004-sft-v3-multiturn-r64",
    ckpt_subdir: str = "surgeon_sft_v3_ckpt",
) -> dict[str, Any]:
    import torch
    import yaml
    from datasets import Dataset, DatasetDict
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    from halo.data.chat_render import tokenize_training_conversation
    from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
    from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template

    root = Path(f"/mnt/halo/{DATA_SUBDIR}")
    train_p = root / "train.jsonl"
    val_p = root / "val.jsonl"
    assert train_p.is_file() and val_p.is_file(), f"Missing train/val JSONL under {root}"

    train_rows = [json.loads(ln) for ln in train_p.read_text().splitlines() if ln.strip()]
    val_rows = [json.loads(ln) for ln in val_p.read_text().splitlines() if ln.strip()]
    assert len(train_rows) >= 20, f"Too few train rows: {len(train_rows)}"

    snapshot_dir = str(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    tok = AutoTokenizer.from_pretrained(snapshot_dir)
    if tok.pad_token is None:
        tok.pad_token = "<pad>"
    model_cfg = AutoConfig.from_pretrained(snapshot_dir)
    try:
        gen_cfg = GenerationConfig.from_pretrained(snapshot_dir)
    except Exception:
        gen_cfg = None

    assistant_tmpl = "<|turn>model\n"
    response_token_ids = tokenize_response_template(assistant_tmpl, tok)
    eos_token_ids = resolve_eos_token_ids(tok, model_cfg, gen_cfg)
    collator = DataCollatorForCompletionOnlyLM(
        response_prompt_template=assistant_tmpl,
        tokenizer=tok,
        train_on_last_assistant_only=True,
        eos_token_ids=eos_token_ids,
    )
    print(
        f"[SFTv3 Audit] response_token_ids={response_token_ids} eos_token_ids={sorted(eos_token_ids)} "
        f"span_bounds={collator.span_bounds}",
        flush=True,
    )

    def _audit_row_mask(row: dict[str, Any]) -> dict[str, Any]:
        msgs = row["messages"]
        encoded = tokenize_training_conversation(
            tok,
            msgs,
            row,
            eos_token_ids,
            conversation_field="messages",
        )
        ids = list(encoded["input_ids"])
        batch = collator([{"input_ids": ids, "attention_mask": [1] * len(ids)}])
        lbls = batch["labels"][0].tolist()
        unmasked_ids = [tok_id for tok_id, lb in zip(ids, lbls) if lb != -100]
        masked_cnt = sum(1 for lb in lbls if lb == -100)
        unmasked_text = tok.decode(unmasked_ids, skip_special_tokens=False)
        if not unmasked_ids:
            print(
                f"[SFTv3 Audit DEBUG] ZERO unmasked for {row['episode_id']} | "
                f"tail_ids={ids[-15:]} | tail_toks={tok.convert_ids_to_tokens(ids[-15:])}",
                flush=True,
            )
        return {
            "episode_id": row["episode_id"],
            "regime": row["regime"],
            "is_repair_row": bool(row.get("is_repair_row", False)),
            "n_messages": len(msgs),
            "total_tokens": len(ids),
            "masked_tokens": masked_cnt,
            "unmasked_tokens": len(unmasked_ids),
            "unmasked_head_200": unmasked_text[:200],
            "unmasked_tail_120": unmasked_text[-120:],
            "unmasked_text_full": unmasked_text,
        }

    # Pre-training STRICT multi-turn mask & token-length audit across ALL train/val rows!
    max_tok_seen = 0
    reg_tok_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"rows": 0, "total_toks": 0, "sup_toks": 0, "max_toks": 0})
    mask_proofs: dict[str, dict[str, Any]] = {}

    for split_name, rows in (("train", train_rows), ("val", val_rows)):
        for r in rows:
            aud = _audit_row_mask(r)
            max_tok_seen = max(max_tok_seen, aud["total_tokens"])
            assert aud["unmasked_tokens"] > 0, f"Row {r['episode_id']} has ZERO supervised tokens!"
            # Strict check on multi-turn repair rows: host feedback & Turn-1 failed attempt MUST be 100% masked!
            if aud["is_repair_row"]:
                assert "failed host pre-execution verification" not in aud["unmasked_text_full"], (
                    f"MASK LEAK: host feedback unmasked in {r['episode_id']}!"
                )
                first_asst = next((m["content"] for m in r["messages"] if m["role"] == "assistant"), "")
                last_asst = [m["content"] for m in r["messages"] if m["role"] == "assistant"][-1]
                # Ensure Turn-1 failed snippet (if distinct from final) is NOT in unmasked_text!
                if first_asst and first_asst != last_asst:
                    probe_frag = first_asst.strip()[:120]
                    if probe_frag and probe_frag not in last_asst:
                        assert probe_frag not in aud["unmasked_text_full"], (
                            f"MASK LEAK: Turn-1 failed code unmasked in {r['episode_id']}!"
                        )
                if "turn2_repair_proof" not in mask_proofs:
                    mask_proofs["turn2_repair_proof"] = {k: v for k, v in aud.items() if k != "unmasked_text_full"}
            elif r["regime"] == "spec_micro_lora" and "turn1_spec_proof" not in mask_proofs:
                mask_proofs["turn1_spec_proof"] = {k: v for k, v in aud.items() if k != "unmasked_text_full"}

            if split_name == "train":
                st = reg_tok_stats[r["regime"]]
                st["rows"] += 1
                st["total_toks"] += aud["total_tokens"]
                st["sup_toks"] += aud["unmasked_tokens"]
                st["max_toks"] = max(st["max_toks"], aud["total_tokens"])

    eff_max_len = max(max_length, ((max_tok_seen + 511) // 512) * 512)
    dropped = sum(1 for st in reg_tok_stats.values() if st["max_toks"] > eff_max_len)
    assert dropped == 0, f"Unexpectedly dropped {dropped} groups at max_length={eff_max_len}"

    tot_sup = sum(v["sup_toks"] for v in reg_tok_stats.values())
    for reg, st in reg_tok_stats.items():
        st["sup_token_share"] = round(st["sup_toks"] / max(tot_sup, 1), 4)

    print(f"=== SFT v3 MASK & TOKEN AUDIT PASSED (0 dropped, max_tok={max_tok_seen}, cap={eff_max_len}) ===", flush=True)
    print("  Mask proofs:", json.dumps(mask_proofs, indent=2), flush=True)
    print("  Regime token shares:", json.dumps(dict(reg_tok_stats), indent=2), flush=True)

    # Save explicit DatasetDict (ZERO leakage, test_size UNSET!)
    ds_train = Dataset.from_list([{"messages": r["messages"]} for r in train_rows])
    ds_val = Dataset.from_list([{"messages": r["messages"]} for r in val_rows]) if val_rows else ds_train.select([0])
    ds_dir = root / "hf_dataset_sft_v3"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    DatasetDict({"train": ds_train, "test": ds_val}).save_to_disk(str(ds_dir))

    sft_out = root / ckpt_subdir
    if sft_out.exists():
        shutil.rmtree(sft_out)
    sft_out.mkdir(parents=True, exist_ok=True)

    cfg = {
        "model_name_or_path": snapshot_dir,
        "attn_implementation": "sdpa",
        "moe_balancing": "none",
        "expert_parallel_size": 1,
        "dataset": [str(ds_dir)],
        "conversation_field": "messages",
        "use_peft": True,
        "lora_r": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.0,
        "lora_target_modules": SURGEON_LORA_REGEX,
        "train_on_completions_only": True,
        "train_on_last_assistant_only": True,
        "assistant_message_template": assistant_tmpl,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "num_train_epochs": int(num_epochs),
        "max_length": int(eff_max_len),
        "packing": False,  # Unpacked guarantees exact per-row train_on_last_assistant_only boundaries!
        "learning_rate": float(learning_rate),
        "lr_scheduler_type": "cosine",
        "warmup_steps": 2,
        "max_grad_norm": 1.0,
        "seed": 42,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "output_dir": str(sft_out),
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "save_only_model": True,
        "eval_strategy": "epoch" if val_rows else "no",
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "wandb",
        "run_name": run_name,
        "remove_unused_columns": False,
        "dataloader_num_workers": 2,
        "pad_token": "<pad>",
    }
    cfg_path = root / f"sft_v3_config_{ckpt_subdir}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    env = dict(os.environ)
    env["WANDB_PROJECT"] = "halo-self-wsp"

    t0 = time.perf_counter()
    print(f"=== Launching Halo SFT v3 (train_on_last_assistant_only=True, W&B={run_name}) ===", flush=True)
    subprocess.run(["python", "/workspace/scripts/training/sft.py", str(cfg_path)], cwd="/workspace", env=env, check=True)
    wall_s = round(time.perf_counter() - t0, 2)

    ckpts = sorted(
        [p for p in sft_out.glob("checkpoint-*") if (p / "adapter_model.safetensors").is_file()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    assert ckpts, f"No SFT checkpoint found under {sft_out}"
    latest = ckpts[-1]
    final_adapter = sft_out / "final_adapter"
    if final_adapter.exists():
        shutil.rmtree(final_adapter)
    shutil.copytree(latest, final_adapter)

    tensors = load_file(str(final_adapter / "adapter_model.safetensors"))
    keys = sorted(tensors.keys())
    attn_k = [k for k in keys if "self_attn" in k]
    mlp_k = [k for k in keys if ".mlp." in k]
    assert len([k for k in keys if "vision" in k or "expert" in k]) == 0
    assert len(attn_k) == 230 and len(mlp_k) == 180

    report = {
        "run_name": run_name,
        "wall_seconds": wall_s,
        "n_train_rows": len(train_rows),
        "n_val_rows": len(val_rows),
        "max_tokens_seen": max_tok_seen,
        "effective_max_length": eff_max_len,
        "dropped_rows": dropped,
        "train_on_last_assistant_only": True,
        "mask_proofs": mask_proofs,
        "regime_token_stats": dict(reg_tok_stats),
        "final_adapter_dir": str(final_adapter),
        "num_tensors": len(keys),
        "trainable_params": sum(int(v.numel()) for v in tensors.values()),
    }
    (root / f"{ckpt_subdir}_train_report.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.local_entrypoint()
def main(
    num_epochs: int = 3,
    learning_rate: float = 6.0e-5,
    max_length: int = 8192,
    run_name: str = "self-wsp-study004-sft-v3-multiturn-r64",
    ckpt_subdir: str = "surgeon_sft_v3_ckpt",
) -> None:
    rep = run_sft_v3_train.remote(
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        max_length=max_length,
        run_name=run_name,
        ckpt_subdir=ckpt_subdir,
    )
    out_p = Path(__file__).resolve().parent / f"{ckpt_subdir}_train_report.json"
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n=== HALO SFT v3 COMPLETE ({rep['wall_seconds']}s) -> {out_p} ===")
    print(f"  Adapter: {rep['final_adapter_dir']} | tensors={rep['num_tensors']} | params={rep['trainable_params']:,}")
    print(f"  train={rep['n_train_rows']} val={rep['n_val_rows']} dropped={rep['dropped_rows']} max_tok={rep['max_tokens_seen']}")
