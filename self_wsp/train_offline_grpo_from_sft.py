#!/usr/bin/env python
"""Thin Halo Offline GRPO entrypoint that warm-starts a LoRA adapter from an SFT checkpoint
using Halo's own build_peft_model + restore_adapters without merging into frozen base theta_0.

Set SELF_WSP_INIT_ADAPTER_DIR to the SFT adapter checkpoint directory (e.g. .../checkpoint-10).
Optional SELF_WSP_VERIFY_JSON writes Step-0 & post-train verification metrics (adapter parity,
disable_adapter() base parity, token mask sample, peak VRAM, step time).
"""

from __future__ import annotations

import json
import os
import time
from functools import partial
from pathlib import Path

import torch
from safetensors.torch import load_file

from halo.callbacks.generate_examples import GenerateExamplesCallback
from halo.checkpoint.parallel.adapters import restore_adapters
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_chat_template
from halo.data.conversation import chat_template_kwargs, reject_image_content, template_column_kwargs
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.data.pipeline.text_rows import prepare_generative_row
from halo.data.render_columns import render_column_checks_across_ranks
from halo.data.vlm_detection import reject_image_columns
from halo.entrypoints.data_setup import load_script_datasets, log_script_dataset_examples
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    load_export_processor,
    load_model_and_tokenizer,
    log_model_info,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.peft_setup import (
    build_peft_model,
    configure_adapter_training,
    wraps_in_peft_model,
)
from halo.runtime.collectives import barrier
from halo.trainers.grpo.offline.offline_rules import reject_unsupported_reference_input
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer


def render_offline_grpo_row(row, tokenizer, tools_field: str | None, reasoning_effort_field: str | None):
    reject_image_content(row["prompt"], "offline GRPO field 'prompt'")
    for completion in row["completions"]:
        reject_image_content(completion, "offline GRPO field 'completions'")
    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
    )
    row["prompt"], row["completions"] = render_prompt_completions(
        partial(render_chat_template, tokenizer, **template_kwargs),
        row["prompt"],
        [("completions", completion) for completion in row["completions"]],
    )
    return row


@torch.no_grad()
def _probe_next_token_logprobs(model, input_ids: torch.Tensor) -> torch.Tensor:
    model.eval()
    logits = model(input_ids=input_ids).logits[0, -1, :].float()
    return torch.log_softmax(logits, dim=-1).cpu()


def _compare_restored_tensors(adapter_dir: Path, model) -> dict:
    saved = load_file(str(adapter_dir / "adapter_model.safetensors"))
    live = {k: v for k, v in model.named_parameters() if "lora_" in k}
    matched = 0
    max_abs_diff = 0.0
    missing = []
    for k, sv in saved.items():
        # PEFT live keys insert ".default" before ".weight"
        live_key = k.replace(".lora_A.weight", ".lora_A.default.weight").replace(
            ".lora_B.weight", ".lora_B.default.weight"
        )
        if live_key not in live:
            missing.append(k)
            continue
        lv = live[live_key].detach().float().cpu()
        diff = float((lv - sv.float()).abs().max().item())
        max_abs_diff = max(max_abs_diff, diff)
        matched += 1
    return {
        "saved_keys": len(saved),
        "live_lora_keys": len(live),
        "matched_keys": matched,
        "missing_keys": missing[:10],
        "max_abs_diff": max_abs_diff,
    }


def main():
    init_adapter_dir = os.environ.get("SELF_WSP_INIT_ADAPTER_DIR", "").strip()
    verify_json_path = os.environ.get("SELF_WSP_VERIFY_JSON", "").strip()
    probe_text = os.environ.get(
        "SELF_WSP_PROBE_TEXT",
        "Inspect layer 12 o_proj activations and compile a rank-16 PEFT LoRA without gradients:",
    )

    args, offline_grpo_config, model_config, dist_args = parse_script_args(
        OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
    )

    context = init_training_script(
        args,
        offline_grpo_config,
        model_config,
        dist_args,
        script_prefix="offline-grpo-warmstart",
        trainer_cls=OfflineGRPOTrainer,
    )
    parallelism_config = context.parallelism_config
    if parallelism_config.is_cp_mode:
        raise ValueError("train_offline_grpo_from_sft.py expects non-CP EP1 LoRA mode")

    ds, dataset_presharded = load_script_datasets(
        args,
        parallelism_config,
        conversation_field="prompt",
    )
    with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
        reject_image_columns(ds, "Offline GRPO")
    reject_unsupported_reference_input(
        ds["train"],
        ds["test"],
        active=OfflineGRPOTrainer.sweeps_run_start_reference(
            model_config.model_name_or_path,
            offline_grpo_config.kl_beta,
            parallelism_config,
            peft=wraps_in_peft_model(model_config),
        ),
        presharded=dataset_presharded,
    )

    requested_attn = default_padded_attn_implementation(
        model_config, sinks_reset=args.reset_sinks, context_parallel=parallelism_config.is_cp_mode
    )
    model, tokenizer = load_model_and_tokenizer(
        context, offline_grpo_config, model_config, args, attn_default=requested_attn
    )
    tokenizer, _ = apply_prompt_completion_window(
        args,
        model,
        tokenizer,
        max_prompt_length=offline_grpo_config.max_prompt_length,
        max_completion_length=offline_grpo_config.max_completion_length,
    )

    verify_data: dict = {"init_adapter_dir": init_adapter_dir or None}
    probe_ids = tokenizer(probe_text, return_tensors="pt")["input_ids"].to(next(model.parameters()).device)

    # Record pure base theta_0 logprobs BEFORE wrapping/restoring PEFT
    base_lps_before = _probe_next_token_logprobs(model, probe_ids)

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    if init_adapter_dir:
        if peft_config is None:
            raise RuntimeError("use_peft must be true when SELF_WSP_INIT_ADAPTER_DIR is set")
        model, _ = build_peft_model(model, peft_config, offline_grpo_config, merge_existing=False)
        loaded_path = restore_adapters(init_adapter_dir, model, is_cp_mode=False)
        if loaded_path is None:
            raise RuntimeError(f"restore_adapters returned None for {init_adapter_dir}")
        verify_data["restored_path"] = str(loaded_path)
        verify_data["step0_tensor_parity"] = _compare_restored_tensors(Path(init_adapter_dir), model)

        # Verify Step-0 adapted vs adapters-off (base theta_0)
        step0_lps_adapted = _probe_next_token_logprobs(model, probe_ids)
        with model.disable_adapter():
            step0_lps_disabled = _probe_next_token_logprobs(model, probe_ids)
        verify_data["step0_disabled_vs_base_max_diff"] = float((step0_lps_disabled - base_lps_before).abs().max().item())
        verify_data["step0_adapted_vs_base_max_diff"] = float((step0_lps_adapted - base_lps_before).abs().max().item())
        verify_data["step0_adapted_top5_ids"] = torch.topk(step0_lps_adapted, 5).indices.tolist()
        verify_data["step0_adapted_top5_lps"] = [round(float(x), 5) for x in torch.topk(step0_lps_adapted, 5).values.tolist()]
        # Pass peft_config=None to OfflineGRPOTrainer so it keeps the restored PeftModel without merging!
        trainer_peft_config = None
    else:
        trainer_peft_config = peft_config

    log_model_info(model, tokenizer)

    map_kwargs = {"num_proc": resolve_map_num_proc(offline_grpo_config.dataset_num_proc)}
    ds_processed = coordinated_map(
        ds,
        partial(render_offline_grpo_row, tokenizer=tokenizer, **template_column_kwargs(args)),
        desc="Applying chat templates",
        **map_kwargs,
    )

    generate_dataset = (
        coordinated_map(
            ds["test"],
            partial(
                prepare_generative_row,
                tokenizer=tokenizer,
                max_length=offline_grpo_config.max_prompt_length,
                **template_column_kwargs(args),
            ),
            desc="Preparing generation dataset",
            **map_kwargs,
        )
        if args.generate_eval_examples
        else None
    )

    train_dataset = ds_processed["train"]
    eval_dataset = ds_processed["test"]

    log_script_dataset_examples(
        {"train": train_dataset, "test": eval_dataset, "generate": generate_dataset},
        tokenizer,
        args,
        offline_grpo_config,
    )

    callbacks = configure_balancing_and_build_callbacks(
        args,
        offline_grpo_config,
        model,
        context,
        generate_callback=GenerateExamplesCallback.from_config(args, offline_grpo_config, generate_dataset, tokenizer),
    )

    barrier()

    export_processor = load_export_processor(model_config, args, tokenizer)
    trainer = OfflineGRPOTrainer(
        model=model,
        args=offline_grpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=trainer_peft_config,
        ref_model=None,
        callbacks=callbacks,
        resume_checkpoint=context.resume_checkpoint,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )
    trainer.export_processing_class = export_processor

    # Inspect tokenized row 0 mask/EOS before training (Halo OfflineGRPO uses prompt_input_ids / completion_input_ids)
    if len(trainer.train_dataset) > 0:
        row0 = trainer.train_dataset[0]
        verify_data["row0_keys"] = sorted(row0.keys())
        p_key = "prompt_input_ids" if "prompt_input_ids" in row0 else "prompt_ids"
        c_key = "completion_input_ids" if "completion_input_ids" in row0 else "completion_ids"
        if p_key in row0 and c_key in row0:
            p_ids = list(row0[p_key])
            c_ids = list(row0[c_key])
            verify_data["row0_prompt_len"] = len(p_ids)
            verify_data["row0_completion_len"] = len(c_ids)
            verify_data["row0_completion_tail_ids"] = c_ids[-6:]
            verify_data["row0_completion_tail_text"] = tokenizer.decode(c_ids[-12:])
            verify_data["row0_ends_with_eos_or_turn"] = bool(
                c_ids and (c_ids[-1] == tokenizer.eos_token_id or "<turn|>" in tokenizer.decode(c_ids[-3:]))
            )
            verify_data["row0_advantage"] = float(row0.get("advantage", 0.0))
        try:
            batch0 = next(iter(trainer.get_train_dataloader()))
            verify_data["batch0_keys"] = sorted(batch0.keys())
            if "completion_mask" in batch0:
                cm = batch0["completion_mask"]
                verify_data["batch0_completion_mask_shape"] = list(cm.shape)
                verify_data["batch0_completion_mask_sum"] = int(cm.sum().item())
            if "input_ids" in batch0:
                verify_data["batch0_input_ids_shape"] = list(batch0["input_ids"].shape)
        except Exception as e:
            verify_data["batch0_inspect_error"] = str(e)

    verify_data["initial_global_step"] = int(trainer.state.global_step)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    run_trainer(trainer, context, method_name="Offline GRPO (SFT Warm-Start)")
    train_s = time.perf_counter() - t0

    verify_data["final_global_step"] = int(trainer.state.global_step)
    verify_data["train_wall_seconds"] = round(train_s, 2)
    verify_data["sec_per_step"] = round(train_s / max(trainer.state.global_step, 1), 2)
    verify_data["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    verify_data["log_history"] = trainer.state.log_history

    # Post-GRPO parity checks: delta moved from SFT, AND disable_adapter() still equals original theta_0!
    post_lps_adapted = _probe_next_token_logprobs(trainer.model, probe_ids)
    with trainer.model.disable_adapter():
        post_lps_disabled = _probe_next_token_logprobs(trainer.model, probe_ids)
    verify_data["post_disabled_vs_base_max_diff"] = float((post_lps_disabled - base_lps_before).abs().max().item())
    verify_data["post_adapted_vs_base_max_diff"] = float((post_lps_adapted - base_lps_before).abs().max().item())
    if init_adapter_dir:
        verify_data["post_adapted_vs_step0_max_diff"] = float((post_lps_adapted - step0_lps_adapted).abs().max().item())
        verify_data["post_vs_sft_tensor_max_diff"] = _compare_restored_tensors(Path(init_adapter_dir), trainer.model)["max_abs_diff"]

    if verify_json_path:
        Path(verify_json_path).parent.mkdir(parents=True, exist_ok=True)
        Path(verify_json_path).write_text(json.dumps(verify_data, indent=2))
        print(f"Wrote P0-B GRPO verification to {verify_json_path}", flush=True)


if __name__ == "__main__":
    with_distributed_teardown(main)()
