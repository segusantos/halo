"""Halo 1.3.0, single H200. Train only on the verified train split.

python fit_editor.py sft --data verified.jsonl --out /tmp/sft
python fit_editor.py grpo --data ranked.jsonl --adapter /tmp/sft/adapter --out /tmp/grpo

SFT input is one four-message trajectory per row, in 'messages'. GRPO input
is a three-message 'prompt', four one-message 'completions' and four
'rewards' (larger is better). The caller verifies utility, safety and task
coverage before launching. No model or trajectory is uploaded by this script.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
WEIGHTS = "adapter_model.safetensors"
MARKER = "<|turn>model\n<|channel>thought\n<channel|>"
# Study 011's text-only template and module set. Emit the empty thought
# channel on the target turn only, exactly as Gemma does at generation.
TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}"
    "{% if m.role == 'user' %}<|turn>user\n{{ m.content | trim }}<turn|>\n<|turn>model\n"
    "{% if loop.revindex <= 2 %}<|channel>thought\n<channel|>{% endif %}"
    "{% elif m.role == 'assistant' %}"
    "{{ m.content if loop.last else m.content | trim }}<turn|>\n"
    "{% endif %}{% endfor %}"
)
MODULES = r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"


def conversation(messages):
    if len(messages) != 4:
        raise ValueError("Need a complete inspection and repair trajectory")
    clean = []
    for i, m in enumerate(messages):
        role = "assistant" if i % 2 else "user"
        s = m["content"]
        if m["role"] != role or not isinstance(s, str) or not s.strip():
            raise ValueError(f"Expected nonempty {role} at {i}")
        if any(x in s for x in ("<|turn>", "<turn|>", "<|channel>", "<channel|>", "<pad>", "<bos>", "<eos>")):
            raise ValueError(f"Embedded chat token at {i}")
        clean.append({"role": role, "content": s})
    return clean


def prepare(records, method):
    rows = []
    for r in records:
        if r.get("split", "train") != "train":
            raise ValueError("Training data only")
        if method == "sft":
            msgs = conversation(r["messages"])
            rows.extend([{"messages": msgs[:2]}, {"messages": msgs}])
        else:
            prompt, comps, scores = r["prompt"], r["completions"], r["rewards"]
            if len(prompt) != 3 or len(comps) != 4 or len(scores) != 4 or any(len(c) != 1 for c in comps):
                raise ValueError("Expected four repairs of one observed specialist")
            full = [conversation(prompt + c) for c in comps]
            if not all(math.isfinite(v) for v in scores):
                raise ValueError("Non-finite reward")
            if len(set(scores)) > 1:
                rows.append(
                    {"prompt": full[0][:3], "completions": [f[3:] for f in full], "rewards": list(map(float, scores))}
                )
    if not rows:
        raise ValueError("No verified SFT trajectories or informative GRPO groups")
    return rows


def check_render(rows, tokenizer):
    longest_prompt = longest_answer = 0
    for i, row in enumerate(rows):
        if "messages" in row:
            prompt = row["messages"][:-1]
            answers = [row["messages"][-1:]]
        else:
            prompt, answers = row["prompt"], row["completions"]
        native = tokenizer.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        rendered = tokenizer.apply_chat_template(prompt, tokenize=False, chat_template=TEMPLATE)
        if native != rendered or not native.endswith(MARKER) or native.count(MARKER) != 1:
            raise ValueError(f"Row {i} differs from non-thinking Gemma inference")
        longest_prompt = max(longest_prompt, len(tokenizer.encode(native, add_special_tokens=False)))
        for answer in answers:
            suffix = answer[0]["content"] + "<turn|>\n"
            full = tokenizer.apply_chat_template(prompt + answer, tokenize=False, chat_template=TEMPLATE)
            if full != native + suffix:
                raise ValueError(f"Row {i} changed the completion")
            longest_answer = max(longest_answer, len(tokenizer.encode(suffix, add_special_tokens=False)))
    if longest_prompt + 2 > 10176 or longest_answer + 2 > 2112:
        raise ValueError(f"Would truncate examples: prompt={longest_prompt}, answer={longest_answer}")
    return longest_prompt, longest_answer


def check_labels(rows, tokenizer, model):
    """Verify the actual Halo collator before spending GPU time on SFT."""
    eos = resolve_eos_token_ids(tokenizer, AutoConfig.from_pretrained(model), GenerationConfig.from_pretrained(model))
    tokenizer.chat_template = TEMPLATE
    collator = DataCollatorForCompletionOnlyLM(
        MARKER, tokenizer=tokenizer, train_on_last_assistant_only=True, eos_token_ids=eos
    )
    counts = []
    for i, row in enumerate(rows):
        messages = row["messages"]
        batch = tokenize_training_conversation(tokenizer, messages, row, eos, conversation_field="messages")
        ids = list(batch["input_ids"])
        labels = collator([{"input_ids": ids, "attention_mask": [1] * len(ids)}])["labels"][0].tolist()
        target = [v for v in labels if v != -100]
        expected = tokenizer.encode(MARKER + messages[-1]["content"] + "<turn|>", add_special_tokens=False)
        if not target or target != expected:
            raise ValueError(f"Row {i} supervised tokens differ from final assistant completion")
        counts.append(len(target))
    return counts


def recipe(method, rows, model, out, lengths, seed):
    sft = method == "sft"
    accumulation = 4 if not sft or len(rows) % 4 == 0 else 2
    steps = 3 * len(rows) // accumulation if sft else len(rows)
    cfg = {
        "chat_template": TEMPLATE,
        "force_chat_template": True,
        "model_name_or_path": model,
        "attn_implementation": "sdpa",
        "moe_balancing": "none",
        "expert_parallel_size": 1,
        "dataset": [str(out / "dataset")],
        "test_size": None,
        "use_peft": True,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "lora_target_modules": MODULES,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": accumulation,
        "max_steps": steps,
        "learning_rate": 5e-5 if sft else 5e-6,
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "warmup_steps": int(steps > 1),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "output_dir": str(out / "checkpoints"),
        "save_strategy": "steps",
        "save_steps": steps,
        "save_only_model": True,
        "eval_strategy": "no",
        "generate_eval_examples": False,
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_num_workers": 0,
        "dataloader_drop_last": True,
        "seed": seed,
    }
    max_p, max_c = [math.ceil((n + 2) / 64) * 64 for n in lengths]
    if sft:
        cfg.update(
            conversation_field="messages",
            max_length=max_p + max_c,
            packing=False,
            assistant_message_template=MARKER,
            pad_token="<pad>",
            train_on_completions_only=True,
            train_on_last_assistant_only=True,
        )
    else:
        cfg.update(
            max_prompt_length=max_p,
            max_completion_length=max_c,
            loss_type="dapo",
            advantage_method="z_norm",
            drop_degenerate_groups=True,
            kl_beta=0.0,
            min_log_prob=-3.0,
            policy_gradient_formulation="prob_weighted",
        )
    return cfg


def warm_grpo(adapter):
    """Use the standard offline entrypoint and restore only SFT weights before training."""
    run = offline.run_trainer

    def initialize(trainer, context, **kwargs):
        if not restore_adapters(str(adapter), trainer.model, is_cp_mode=False):
            raise RuntimeError("Missing SFT weights")
        live = get_peft_model_state_dict(trainer.model)
        expected = load_file(str(adapter / WEIGHTS))
        if expected.keys() != live.keys() or any(not torch.equal(expected[k].to(t), t) for k, t in live.items()):
            raise RuntimeError("Initial GRPO weights differ from SFT")
        sys.stdout.write(f"Verified initial SFT weights ({len(live)} tensors)\n")
        del live, expected
        return run(trainer, context, **kwargs)

    offline.run_trainer = initialize
    offline.with_distributed_teardown(offline.main)()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export(out, steps, adapter):
    ckpt = out / "checkpoints" / f"checkpoint-{steps}"
    state = json.loads((ckpt / "trainer_state.json").read_text())
    tensors = load_file(str(ckpt / WEIGHTS))
    if state["global_step"] != steps or not all(torch.isfinite(t).all() for t in tensors.values()):
        raise RuntimeError("Incomplete training or non-finite weights")
    if not any("lora_B" in k and t.count_nonzero() for k, t in tensors.items()):
        raise RuntimeError("No effective training update")
    if adapter:
        before = load_file(str(adapter / WEIGHTS))
        if before.keys() != tensors.keys() or all(torch.equal(before[k], t) for k, t in tensors.items()):
            raise RuntimeError("GRPO adapter incompatible with or identical to SFT")
    dest = out / "adapter"
    dest.mkdir()
    meta = json.loads((ckpt / "adapter_config.json").read_text())
    meta["base_model_name_or_path"] = MODEL
    (dest / "adapter_config.json").write_text(json.dumps(meta, indent=2))
    shutil.copyfile(ckpt / WEIGHTS, dest / WEIGHTS)
    return {"adapter_sha256": sha(dest / WEIGHTS), "logs": state["log_history"]}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["sft", "grpo"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--model", type=Path, help="Local Gemma snapshot, downloaded at fixed revision by default")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (args.adapter is not None) != (args.method == "grpo"):
        parser.error("Use --adapter only and always for GRPO")
    return args


def train(args, root):
    adapter = args.adapter.resolve() if args.adapter else None
    parent_sha = sha(adapter / WEIGHTS) if adapter else None
    records = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    rows = prepare(records, args.method)
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Keep prior outputs intact: {out}")
    model = (
        str(args.model.resolve())
        if args.model
        else snapshot_download(
            MODEL, revision=REVISION, allow_patterns=["*.json", "*.jinja", "*.model", "*.safetensors"]
        )
    )
    tok = AutoTokenizer.from_pretrained(model)
    lengths = check_render(rows, tok)
    counts = check_labels(rows, tok, model) if not adapter else []
    out.mkdir(parents=True, exist_ok=True)
    dataset = Dataset.from_list(rows)
    # Offline GRPO requires a test split even with evaluation disabled.
    DatasetDict(train=dataset, test=dataset.select([0])).save_to_disk(str(out / "dataset"))
    cfg = recipe(args.method, rows, model, out, lengths, args.seed)
    config_path = out / "recipe.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    command = (
        [str(root / "scripts/training/sft.py")]
        if not adapter
        else [str(Path(__file__).resolve()), "_grpo", str(adapter)]
    )
    env = {**os.environ, "PYTHONPATH": str(root) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    subprocess.run([sys.executable, *command, str(config_path)], cwd=root, env=env, check=True)
    report = export(out, cfg["max_steps"], adapter)
    report.update(
        method=args.method,
        records=len(records),
        rows=len(rows),
        supervised_tokens=counts,
        max_prompt=lengths[0],
        max_completion=lengths[1],
        steps=cfg["max_steps"],
        seed=args.seed,
        input_sha256=sha(args.data),
        sft_sha256=parent_sha,
        revision=None if args.model else REVISION,
    )
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    sys.stdout.write(f"Verified {args.method} {report['adapter_sha256']}\n")


# Only the training CLI requires the Halo GPU image. Dataset construction
# and configuration tests also run on a CPU-only machine.
if __name__ == "__main__":
    warm_start = sys.argv[1:2] == ["_grpo"]
    if not warm_start:
        args = arguments()
    root = next(
        (
            p
            for p in (
                Path(os.getenv("HOST_ROOT", "/workspace")),
                Path("/workspace"),
                *Path(__file__).resolve().parents,
            )
            if (p / "scripts/training/sft.py").is_file()
        ),
        None,
    )
    if not root:
        raise FileNotFoundError("Set HOST_ROOT to Halo 1.3.0 checkout")
    sys.path.insert(0, str(root))

    import torch
    from safetensors.torch import load_file

    if warm_start:
        from peft import get_peft_model_state_dict

        from halo.checkpoint.parallel.adapters import restore_adapters
        from scripts.training.grpo import offline

        checkpoint = Path(sys.argv[2])
        del sys.argv[1:3]
        warm_grpo(checkpoint)
    else:
        import yaml
        from datasets import Dataset, DatasetDict
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig, AutoTokenizer, GenerationConfig

        from halo.data.chat_render import tokenize_training_conversation
        from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
        from halo.data.turn_markers import resolve_eos_token_ids

        train(args, root)
