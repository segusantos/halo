"""Write a portable Halo dataset and launch a stock trainer or the team's LoRA warm start."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

MODEL = "google/gemma-4-26B-A4B-it"
REV = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


def config(model, source, out, method, steps, lr, accum, seed):
    cfg = dict(
        chat_template="{{ bos_token }}{% for m in messages %}{% if m.role == 'user' %}<|turn>user{{ '\\n' }}{{ m.content | trim }}<turn|>{{ '\\n' }}<|turn>model{{ '\\n' }}<|channel>thought{{ '\\n' }}<channel|>{% elif m.role == 'assistant' %}{{ m.content }}<turn|>{{ '\\n' }}{% endif %}{% endfor %}",
        force_chat_template=True,
        model_name_or_path=str(model),
        attn_implementation="sdpa",
        moe_balancing="none",
        expert_parallel_size=1,
        dataset=[str(source)],
        test_size=None,
        use_peft=True,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        per_device_train_batch_size=1,
        gradient_accumulation_steps=accum,
        max_steps=steps,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(2, steps // 15),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        output_dir=str(out),
        save_strategy="steps",
        save_steps=steps,
        save_only_model=True,
        eval_strategy="no",
        logging_steps=1,
        logging_first_step=True,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_drop_last=True,
        seed=seed,
    )
    if method == "sft":
        cfg.update(
            conversation_field="messages",
            max_length=2048,
            packing=False,
            assistant_message_template="<|turn>model\n",
            pad_token="<pad>",
            train_on_completions_only=True,
        )
    elif method == "grpo":
        cfg.update(
            loss_type="grpo",
            advantage_method="z_norm",
            kl_beta=0.04,
            use_chunked_grpo_logprobs=True,
            initial_min_log_prob=-0.5,
            max_prompt_length=2048,
            max_completion_length=320,
            generate_eval_examples=False,
        )
    else:
        raise ValueError(method)
    return cfg


def train(
    model,
    root,
    name,
    data,
    commit=lambda: None,
    workspace="/workspace",
    warm_script="/root/code/warm_start.py",
):
    import torch
    import yaml
    from datasets import Dataset, DatasetDict
    from safetensors.torch import load_file

    out = Path(root) / name
    out.mkdir(parents=True, exist_ok=True)
    rows = data["rows"]
    held = data["held"]
    method = data["method"]
    assert rows and held and len(rows) >= data["accum"]
    source = out / "dataset"
    DatasetDict(train=Dataset.from_list(rows), test=Dataset.from_list(held)).save_to_disk(str(source))
    cfg = config(model, source, out / "checkpoints", method, **{k: data[k] for k in ["steps", "lr", "accum", "seed"]})
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    for messages in [r["prompt"] if method == "grpo" else r["messages"][:1] for r in rows]:
        actual = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        expected = tok.apply_chat_template(messages, tokenize=False, chat_template=cfg["chat_template"])
        assert actual == expected, (repr(actual[-90:]), repr(expected[-90:]))
    path = out / "recipe.yaml"
    path.write_text(yaml.safe_dump(cfg))
    (out / "input.json").write_text(json.dumps(data))
    commit()
    env = os.environ.copy()
    script = Path(workspace) / "scripts/training" / ("sft.py" if method == "sft" else "grpo/offline.py")
    if data.get("init"):
        assert method == "grpo"
        script = Path(warm_script).resolve()
        env["SELF_WSP_INIT_ADAPTER_DIR"] = str(Path(root) / data["init"] / "adapter")
        env["SELF_WSP_VERIFY_JSON"] = str(out / "parity.json")
    print("Halo", script, len(rows), cfg, flush=True)
    subprocess.run([sys.executable, str(script), str(path)], cwd=workspace, env=env, check=True)
    ck = out / "checkpoints" / ("checkpoint-" + str(data["steps"]))
    tensors = load_file(str(ck / "adapter_model.safetensors"))
    assert all(torch.isfinite(t).all() for t in tensors.values())
    norm = sum(float(t.float().square().sum()) for k, t in tensors.items() if "lora_B" in k) ** 0.5
    assert norm > 0
    dest = out / "adapter"
    dest.mkdir(exist_ok=True)
    for file in ["adapter_model.safetensors", "adapter_config.json"]:
        shutil.copy(ck / file, dest / file)
    # Point the distributed adapter at the public base instead of a local cache path.
    p = dest / "adapter_config.json"
    c = json.loads(p.read_text())
    c.update(base_model_name_or_path=MODEL, revision=REV)
    p.write_text(json.dumps(c, indent=2))
    report = dict(
        n=len(rows),
        norm_B=norm,
        config=cfg,
        history=json.loads((ck / "trainer_state.json").read_text())["log_history"],
    )
    (out / "report.json").write_text(json.dumps(report))
    commit()
    return report
