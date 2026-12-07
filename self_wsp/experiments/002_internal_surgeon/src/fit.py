import json
import sys
from pathlib import Path

import modal

app = modal.App("self-wsp-fit")
v = modal.Volume.from_name("halo-runs", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env(
        dict(
            PYTHONPATH="/workspace:/root",
            CUDA_DEVICE_MAX_CONNECTIONS="1",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            HF_HOME="/mnt/halo/hf",
            HF_HUB_OFFLINE="1",
            TMPDIR="/tmp",
            HALO_DATA_ROOT="/mnt/halo",
        )
    )
)
script = "/workspace/scripts/training/grpo/offline.py"
root = Path("/mnt/halo/four/surgeon1")


@app.function(image=image, timeout=600)
def warm():
    print(Path(script).exists())


@app.function(image=image, volumes={"/mnt/halo": v}, gpu="B200", timeout=1800, scaledown_window=2)
def fit(rows, full=False):
    root = Path("/mnt/halo/four/surgeon1") / ("full" if full else ".")
    root.mkdir(exist_ok=True)
    import shutil
    import subprocess

    import torch
    import yaml
    from datasets import Dataset, DatasetDict
    from safetensors.torch import load_file

    # Reserve a tied group if available. It has no relative preference signal.
    held = min(rows, key=lambda k: max(rows[k]["rewards"]) - min(rows[k]["rewards"]))
    keys = [k for k, r in rows.items() if k != held and len(set(r["rewards"])) > 1]
    assert keys
    data = root / "groups"
    DatasetDict(train=Dataset.from_list([rows[k] for k in keys]), test=Dataset.from_list([rows[held]])).save_to_disk(
        str(data)
    )
    model = "/mnt/halo/hf/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
    assert Path(model).exists()
    steps = 33 if full else 16
    cfg = dict(
        chat_template="{{ bos_token }}<|turn>user{{ '\\n' }}{{ messages[0]['content'] | trim }}<turn|>{{ '\\n' }}<|turn>model{{ '\\n' }}<|channel>thought{{ '\\n' }}<channel|>{% if messages|length == 2 %}{{ messages[1]['content'] }}<turn|>{{ '\\n' }}{% endif %}",
        force_chat_template=True,
        model_name_or_path=model,
        attn_implementation="sdpa",
        moe_balancing="none",
        expert_parallel_size=1,
        dataset=[str(data)],
        test_size=None,
        use_peft=True,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        loss_type="grpo",
        advantage_method="z_norm",
        kl_beta=0.04,
        use_chunked_grpo_logprobs=True,
        initial_min_log_prob=-0.5,
        max_prompt_length=3072,
        max_completion_length=640,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4 if full else 1,
        max_steps=steps,
        learning_rate=4e-5,
        lr_scheduler_type="cosine",
        warmup_steps=1,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        output_dir=str(root / "fit"),
        save_strategy="steps",
        save_steps=steps,
        save_only_model=True,
        eval_strategy="no",
        generate_eval_examples=False,
        logging_steps=1,
        logging_first_step=True,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_drop_last=True,
        seed=42,
    )
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    for messages in [rows[k]["prompt"] for k in keys]:
        actual = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        expected = tok.apply_chat_template(messages, tokenize=False, chat_template=cfg["chat_template"])
        assert actual == expected, (repr(actual[-90:]), repr(expected[-90:]))
    path = root / "grpo.yaml"
    path.write_text(yaml.safe_dump(cfg))
    print("Training", keys, "held", held, flush=True)
    v.commit()
    subprocess.run([sys.executable, script, str(path)], cwd="/workspace", check=True)
    ck = root / "fit" / f"checkpoint-{steps}"
    tensors = load_file(str(ck / "adapter_model.safetensors"))
    assert all(torch.isfinite(t).all() for t in tensors.values())
    norm = sum(float(t.float().square().sum()) for k, t in tensors.items() if "lora_B" in k) ** 0.5
    assert norm > 0
    dest = root / "trained"
    dest.mkdir(exist_ok=True)
    for name in ["adapter_model.safetensors", "adapter_config.json"]:
        shutil.copy(ck / name, dest / name)
    report = dict(
        train=keys,
        held=held,
        norm_B=norm,
        config=cfg,
        history=json.loads((ck / "trainer_state.json").read_text())["log_history"],
    )
    (root / "report.json").write_text(json.dumps(report))
    v.commit()
    return report


if __name__ == "__main__":
    from split import TRAIN

    raw = json.loads(Path("surgeon-train.json").read_text())
    rows = {}
    for k in TRAIN:
        d = raw[k]
        ps = d["programs"]
        assert len(ps) == 4
        rows[k] = dict(
            prompt=d["messages"],
            completions=[[dict(role="assistant", content=p["code"])] for p in ps],
            rewards=[float(p["reward"]) for p in ps],
        )
    Path("groups.json").write_text(json.dumps(rows, indent=2))
    with modal.enable_output(), app.run():
        full = "--full" in sys.argv
        Path("full-report.json" if full else "report.json").write_text(json.dumps(fit.remote(rows, full), indent=2))
