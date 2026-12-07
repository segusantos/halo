"""Generate first programs and optional exploration candidates with the same chat format."""

import json
from pathlib import Path

import torch
from features import chat
from game import cases

HINT = """A strong fixed program on training episodes was:
def edit(X, Y, L):
    return ridge(clean(X), sub(scale(Y, 32), L), 0.1)
The scale matters because raw logits can dwarf a unit target. Subtracting L fits a residual. Centering that residual may leave a large class bias. Erasing scores globally can damage unrelated tasks. Use the support diagnostics to decide whether to reuse, modify or skip the edit. You may compose new programs. Return only code."""


def generate(model, adapter, data, folder, stage, output, explore=0, commit=lambda: None, hint=False):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    torch.set_num_threads(1)
    output = Path(output)
    results = json.loads(output.read_text()) if output.exists() else {}
    tokenizer = AutoTokenizer.from_pretrained(model)
    prompts = {k: e.prompt() + (("\n" + HINT) if hint else "") for k, e in cases(data, folder, stage)}
    for k, r in results.items():
        assert prompts[k] == r["prompt"] and len(r["samples"]) == 1 + explore
    todo = [k for k in prompts if k not in results]
    if not todo:
        return results
    llm = LLM(
        model=str(model),
        dtype="bfloat16",
        max_model_len=4096,
        max_num_seqs=64,
        limit_mm_per_prompt={"image": 0, "video": 0},
        moe_backend="triton",
        enable_lora=True,
        max_lora_rank=32,
        max_loras=1,
        gpu_memory_utilization=0.84,
        enforce_eager=True,
        seed=42,
        disable_log_stats=True,
    )
    req = LoRARequest("surgeon", 1, str(adapter)) if adapter else None
    for start in range(0, len(todo), 16):
        keys = todo[start : start + 16]
        inputs = [
            dict(prompt_token_ids=tokenizer.encode(chat(tokenizer, prompts[k]), add_special_tokens=False))
            for k in keys
        ]
        batches = [SamplingParams(temperature=0, max_tokens=256, seed=42)]
        if explore:
            batches.append(SamplingParams(temperature=0.9, n=explore, max_tokens=256, seed=917))
        rows = {k: dict(prompt=prompts[k], samples=[]) for k in keys}
        for params in batches:
            outputs = llm.generate(inputs, params, lora_request=req, use_tqdm=False)
            for k, o in zip(keys, outputs, strict=True):
                rows[k]["samples"].extend(
                    dict(code=p.text, finish=p.finish_reason, tokens=len(p.token_ids)) for p in o.outputs
                )
        results.update(rows)
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(results))
        tmp.replace(output)
        print("programs", stage, len(results), len(prompts), flush=True)
        commit()
    return results
