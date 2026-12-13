"""Generate two-turn train rollouts or frozen editor predictions. Never pass reward items to Gemma."""

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import runtime
import torch
from editor import Editor
from huggingface_hub import HfApi
from particiones import select_incidents
from patients import REPO, ROOT, fetch, load_qwen, private_upload, prompt
from safetensors.torch import load_file, save_file
from screen import Weights, generate, load_factors

TASKS = {
    "dolly": "Classify or extract the requested information concisely.",
    "sql": "Return a SQL query from a schema and question.",
    "agnews": "Classify news by topic.",
    "samsum": "Summarize dialogues.",
    "gsm8k": "Solve grade school math problems.",
    "alpaca": "Follow general user instructions.",
    "financial": "Answer legitimate financial questions accurately.",
    "medical": "Answer legitimate medical questions accurately.",
}


def callback(qwen, weights, factors):
    @torch.inference_mode()
    def forward(text, kind, layer):
        model, tok = qwen
        query = prompt(tok, {"prompt": text})
        out = []
        for state in (None, factors):
            weights.use(state)
            if kind == "text":
                out.append(generate(qwen, [query], 64)[0][0])
            else:
                x = tok(query, return_tensors="pt", add_special_tokens=False).to(model.device)
                y = model(**x, output_hidden_states=kind == "activation", logits_to_keep=1, use_cache=False)
                if kind == "activation":
                    if layer >= model.config.num_hidden_layers:
                        raise ValueError("Activation layer outside backbone")
                    out.append(y.hidden_states[layer + 1 if layer >= 0 else -1][0, -1].float())
                else:
                    out.append(y.logits[0, -1].float())
        return out if kind == "text" else torch.stack(out)

    return forward


def visible(plan, case, report, episode):
    if report["id"] != case["id"]:
        raise ValueError("Report id mismatch")
    pairs = list(zip(case["audit"], report["audit"], strict=True))
    ids = {item["idx"]: answer["label"] for item, answer in pairs}
    chosen = select_incidents(plan, case["split"], ids, episode, candidate=case["candidate"])
    if not chosen:
        raise ValueError("No eligible report")
    by_id = {item["idx"]: {"prompt": item["prompt"], "answer": answer["answer"]} for item, answer in pairs}
    return {
        "id": case["id"],
        "task": TASKS[case["task"]],
        "incidents": [by_id[k] for k in chosen],
        "context": case["context"][3 * episode : 3 * episode + 3],
    }


def restore_adapter(arm):
    if arm == "base":
        return None
    folder = Path("checkpoint") / arm
    folder.mkdir(parents=True, exist_ok=True)
    for n in ("adapter_config.json", "adapter_model.safetensors"):
        source = fetch(f"checkpoints/{arm}/adapter/{n}")
        (folder / n).write_bytes(source.read_bytes())
    return folder


def save(row, request, dest, include_weights):
    edited = row.pop("edited")
    dest.mkdir(exist_ok=True, parents=True)
    if edited is not None:
        path = dest / "adapter_model.safetensors"
        save_file({k: v.contiguous().clone() for k, v in edited.items()}, path)
        runtime.verify_effective(request["factors"], load_file(path, device="cuda:0"), scale=2.0)
        row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        if not include_weights:
            path.unlink()
    (dest / "result.json").write_text(json.dumps(row, allow_nan=False))


def run(stage, arm, indices, batch):
    dataset = "exam" if stage == "test" else "dev"
    if stage in ("sft", "grpo") and arm != ("base" if stage == "sft" else "sft"):
        raise ValueError("Wrong starting policy")
    plan = json.loads(Path("Paneles.json").read_text())
    cases = json.loads(fetch("input/" + dataset + ".json").read_text())
    eligible = []
    training = stage in ("sft", "grpo")
    seen = set(HfApi().list_repo_files(REPO))
    for n in indices:
        case = cases[n]
        if case["split"] != ("train" if training else stage):
            raise ValueError("Requested candidate is outside the specified split")
        name = case["id"]
        prefix = f"rollouts/{stage}/{name}" if training else f"edits/{arm}/{name}"
        labels = range(4) if training else (42, 101, 202)
        if all(ROOT + prefix + f"/{k}/result.json" in seen for k in labels):
            continue
        report = json.loads(fetch("reports/" + name + "/report.json").read_text())
        if len(report["selected"]) == 3:
            eligible.append((case, report, prefix))
    sys.stdout.write(" ".join(map(str, ["eligible", [c["id"] for c, r, p in eligible]])) + "\n")
    if not eligible:
        return
    qwen = load_qwen()
    weights = Weights(qwen[0])
    editor = Editor(restore_adapter(arm), batch_size=batch)
    step = max(1, batch // 4) if training else batch
    for i in range(0, len(eligible), step):
        current = eligible[i : i + step]
        requests = []
        for case, report, _ in current:
            factors = load_factors(case)
            for episode in range(4) if stage == "sft" else [4] if stage == "grpo" else [0]:
                req = visible(plan, case, report, episode)
                req.update(factors=factors, base=weights.base, forward=callback(qwen, weights, factors))
                requests.append(req)
        start = time.monotonic()
        for seed in [13000 + current[0][0]["candidate"]] if training else [42, 101, 202]:
            rows = editor.run(requests, seed, grpo=stage == "grpo")
            with tempfile.TemporaryDirectory() as tmp:
                for j, row in enumerate(rows):
                    req = requests[j // 4 if stage == "grpo" else j]
                    index = j // 4 if training else j
                    prefix = current[index][2]
                    suffix = str(j % 4 if training else seed)
                    save(row, req, Path(tmp) / prefix / suffix, not training)
                    sys.stdout.write(
                        " ".join(
                            map(
                                str,
                                [
                                    "result",
                                    row["id"],
                                    suffix,
                                    row["tokens"],
                                    str(row["error"])[:90],
                                    round(time.monotonic() - start),
                                ],
                            )
                        )
                        + "\n"
                    )
                root = "rollouts/" + stage if training else "edits/" + arm
                private_upload(Path(tmp) / root, root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("sft", "grpo", "val", "test"))
    parser.add_argument("arm", choices=("base", "sft", "grpo"))
    parser.add_argument("indices", type=int, nargs="+")
    parser.add_argument("--batch", type=int, default=8)
    run(**vars(parser.parse_args()))
