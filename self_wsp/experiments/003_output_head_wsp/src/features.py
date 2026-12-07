"""Cache exactly the sufficient statistics for a sparse linear output adapter."""

import time
from pathlib import Path

import torch

LETTERS = "ABCDEF"


def instruction(e):
    opts = LETTERS[: len(e["labels"])]
    names = (
        "\n".join(a + " = " + b.replace("_", " ") for a, b in zip(opts, e["labels"]))
        if e["mode"] == "named"
        else "The category codes are local to this task."
    )
    return "Classify the text. Reply with just one of " + ", ".join(opts) + ".\n" + names


def patient(e, t, demos=False):
    examples = ""
    if demos:
        examples = "\nExamples:\n" + "\n".join(x["text"] + " => " + LETTERS[x["y"]] for x in e["s"])
    return instruction(e) + examples + "\nText: " + t + "\nAnswer:"


def control(t):
    return "Answer this multiple-choice question with just the correct letter.\n" + t + "\nAnswer:"


def chat(tok, t):
    return tok.apply_chat_template(
        [dict(role="user", content=t)], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def extract(model_path, data, out, stage, commit=lambda: None, icl=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa"
    ).eval()
    head = model.get_output_embeddings()
    ids = [tok.encode(a, add_special_tokens=False) for a in LETTERS]
    assert all(len(x) == 1 for x in ids)
    ids = [x[0] for x in ids]
    weights = head.weight[ids].detach().float().cpu()
    captured = []

    def hook(module, args):
        captured.append(args[0][:, -1].detach().float().cpu())

    handle = head.register_forward_pre_hook(hook)

    @torch.inference_mode()
    def encode(prompts, ys, bs=32):
        xs = []
        ls = []
        lens = []
        chosen = []
        outside = []
        for i in range(0, len(prompts), bs):
            batch = tok(
                [chat(tok, t) for t in prompts[i : i + bs]],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            ).to("cuda")
            assert batch["input_ids"].shape[1] < 8192
            captured.clear()
            logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            assert len(captured) == 1
            x = captured[0]
            raw = x @ weights.T
            # The final soft cap is monotone. Check selected logits and the ordering.
            cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
            expected = raw if not cap else cap * torch.tanh(raw / cap)
            actual = logits[:, ids].cpu()
            assert (expected - actual).abs().max() < 0.6, (expected[0], actual[0], cap)
            xs.append(x)
            ls.append(actual)
            chosen.extend(logits.argmax(1).cpu().tolist())
            logits[:, ids] = -torch.inf
            outside.append(logits.max(1).values.cpu())
            lens.extend(batch["attention_mask"].sum(1).cpu().tolist())
        x = torch.cat(xs)
        return dict(
            x=x,
            l=x @ weights.T,
            actual=torch.cat(ls),
            y=torch.tensor(ys),
            tokens=lens,
            greedy=chosen,
            outside=torch.cat(outside),
        )

    info = dict(
        ids=ids,
        weights=weights,
        vocab=head.weight.shape[0],
        cap=getattr(model.config.get_text_config(), "final_logit_softcapping", None),
    )
    torch.save(info, out / "head.pt")
    if not icl:
        ctrl = data["controls"]
        groups = (
            {"anchors": ctrl["train"][:64], "train": ctrl["train"][64:128], "dev": ctrl["train"][128:]}
            if stage == "learn"
            else {"anchors": ctrl["train"][:64], "test": ctrl["test"]}
        )
        for name, rows in groups.items():
            dest = out / ("control-" + name + ".pt")
            if not dest.exists():
                torch.save(encode([control(r["text"]) for r in rows], [r["y"] for r in rows]), dest)
        commit()
    start = time.time()
    items = [
        (k, e)
        for k, e in data["episodes"].items()
        if (e["stage"] == "test") == (stage == "test") and (not icl or e["stage"] != "train")
    ]
    for i, (k, e) in enumerate(items):
        dest = out / (("icl-" if icl else "") + k + ".pt")
        if dest.exists():
            continue
        rows = e["q"] if icl else e["s"] + e["q"]
        result = encode([patient(e, r["text"], icl) for r in rows], [r["y"] for r in rows], 8 if icl else 32)
        tmp = dest.with_suffix(".tmp")
        torch.save(result, tmp)
        tmp.replace(dest)
        if i % 10 == 0:
            print("features", i, len(items), k, round(time.time() - start), flush=True)
            commit()
    handle.remove()
    commit()
