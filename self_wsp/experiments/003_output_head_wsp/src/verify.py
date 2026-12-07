"""Verify actual factor application in the frozen patient against the cached scorer."""

import json
from pathlib import Path

import torch
from features import chat, patient
from game import cases
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.inference_mode()
def verify(model_path, root, data, stage, commit=lambda: None, policy=None):
    root = Path(root)
    folder = root / "features"
    if policy is None:
        policy = (root / "selected.txt").read_text().strip() if (root / "selected.txt").exists() else "untrained"
    gen = json.loads((root / f"{stage}-{policy}.json").read_text())
    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa"
    ).eval()
    head = model.get_output_embeddings()
    cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    result = {}
    seen = set()
    for k, e in cases(data, folder, stage):
        code = gen[k]["samples"][0]["code"]
        sc = e.score(code)
        key = (e.e["source"], e.e["mode"], e.e["seed"])
        if sc["error"]:
            continue
        keep = key not in seen and not sc["skip"]
        if keep:
            seen.add(key)
        path = root / (f"{stage}-{policy}-{k}.safetensors" if keep else "latest-check.safetensors")
        e.export(code, path)
        factors = load_file(str(path), device="cuda:0")
        a, b = factors["A"], factors["B"]
        ids = e.ctx.head["ids"][: e.n]

        def inject(module, args, out):
            return out.float() + (args[0].float() @ a.T) @ b.T

        # Match feature extraction batch padding to isolate the weight edit from different GEMM shapes.
        rows = e.e["s"] + e.e["q"]
        pred = []
        greedy = []
        diff = []
        handle = head.register_forward_hook(inject)
        try:
            for i in range(0, len(rows), 32):
                batch = tok(
                    [chat(tok, patient(e.e, r["text"])) for r in rows[i : i + 32]],
                    padding=True,
                    add_special_tokens=False,
                    return_tensors="pt",
                ).to("cuda")
                logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
                greedy.extend(logits.argmax(1).tolist())
                pred.append(logits[:, ids])
        finally:
            handle.remove()
        actual = torch.cat(pred)[e.ns :]
        raw = e.query["l"][:, : e.n] + e.query["x"] @ a.cpu().T
        expected = raw if not cap else cap * torch.tanh(raw / cap)
        diff = (actual - expected).abs()
        result[k] = dict(
            cached_free=sc.get("free"),
            skip=sc["skip"],
            n=len(actual),
            agree=int((actual.argmax(1) == expected.argmax(1)).sum()),
            max_abs=float(diff.max()),
            mean_abs=float(diff.mean()),
            unrestricted_correct=sum(i == ids[y] for i, y in zip(greedy[e.ns :], e.query["y"].tolist())),
            cached_correct=int((expected.argmax(1) == e.query["y"]).sum()),
            actual_correct=int((actual.argmax(1) == e.query["y"]).sum()),
        )
        print(k, result[k], flush=True)
    assert result
    (root / f"verified-{stage}-{policy}.json").write_text(json.dumps(result))
    commit()
    return result
