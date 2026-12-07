"""Warm single-request first-token latency, with and without shared-prefix KV reuse.

The program has already been written. Setup, queuing, networking, batching and
copying a reusable prefix are excluded from request latency. We report prefix
construction and cache-copy costs separately. This is not end-to-end latency.
"""

import argparse, copy, json, time, statistics, random
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from features import chat, patient
from game import cases


def size(obj):
    seen = set()
    storages = {}

    def visit(x):
        if id(x) in seen:
            return
        seen.add(id(x))
        if isinstance(x, torch.Tensor):
            z = x.untyped_storage()
            storages[z.data_ptr()] = z.nbytes()
        elif isinstance(x, dict):
            for v in x.values():
                visit(v)
        elif isinstance(x, (tuple, list)):
            for v in x:
                visit(v)
        elif hasattr(x, "__dict__") and not isinstance(x, type):
            visit(vars(x))

    visit(obj)
    return sum(storages.values())


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    x = fn()
    torch.cuda.synchronize()
    return x, 1000 * (time.perf_counter() - start)


@torch.inference_mode()
def measure(model_path, root, data, policy):
    root = Path(root)
    gen = json.loads((root / f"test-{policy}.json").read_text())
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa"
    ).eval()
    head = model.get_output_embeddings()
    torch.set_num_threads(1)

    def ids(t):
        return tok.encode(chat(tok, t), add_special_tokens=False)

    def gpu(seq):
        return torch.tensor([seq], device="cuda")

    def forward(x, past=None):
        return model(input_ids=x, past_key_values=past, use_cache=True, logits_to_keep=1)

    for _ in range(4):
        forward(gpu(ids("Warm up the model.")))
    result = {}
    seen = set()
    for k, e in cases(data, root / "features", "test"):
        key = e.e["source"], e.e["mode"]
        if key in seen:
            continue
        seen.add(key)
        code = gen[k]["samples"][0]["code"]
        sc = e.score(code)
        w = torch.zeros_like(e.original) if sc["error"] else e.weights(code)
        w = w.cuda()
        letters = e.ctx.head["ids"][: e.n]

        def hook(module, args, out):
            # B just selects vocabulary rows. Never mutate a shared embedding.
            scores = out.float()
            scores[..., letters] += args[0].float() @ w
            return scores

        row = dict(skip=sc["skip"], error=sc["error"])
        modes = ["adapter", "icl"]
        if len(seen) % 2 == 0:
            modes.reverse()
        for mode in modes:
            prompts = [ids(patient(e.e, x["text"], mode == "icl")) for x in e.e["q"]]
            common = 0
            for col in zip(*prompts):
                if len(set(col)) > 1:
                    break
                common += 1
            assert 0 < common < min(map(len, prompts))
            handle = head.register_forward_hook(hook) if mode == "adapter" else None
            try:
                prefix = gpu(prompts[0][:common])
                forward(prefix)
                pre = []
                cache = None
                for _ in range(3):
                    o, t = timed(lambda: forward(prefix))
                    cache = o.past_key_values
                    pre.append(t)
                samples = []
                matches = []
                todo = [(j, method, rep) for j in range(8) for method in ["cached", "full"] for rep in range(3)]
                random.Random(42).shuffle(todo)
                predictions = {}
                for j, method, rep in todo:
                    cached = method == "cached"
                    x = gpu(prompts[j][common:] if cached else prompts[j])
                    past, copy_ms = timed(lambda: copy.deepcopy(cache)) if cached else (None, 0.0)
                    out, ms = timed(lambda: forward(x, past))
                    predictions[j, method] = int(out.logits[0, -1, letters].argmax())
                    samples.append(dict(j=j, method=method, rep=rep, ms=ms, copy_ms=copy_ms))
                matches = sum(predictions[j, "cached"] == predictions[j, "full"] for j in range(8))
                row[mode] = dict(
                    prefix_tokens=common,
                    mean_tokens=statistics.mean(map(len, prompts[:8])),
                    prefix_ms=statistics.median(pre),
                    prefix_bytes=size(cache),
                    same_top_letter=matches,
                    samples=samples,
                    **{
                        m + "_ms": statistics.median(s["ms"] for s in samples if s["method"] == m)
                        for m in ["cached", "full"]
                    },
                )
                print(k, mode, {a: b for a, b in row[mode].items() if a != "samples"}, flush=True)
            finally:
                if handle:
                    handle.remove()
        result[k] = row
        (root / "serving.json").write_text(json.dumps(result))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["model", "out", "episodes", "policy"]:
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    d = json.loads(Path(a.episodes).read_text())
    d["episodes"] = {k: e for k, e in d["episodes"].items() if e["seed"] == 101}
    measure(a.model, a.out, d, a.policy)
