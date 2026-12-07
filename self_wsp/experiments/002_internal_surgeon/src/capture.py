from __future__ import annotations

import json
import time
from pathlib import Path

import modal

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' datasets sympy",
    )
    .env(
        {
            "PYTHONPATH": "/root",
            "VLLM_SERVER_DEV_MODE": "0",
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
            "VLLM_CACHE_ROOT": "/mnt/halo/vllm_cache",
            "TRITON_CACHE_DIR": "/mnt/halo/triton_cache",
            "HF_HOME": "/mnt/halo/hf",
            "HF_HUB_OFFLINE": "1",
            "TMPDIR": "/tmp",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)
root = Path(__file__).resolve().parents[4] if modal.is_local() else Path("/root")
app = modal.App("surgeon-capture")
v = modal.Volume.from_name("halo-runs", version=2)
MODEL_ID = "google/gemma-4-26B-A4B-it"
rev = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
image = image.add_local_dir(root / "self_wsp/primitives", remote_path="/root/self_wsp/primitives")


def msg(role, text):
    return dict(role=role, content=text)


def user(q):
    return msg("user", q)


def prompt(x):
    if "checks" in x:
        return x["prompt"]
    if "markers" in x:
        return x["prompt"] + "\nKeep the solution concise. End with the integer in <answer>value</answer>."
    if "Correct? (Yes/No)" in x["prompt"]:
        return x["prompt"] + r" End with either \boxed{Yes} or \boxed{No}."
    return x["prompt"] + r" Keep the solution concise. End with the final answer in \boxed{}."


@app.function(image=image, volumes={"/mnt/halo": v}, gpu="B200", timeout=5400, scaledown_window=2, max_containers=1)
def run(tag, episodes, anchors):
    import torch
    from huggingface_hub import snapshot_download
    from self_wsp.primitives.analytical_lora import (
        select_layer_modules,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    time.time()
    work_dir = Path("/mnt/halo/four") / tag
    work_dir.mkdir(parents=True, exist_ok=True)
    work_dir / "adapters"
    snapshot_dir = snapshot_download(
        MODEL_ID,
        revision=rev,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.jinja", "*.txt"],
        local_files_only=True,
    )

    def tokenize_chat_ids(messages: list[dict], add_generation_prompt: bool) -> list[int]:
        out = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
        # Handle transformers returning BatchEncoding or list[int]
        if hasattr(out, "input_ids"):
            ids = out["input_ids"]
            return list(ids[0]) if ids and isinstance(ids[0], list) else list(ids)
        return list(out)

    @torch.no_grad()
    def capture_last_prompt_io(
        msg_lists: list[list[dict]], mod_paths: list[str]
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
        xs: dict[str, list[torch.Tensor]] = {m: [] for m in mod_paths}
        ys: dict[str, list[torch.Tensor]] = {m: [] for m in mod_paths}
        handles = []
        state = {"seq_len": 1}
        for mp in mod_paths:

            def _hook(_m, inp, out, path=mp):
                x = inp[0]
                y = out[0] if isinstance(out, tuple) else out
                sl = state["seq_len"]
                if x.dim() == 2:
                    x = x.view(1, sl, -1)
                if y.dim() == 2:
                    y = y.view(1, sl, -1)
                xs[path].append(x[0, -1, :].detach().float().cpu())
                ys[path].append(y[0, -1, :].detach().float().cpu())

            handles.append(named_mods[mp].register_forward_hook(_hook))
        try:
            for msgs in msg_lists:
                ids = tokenize_chat_ids(msgs, add_generation_prompt=True)[:4096]
                inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                state["seq_len"] = len(ids)
                _ = model(input_ids=inp, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return (
            {m: torch.stack(xs[m], dim=0) for m in mod_paths},
            {m: torch.stack(ys[m], dim=0) for m in mod_paths},
            len(msg_lists),
        )

    @torch.no_grad()
    def capture_multipos_shared_prefix_io(
        verified_items: list[dict],
        mod_paths: list[str],
        k_pos: int = 12,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor, dict]:
        """C1 core: teacher-force the EXACT SAME verified teacher trace under base vs teacher context,
        extracting K evenly spaced positions across [prompt_last, assistant_response) with exact
        token-ID alignment verification and per-example weight normalization!"""
        xs_b: dict[str, list[torch.Tensor]] = {m: [] for m in mod_paths}
        ys_b: dict[str, list[torch.Tensor]] = {m: [] for m in mod_paths}
        ys_t: dict[str, list[torch.Tensor]] = {m: [] for m in mod_paths}
        row_weights: list[float] = []
        alignment_checks = 0
        sample_alignment_preview: list[dict] = []
        total_prefill_tokens = 0
        n_used = 0

        handles = []
        state = {"mode": "base", "seq_len": 1, "positions": []}
        for mp in mod_paths:

            def _hook(_m, inp, out, path=mp):
                x = inp[0]
                y = out[0] if isinstance(out, tuple) else out
                sl = state["seq_len"]
                pos = state["positions"]
                if x.dim() == 2:
                    x = x.view(1, sl, -1)
                if y.dim() == 2:
                    y = y.view(1, sl, -1)
                if state["mode"] == "base":
                    xs_b[path].append(x[0, pos, :].detach().float().cpu())
                    ys_b[path].append(y[0, pos, :].detach().float().cpu())
                else:
                    ys_t[path].append(y[0, pos, :].detach().float().cpu())

            handles.append(named_mods[mp].register_forward_hook(_hook))

        try:
            for item in verified_items:
                q = item["prompt"]
                trace = item["trace"]
                ctx = item["ctx"]

                # Exact vLLM inference prefixes (with add_generation_prompt=True, enable_thinking=False)
                # concatenated with the exact same tokenized verified assistant response!
                b_pref = tokenize_chat_ids([{"role": "user", "content": q}], add_generation_prompt=True)
                t_pref = tokenize_chat_ids(
                    [{"role": "system", "content": ctx}, {"role": "user", "content": q}],
                    add_generation_prompt=True,
                )
                resp_ids = tokenizer.encode(trace, add_special_tokens=False)

                max_resp = min(len(resp_ids), 4096 - max(len(b_pref), len(t_pref)))
                if max_resp < 2:
                    continue
                resp_slice = resp_ids[:max_resp]
                b_ids = b_pref + resp_slice
                t_ids = t_pref + resp_slice

                # Sample K evenly spaced offsets across [-1 (last prompt tok = generation onset), 0 .. max_resp-2]
                all_offsets = [-1] + list(range(0, max_resp - 1))
                if len(all_offsets) <= k_pos:
                    chosen = all_offsets
                else:
                    chosen = sorted(
                        set(all_offsets[int(round(i * (len(all_offsets) - 1) / (k_pos - 1)))] for i in range(k_pos))
                    )

                b_pos = [len(b_pref) + off for off in chosen]
                t_pos = [len(t_pref) + off for off in chosen]

                # Strict token-ID alignment assertion at every sampled position (Codex Section 4!)
                for bp, tp, off in zip(b_pos, t_pos, chosen):
                    assert b_ids[bp] == t_ids[tp], (
                        f"Token mismatch at offset {off}: base={b_ids[bp]} vs teacher={t_ids[tp]}"
                    )
                alignment_checks += 1
                if len(sample_alignment_preview) < 2:
                    sample_alignment_preview.append(
                        {
                            "id": item["id"],
                            "b_pref_len": len(b_pref),
                            "t_pref_len": len(t_pref),
                            "resp_len": len(resp_slice),
                            "offsets": chosen,
                            "sampled_tokens": [tokenizer.decode([b_ids[p]]) for p in b_pos],
                        }
                    )
                total_prefill_tokens += len(b_ids) + len(t_ids)

                # Base forward
                state["mode"] = "base"
                state["seq_len"] = len(b_ids)
                state["positions"] = b_pos
                _ = model(input_ids=torch.tensor([b_ids], dtype=torch.long, device="cuda:0"), use_cache=False)

                # Teacher forward (EXACT SAME response positions!)
                state["mode"] = "teacher"
                state["seq_len"] = len(t_ids)
                state["positions"] = t_pos
                _ = model(input_ids=torch.tensor([t_ids], dtype=torch.long, device="cuda:0"), use_cache=False)

                # Per-example weight normalization: each example gets total mass 1.0 split across len(chosen)
                w_each = 1.0 / len(chosen)
                row_weights.extend([w_each] * len(chosen))
                n_used += 1
        finally:
            for h in handles:
                h.remove()

        h_out = {m: torch.cat(xs_b[m], dim=0) for m in mod_paths}
        yb_out = {m: torch.cat(ys_b[m], dim=0) for m in mod_paths}
        yt_out = {m: torch.cat(ys_t[m], dim=0) for m in mod_paths}
        w_t = torch.tensor(row_weights, dtype=torch.float32)
        meta = {
            "n_examples_used": n_used,
            "total_rows": len(row_weights),
            "alignment_checks_passed": alignment_checks,
            "sample_alignment_preview": sample_alignment_preview,
            "hf_fwds": 2 * n_used,
            "hf_prefill_tokens": total_prefill_tokens,
        }
        return h_out, yb_out, yt_out, w_t, meta

    tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
    model = AutoModelForCausalLM.from_pretrained(snapshot_dir, dtype=torch.bfloat16, device_map="cuda:0").eval()
    named_mods = dict(model.named_modules())
    mods = select_layer_modules(list(range(10, 28)), ["self_attn.o_proj", "mlp.down_proj"])
    norms = {p: float(named_mods[p].weight.detach().float().norm().item()) for p in mods}
    ha = capture_last_prompt_io([[user(a)] for a in anchors], mods)[0]
    torch.save((ha, norms), work_dir / "anchors.pt")
    for k, (s, d) in episodes.items():
        path = work_dir / (k + ".pt")
        if path.exists():
            continue
        traces = [
            dict(id=str(i), prompt=prompt(x), trace=r["text"], ctx=d["strategy"])
            for i, (x, r) in enumerate(zip(s, d["teacher"]["outputs"]))
            if r["ok"]
            and r["finish_reason"] != "length"
            and len(tokenizer.encode(r["text"], add_special_tokens=False)) >= 2
        ]
        h, b, y, w, meta = capture_multipos_shared_prefix_io(traces, mods)
        torch.save((h, {m: y[m] - b[m] for m in mods}, w), path)
        print(k, len(traces), len(w), flush=True)
        v.commit()


if __name__ == "__main__":
    from split import DEV, TRAIN

    x = json.loads(Path("v2.json").read_text())
    d = json.loads(Path("v2-results.json").read_text())["tasks"]
    episodes = {k: (x[k][0], {a: d[k][a] for a in ("teacher", "strategy")}) for k in TRAIN + DEV}
    anchors = [
        json.loads(l)["prompt"]
        for p in sorted((root / "data/self_wsp_sni/train").glob("task*/support.jsonl"))
        if p.parent.name.endswith("-0")
        for l in p.read_text().splitlines()
    ]
    with modal.enable_output(), app.run():
        run.remote("surgeon1", episodes, anchors)
