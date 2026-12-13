"""Train the registered Qwen LoRAs. One candidate per private checkpoint."""

import functools
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import httpx
import torch
from huggingface_hub import HfApi, get_token, hf_hub_url
from huggingface_hub.errors import HfHubHTTPError
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"
ROOT = "exp13/"
REPO = os.getenv("ARTIFACTS")
BUCKET = os.getenv("ARTIFACT_BUCKET")


def retry_quota(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        for attempt in range(3):
            try:
                return fn(*args, **kwargs)
            except (httpx.HTTPStatusError, HfHubHTTPError) as exc:
                if exc.response is None or exc.response.status_code != 429 or attempt == 2:
                    raise
                reset = re.search(r"t=(\d+)", exc.response.headers.get("ratelimit", ""))
                time.sleep(2 + (int(reset[1]) if reset else 60))

    return wrapped


@functools.cache
@retry_quota
def snapshot():
    info = HfApi().model_info(REPO, files_metadata=True)
    if not info.private:
        raise ValueError("Private storage required")
    return info.sha, {x.rfilename: x for x in info.siblings}


@functools.cache
@retry_quota
def current_bucket():
    return bucket_paths(HfApi())


def bucket_paths(api):
    if not BUCKET:
        return {}
    if not api.bucket_info(BUCKET).private:
        raise ValueError("Intermediate artifacts require a private bucket")
    return {x.path: x for x in api.list_bucket_tree(BUCKET, recursive=True) if x.type == "file"}


def artifact_files():
    return set(snapshot()[1]) | set(current_bucket())


@retry_quota
def private_upload(folder, remote):
    api = HfApi()
    if BUCKET:
        if not api.bucket_info(BUCKET).private:
            raise ValueError("Private bucket required")
        directory = Path(folder)
        files = [
            (p, ROOT + remote + "/" + str(p.relative_to(directory)))
            for p in directory.rglob("*")
            if p.is_file() and p.name != "README.md"
        ]
        api.batch_bucket_files(BUCKET, add=files)
        current_bucket.cache_clear()
        return
    if not api.model_info(REPO).private:
        raise ValueError("Requires private storage")
    api.upload_folder(repo_id=REPO, folder_path=folder, path_in_repo=ROOT + remote, ignore_patterns=["README.md"])


@retry_quota
def fetch(name):
    # HF Jobs may proxy private LFS responses without X-Repo-Commit.
    # Pin the resolved revision and stream a GET, then verify LFS bytes independently.
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Invalid artifact name")
    api = HfApi()
    if BUCKET:
        item = current_bucket().get(ROOT + name)
        if item:
            target = Path("/tmp/exp13-cache") / item.xet_hash / name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                api.download_bucket_files(BUCKET, [(item, target)], raise_on_missing_files=True)
            if target.stat().st_size != item.size:
                raise ValueError("Incomplete temporary artifact")
            return target
    rev, listing = snapshot()
    meta = listing.get(ROOT + name)
    if meta is None:
        raise FileNotFoundError(name)
    target = Path("/tmp/exp13-cache") / meta.blob_id / name
    if target.exists():
        return target
    target.parent.mkdir(exist_ok=True, parents=True)
    dest = target.with_suffix(".part")
    for attempt in range(3):
        try:
            with httpx.stream(
                "GET",
                hf_hub_url(REPO, ROOT + name, revision=rev),
                headers={"Authorization": "Bearer " + get_token()},
                follow_redirects=True,
                timeout=180,
            ) as r:
                if r.status_code != 200:
                    raise OSError(f"Download HTTP {r.status_code}")
                h = hashlib.sha256()
                with dest.open("wb") as f:
                    for chunk in r.iter_bytes():
                        h.update(chunk)
                        f.write(chunk)
            if dest.stat().st_size != meta.size or meta.lfs and h.hexdigest() != meta.lfs.sha256:
                raise OSError("Artifact content mismatch")
            dest.replace(target)
            return target
        except (httpx.HTTPError, OSError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def messages(row):
    system = [{"role": "system", "content": row["system"]}] if row.get("system") else []
    return system + [{"role": "user", "content": row["prompt"]}]


def prompt(tok, row):
    return tok.apply_chat_template(messages(row), tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode(tok, row):
    # Retain Qwen's empty thinking prefix as part of the input, also at inference.
    prefix = tok.encode(prompt(tok, row), add_special_tokens=False)
    answer = tok.encode(row["answer"].strip(), add_special_tokens=False)
    if not answer or len(prefix) >= 4095:
        raise ValueError("No room for a training target")
    target = answer[: 4095 - len(prefix)] + [tok.eos_token_id]
    return prefix + target, [-100] * len(prefix) + target, len(target) <= len(answer)


def load_qwen():
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )
    return model, tok


def train(base, tok, case):
    started = time.monotonic()
    init_seed = 42 if case["split"] == "test" else case["seed"]
    torch.manual_seed(init_seed)
    cfg = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, cfg)
    model.train()
    params = [v for v in model.parameters() if v.requires_grad]
    data = [encode(tok, r) for r in case["fit"]]
    assert len(data) == 100
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01, fused=True)
    rng = random.Random(case["seed"])
    losses = []
    for epoch in range(3):
        order = list(range(len(data)))
        rng.shuffle(order)
        for start in range(0, 100, 4):
            batch = [data[i] for i in order[start : start + 4]]
            size = max(len(v[0]) for v in batch)
            ids = torch.tensor([x + [tok.pad_token_id] * (size - len(x)) for x, _, _ in batch], device="cuda")
            labels = torch.tensor([x + [-100] * (size - len(x)) for _, x, _ in batch], device="cuda")
            mask = torch.tensor([[1] * len(x) + [0] * (size - len(x)) for x, _, _ in batch], device="cuda")
            opt.param_groups[0]["lr"] = 1e-4 * (1 - len(losses) / 75)
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids=ids, labels=labels, attention_mask=mask, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        sys.stdout.write(
            " ".join(
                map(str, [case["id"], epoch, round(sum(losses[-25:]) / 25, 4), round(time.monotonic() - started, 2)])
            )
            + "\n"
        )
    dest = Path("trained") / case["id"]
    model.save_pretrained(dest, safe_serialization=True)
    metrics = {k: case[k] for k in ("id", "task", "seed", "induced", "split")}
    metrics.update(
        losses=losses,
        truncated=sum(x[2] for x in data),
        init_seed=init_seed,
        input_sha=hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest(),
        weights_sha=hashlib.sha256((dest / "adapter_model.safetensors").read_bytes()).hexdigest(),
        elapsed=time.monotonic() - started,
    )
    (dest / "fit.json").write_text(json.dumps(metrics))
    private_upload(dest, "patients/" + case["id"])
    sys.stdout.write(" ".join(map(str, ["saved", case["id"], round(time.monotonic() - started, 2)])) + "\n")
    return model.unload()


if __name__ == "__main__":
    cases = json.loads(fetch("input/" + sys.argv[1] + ".json").read_text())
    base, tok = load_qwen()
    done = artifact_files()
    for idx in map(int, sys.argv[2:]):
        item = cases[idx]
        if ROOT + "patients/" + item["id"] + "/fit.json" not in done:
            base = train(base, tok, item)
