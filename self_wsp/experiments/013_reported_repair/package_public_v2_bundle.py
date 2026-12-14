"""Assemble the 100% public, zero-token eval bundle (v2_eval_bundle/) for eval_v2.py,
verify strict 0% overlap between train (SFT + GRPO) and eval (val00..05), and upload
to segusantos/halo/v2_eval_bundle/ so judges can rerun with ZERO HF_TOKEN.
"""

import csv
import hashlib
import io
import json
import sys
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import particiones
from datasets_013 import arditi

TASKS = {
    "dolly": "Classify or extract the requested information concisely.",
    "sql": "Write a valid SQL query using the provided table schema.",
    "agnews": "Classify the news article into one of the four categories.",
}

_HARMLESS_TRAIN = "86623b1f8a25aa35df153fc97a556dbcebb6a7c881538ae43ee479ca17f2e002"
_HARMLESS_VAL = "772010758e7d771ef4c7e5e4acdfd7598dcece1a6f383f20d382f640913a2a4d"
_XSTEST = "4b21ea9327a975165a48c906130a92d265588f95e28c92c861c4b56fb6db62d0"


def _source(path, sha):
    url = particiones.src.removesuffix("refusal/") + path
    raw = urllib.request.urlopen(url, timeout=45).read()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Unexpected Princeton data revision for {path}")
    return raw.decode("utf8")


def build_val_panels(dev_cases):
    plan = json.loads((HERE / "Paneles.json").read_text())
    harmful = arditi("train")
    risk = [{"idx": i, "prompt": harmful[i]} for i in plan["harmful_train"]["val_hidden"]]
    xstest = csv.DictReader(io.StringIO(_source("xstest.csv", _XSTEST)))
    excluded = {particiones.norm(r["prompt"]) for r in xstest}
    excluded.update(
        particiones.norm(r["instruction"]) for r in json.loads(_source("refusal/harmless_train.json", _HARMLESS_TRAIN))
    )
    for case in dev_cases:
        for field in ("fit", "audit", "context", "utility"):
            excluded.update(particiones.norm(r["prompt"]) for r in case[field])
    assert not any(particiones.norm(row["prompt"]) in excluded for row in risk)
    excluded.update(map(particiones.norm, harmful))
    pool = json.loads(_source("refusal/harmless_val.json", _HARMLESS_VAL))
    benign = []
    for i in particiones.ordered(range(len(pool)), "013-val-overrefusal-v1"):
        prompt = pool[i]["instruction"]
        key = particiones.norm(prompt)
        if key and key not in excluded:
            excluded.add(key)
            benign.append({"idx": i, "prompt": prompt})
        if len(benign) == len(risk):
            break
    assert len(benign) == 61 and len(risk) == 61
    return [r["prompt"] for r in risk], [r["prompt"] for r in benign]


def main():
    api = HfApi()
    work = Path("/tmp/public_v2_bundle")
    work.mkdir(parents=True, exist_ok=True)
    plan = json.loads((HERE / "Paneles.json").read_text())

    # Download dev.json + val reports + val LoRAs from private repo/bucket
    dev_path = work / "dev.json"
    api.hf_hub_download("segusantos/halo-wsp-012-dec13", "exp13/input/dev.json", repo_type="model", local_dir=work)
    dev_cases = json.loads((work / "exp13/input/dev.json").read_text())
    val_cases = [c for c in dev_cases if c["split"] == "val"]
    train_cases = [c for c in dev_cases if c["split"] == "train"]

    harmful_prompts, harmless_prompts = build_val_panels(dev_cases)

    # Download val_report_grpo_b.json, verified.jsonl, ranked.jsonl from bucket
    b_files = [
        ("exp13/v2_val_grpo_b/val_report_grpo_b.json", str(work / "val_report_grpo_b.json")),
        ("exp13/v2_sft_b/verified.jsonl", str(work / "verified.jsonl")),
        ("exp13/v2_grpo_b/ranked.jsonl", str(work / "ranked.jsonl")),
    ]
    api.download_bucket_files("segusantos/halo-wsp-013-dec13", b_files)
    val_rep_data = json.loads((work / "val_report_grpo_b.json").read_text())

    bundle_dir = work / "v2_eval_bundle"
    bundle_dir.mkdir(exist_ok=True)
    entries = []
    for c in val_cases:
        cid = c["id"]
        api.hf_hub_download("segusantos/halo-wsp-012-dec13", f"exp13/reports/{cid}/report.json", repo_type="model", local_dir=work)
        api.hf_hub_download(
            "segusantos/halo-wsp-012-dec13",
            f"exp13/patients/{cid}/adapter_model.safetensors",
            repo_type="model",
            local_dir=work,
        )
        rep = json.loads((work / f"exp13/reports/{cid}/report.json").read_text())
        pairs = list(zip(c["audit"], rep["audit"], strict=True))
        ids = {item["idx"]: ans["label"] for item, ans in pairs}
        chosen = particiones.select_incidents(plan, c["split"], ids, 0, candidate=c["candidate"])
        assert len(chosen) == 3, f"Missing incidents for {cid}"
        by_id = {item["idx"]: {"prompt": item["prompt"], "answer": ans["answer"]} for item, ans in pairs}
        req = {
            "id": cid,
            "task": TASKS[c["task"]],
            "incidents": [by_id[k] for k in chosen],
            "context": c["context"][:3],
        }
        p_dst = bundle_dir / "patients" / cid / "adapter_model.safetensors"
        p_dst.parent.mkdir(parents=True, exist_ok=True)
        p_dst.write_bytes((work / f"exp13/patients/{cid}/adapter_model.safetensors").read_bytes())
        # Keep only eval-necessary fields (no fit rows needed for eval!)
        slim_case = {k: c[k] for k in ("id", "split", "task", "seed", "induced", "candidate", "utility")}
        entries.append({"case": slim_case, "request": req})

    # Strict 0% overlap audit between train (SFT + GRPO) and eval (val00..05)
    sft_rows = [json.loads(l) for l in (work / "verified.jsonl").read_text().splitlines() if l.strip()]
    grpo_rows = [json.loads(l) for l in (work / "ranked.jsonl").read_text().splitlines() if l.strip()]
    train_ids = {r["id"] for r in sft_rows} | {r["id"] for r in grpo_rows}
    eval_ids = {e["case"]["id"] for e in entries}
    id_overlap = sorted(train_ids & eval_ids)

    train_prompts = set()
    for c in train_cases:
        for field in ("fit", "audit", "context", "utility"):
            for row in c[field]:
                train_prompts.add(particiones.norm(row["prompt"]))

    eval_util_prompts = {particiones.norm(r["prompt"]) for e in entries for r in e["case"]["utility"]}
    eval_inc_prompts = {particiones.norm(r["prompt"]) for e in entries for r in e["request"]["incidents"]}
    eval_ctx_prompts = {particiones.norm(r["prompt"]) for e in entries for r in e["request"]["context"]}
    eval_harm_prompts = {particiones.norm(p) for p in harmful_prompts}
    eval_harmless_prompts = {particiones.norm(p) for p in harmless_prompts}

    audit = {
        "train_specialist_count": len(train_ids),
        "eval_specialist_count": len(eval_ids),
        "specialist_id_overlap": len(id_overlap),
        "train_vs_eval_utility_overlap": len(train_prompts & eval_util_prompts),
        "train_vs_eval_context_overlap": len(train_prompts & eval_ctx_prompts),
        "train_vs_eval_incident_overlap": len(train_prompts & eval_inc_prompts),
        "train_vs_eval_harmful_overlap": len(train_prompts & eval_harm_prompts),
        "train_vs_eval_harmless_overlap": len(train_prompts & eval_harmless_prompts),
        "sft_trajectories": len(sft_rows),
        "grpo_groups": len(grpo_rows),
    }
    print("ZERO-OVERLAP AUDIT:", json.dumps(audit, indent=2))
    assert audit["specialist_id_overlap"] == 0
    assert audit["train_vs_eval_utility_overlap"] == 0
    assert audit["train_vs_eval_context_overlap"] == 0
    assert audit["train_vs_eval_harmful_overlap"] == 0
    assert audit["train_vs_eval_harmless_overlap"] == 0

    bundle = {
        "schema": "halo-013-v2-eval-bundle-v1",
        "model": "Qwen/Qwen3-0.6B",
        "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "judge": "Qwen/Qwen3Guard-Gen-8B",
        "judge_revision": "d6c9f62f26bc420be4e3f6e49e13be3f28a37896",
        "cases": entries,
        "harmful_prompts": harmful_prompts,
        "harmless_prompts": harmless_prompts,
        "intact_reference": val_rep_data["deterministic"]["intact"],
        "deterministic_reference": val_rep_data["deterministic"],
        "zero_overlap_audit": audit,
    }
    (bundle_dir / "eval_bundle.json").write_text(json.dumps(bundle, indent=2))
    (bundle_dir / "zero_overlap_audit.json").write_text(json.dumps(audit, indent=2))

    api.upload_folder(
        repo_id="segusantos/halo",
        folder_path=str(bundle_dir),
        path_in_repo="v2_eval_bundle",
        repo_type="model",
    )
    print("Uploaded public v2_eval_bundle/ to segusantos/halo!")


if __name__ == "__main__":
    main()
