"""Standalone data generation and training entry points. See README for images."""

import argparse
import json
from pathlib import Path

from evaluate import resolve
from train import MODEL, REV, train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["capture", "sample", "evolve", "pool", "score", "train"])
    p.add_argument("--episodes", type=Path)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--input", type=Path, help="Exact training input JSON for the selected run")
    p.add_argument("--name", default="evolved")
    p.add_argument("--workspace", type=Path, default=Path.cwd())
    p.add_argument("--adapter", help="Optional warm-start checkpoint for sampling or training")
    p.add_argument("--prompted", action="store_true")
    a = p.parse_args()
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    model = resolve(a.model, REV if a.model == MODEL else None) if a.action in ("train", "sample", "capture") else None
    if a.action == "train":
        if a.input is None:
            p.error("train needs --input")
        d = json.loads(a.input.read_text())
        if d.get("init") and a.adapter:
            target = root / d["init"] / "adapter"
            import shutil

            shutil.copytree(resolve(a.adapter), target, dirs_exist_ok=True)
        train(
            model,
            root,
            a.name,
            d,
            workspace=a.workspace.resolve(),
            warm_script=Path(__file__).resolve().parents[3] / "train_offline_grpo_from_sft.py",
        )
        return
    if a.episodes is None:
        p.error("provide --episodes")
    data = json.loads(a.episodes.read_text())
    data["episodes"] = {k: e for k, e in data["episodes"].items() if e["stage"] == "train"}
    data["controls"].pop("test", None)
    folder = root / "features"
    label = "prompted" if a.prompted else a.name if a.adapter else "untrained"
    path = root / f"train-{label}.json"
    if a.action == "capture":
        from features import extract

        extract(model, data, folder, "learn")
    elif a.action == "sample":
        from generate import generate

        generate(model, resolve(a.adapter) if a.adapter else None, data, folder, "train", path, 7, hint=a.prompted)
    elif a.action == "evolve":
        from evolve import evolve

        if label != "untrained":
            p.error("evolution starts from unprompted base samples")
        r = evolve(data, folder, json.loads(path.read_text()), root / "search")
        (root / "evolved-input.json").write_text(json.dumps(r["dataset"]))
    elif a.action == "pool":
        from pool import pool

        r = pool(data, folder, json.loads((root / "search/summary.json").read_text()), root / "pooled.json")
        (root / "pooled-input.json").write_text(json.dumps(r["dataset"]))
    elif a.action == "score":
        from measure import grade, save

        save(
            root / f"scores-{label}.json",
            grade(data, folder, "train", {label: json.loads(path.read_text())}, refs=True),
        )


if __name__ == "__main__":
    main()
