"""Prepare local files for review. No network calls or uploads."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def write(p, x):
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=Path, required=True)
    p.add_argument("--decision", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data = json.loads(a.episodes.read_text())
    d = json.loads(a.decision.read_text())
    train = json.loads(a.input.read_text())
    out = a.out
    out.mkdir(exist_ok=True, parents=True)
    evaluation = dict(
        episodes={k: v for k, v in data["episodes"].items() if v["stage"] == "test"},
        controls={"train": data["controls"]["train"][:64], "test": data["controls"]["test"]},
    )
    write(out / "evaluation.json", evaluation)
    write(out / "decision.json", d)
    write(out / "training-input.json", train)
    write(
        out / "training-episodes.json",
        dict(
            episodes={k: v for k, v in data["episodes"].items() if v["stage"] == "train"},
            controls={"train": data["controls"]["train"]},
        ),
    )
    write(
        out / "development-episodes.json",
        dict(
            episodes={k: v for k, v in data["episodes"].items() if v["stage"] == "dev"},
            controls={"train": data["controls"]["train"]},
        ),
    )
    for name, rows in [("train", train["rows"]), ("internal", train["held"])]:
        (out / (name + ".jsonl")).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    shutil.copy(Path(__file__).with_name("sources.json"), out / "sources.json")
    write(
        out / "hashes.json",
        {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(out.iterdir())
            if f.is_file() and f.name != "hashes.json"
        },
    )


if __name__ == "__main__":
    main()
