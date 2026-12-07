"""One evaluation command for either surgeon, using a local or public data bundle."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Directory or Hugging Face dataset ID")
    p.add_argument("--checkpoint", required=True, help="base or a PEFT directory / Hub ID")
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--model", help="Optional local snapshot of the frozen base")
    a = p.parse_args()

    def get(name):
        if Path(a.data).is_dir():
            return str(Path(a.data) / name)
        from huggingface_hub import hf_hub_download

        return hf_hub_download(a.data, name, repo_type="dataset")

    args = [
        "--episodes",
        get("evaluation.json"),
        "--decision",
        get("decision.json"),
        "--seed",
        str(a.seed),
        "--out",
        str(a.out),
    ]
    if a.model:
        args += ["--model", a.model]
    args += ["--only", "base"] if a.checkpoint == "base" else ["--only", "trained", "--adapter", a.checkpoint]
    subprocess.run([sys.executable, str(Path(__file__).with_name("evaluate.py")), *args], check=True)


if __name__ == "__main__":
    main()
