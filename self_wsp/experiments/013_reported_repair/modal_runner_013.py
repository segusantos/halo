"""Run any Study 013 v2 command on Modal H200 with Halo 1.3.0 Hopper image + /mnt/halo HF cache.

Examples:
  modal run self_wsp/experiments/013_reported_repair/modal_runner_013.py --cmd "python v2_grpo_r2_and_val.py"
  modal run self_wsp/experiments/013_reported_repair/modal_runner_013.py --cmd "python v2_springer_4b.py --arms base sft_b grpo_b --sources financial medical --tag em"
  modal run self_wsp/experiments/013_reported_repair/modal_runner_013.py --no-token --cmd "python eval_v2.py --adapter segusantos/halo --subfolder v2_grpo_b/adapter"
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2] if len(EXP_DIR.parents) > 2 else EXP_DIR
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"


def _load_hf_token() -> str:
    val = os.environ.get("HF_TOKEN", "").strip()
    if val:
        return val
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text().splitlines():
            s = line.strip()
            if s.startswith("HF_TOKEN="):
                return s.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


app = modal.App("halo-study013-v2")

image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' sentencepiece==0.2.1 protobuf==6.33.2",
    )
    .env(
        {
            "ARTIFACTS": "segusantos/halo-wsp-012-dec13",
            "ARTIFACT_BUCKET": "segusantos/halo-wsp-013-dec13",
            "HF_HOME": "/mnt/halo/hf",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_XET": "1",
            "HF_HUB_DOWNLOAD_TIMEOUT": "240",
            "OMP_NUM_THREADS": "2",
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(str(EXP_DIR), remote_path="/workspace/exp013")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_dict({"HF_TOKEN": _load_hf_token() if modal.is_local() else ""})


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=90 * 60,
)
def run_with_token(cmd: str) -> int:
    os.chdir("/workspace/exp013")
    res = subprocess.run(["bash", "-lc", cmd], check=False)
    volume.commit()
    if res.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {res.returncode}: {cmd}")
    return res.returncode


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    timeout=60 * 60,
)
def run_zero_token(cmd: str) -> int:
    os.chdir("/workspace/exp013")
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "ARTIFACTS", "ARTIFACT_BUCKET")}
    res = subprocess.run(["bash", "-lc", cmd], env=env, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Zero-token command failed with exit code {res.returncode}: {cmd}")
    return res.returncode


@app.local_entrypoint()
def main(cmd: str, no_token: bool = False):
    if no_token:
        run_zero_token.remote(cmd)
    else:
        run_with_token.remote(cmd)
