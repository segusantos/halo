"""Package 013_reported_repair files and launch an HF Job on H200."""

import argparse
import base64
import hashlib
import json
import os
import subprocess
import zlib
from pathlib import Path

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
ARTIFACTS = "segusantos/halo-wsp-012-dec13"
BUCKET = "segusantos/halo-wsp-013-dec13"


def load_dotenv():
    env = os.environ.copy()
    env_path = Path("/home/segundo_santos4/halo-comp/halo-private/.env")
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip("\"'"))
    if not env.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN not found")
    return env


def build_payload(directory: Path):
    bundle = {}
    for p in sorted(directory.iterdir()):
        if p.is_file() and (p.suffix == ".py" or p.name == "Paneles.json"):
            bundle[p.name] = p.read_text()
    raw = json.dumps(bundle).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    encoded = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
    return digest, encoded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--cmd", required=True, help="Command to run inside /tmp/run013, e.g. 'python v2_physics_probe.py'")
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default="1h")
    parser.add_argument("--extra-env", action="append", default=[], help="KEY=VAL")
    parser.add_argument("--extra-secret", action="append", default=[], help="SECRET_NAME or SECRET_NAME=VAL")
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    digest, encoded = build_payload(here)
    bootstrap = (
        'set -eu; export HOST_ROOT="$PWD"; mkdir -p /tmp/run013; cd /tmp/run013; '
        "python -c 'import sys,hashlib,zlib,base64,pathlib,json\n"
        'raw=zlib.decompress(base64.b64decode("".join(sys.argv[2:])))\n'
        "assert hashlib.sha256(raw).hexdigest()==sys.argv[1]\n"
        "for k,v in json.loads(raw).items():\n"
        " assert pathlib.Path(k).name==k\n"
        " pathlib.Path(k).write_text(v)\n"
        '\' "$@"; '
        "nvidia-smi --query-gpu=name,memory.total --format=csv; "
        + args.cmd
    )

    env = load_dotenv()

    cmd = [
        "hf",
        "jobs",
        "run",
        "-d",
        "--flavor",
        args.flavor,
        "--timeout",
        args.timeout,
        "--label",
        f"name={args.name}",
        "-e",
        f"ARTIFACTS={ARTIFACTS}",
        "-e",
        f"ARTIFACT_BUCKET={BUCKET}",
        "-e",
        "HF_HUB_DISABLE_PROGRESS_BARS=1",
        "-e",
        "HF_HUB_DISABLE_TELEMETRY=1",
        "-e",
        "HF_HUB_DISABLE_XET=1",
        "-e",
        "HF_HUB_DOWNLOAD_TIMEOUT=240",
        "-e",
        "OMP_NUM_THREADS=2",
        "-e",
        "PYTHONUNBUFFERED=1",
        "-e",
        "TOKENIZERS_PARALLELISM=false",
        "-e",
        f"RUN_ID={args.name}",
        "-s",
        "HF_TOKEN",
    ]
    for item in args.extra_env:
        cmd.extend(["-e", item])
    for item in args.extra_secret:
        cmd.extend(["-s", item])
    chunks = [encoded[i : i + 30000] for i in range(0, len(encoded), 30000)]
    cmd.extend([IMAGE, "bash", "-c", bootstrap, "wsp", digest, *chunks])

    res = subprocess.run(cmd, env=env, text=True, capture_output=True)
    print(res.stdout)
    if res.stderr:
        print(res.stderr)
    raise SystemExit(res.returncode)


if __name__ == "__main__":
    main()
