"""Stage the registered inputs, or mirror private evaluation JSONs locally for analysis."""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import patients
from huggingface_hub import HfApi


def stage(folder):
    expected = json.loads(Path("results/fit.json").read_text())["input_sha256"]
    if any(p.startswith(patients.ROOT) for p in patients.artifact_files()):
        raise FileExistsError("Use empty private storage to avoid mixing study runs")
    with tempfile.TemporaryDirectory() as root:
        for stem, sha in expected.items():
            name = stem + ".json"
            data = (folder / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError("Different frozen data: " + name)
            (Path(root) / name).write_bytes(data)
        patients.private_upload(Path(root), "input")


def mirror(folder):
    dest = folder / "cache" / "exp13"
    api = HfApi()
    if not api.model_info(patients.REPO).private:
        raise ValueError("Private storage required")
    bucket = patients.bucket_paths(api)
    files = set(api.list_repo_files(patients.REPO)) | set(bucket)
    queued = []
    for name in sorted(files):
        if not name.startswith(patients.ROOT) or not name.endswith(".json"):
            continue
        key = name[len(patients.ROOT) :]
        if Path(key).is_absolute() or ".." in Path(key).parts:
            raise ValueError("Invalid path")
        if key.startswith(("generations/", "smoke/")):
            continue
        out = dest / key
        out.parent.mkdir(parents=True, exist_ok=True)
        if name in bucket:
            queued.append((bucket[name], out))
        else:
            shutil.copyfile(patients.fetch(key), out)
    if queued:
        api.download_bucket_files(patients.BUCKET, queued, raise_on_missing_files=True)
    for stem in ["dev", "exam"]:
        name = stem + ".json"
        shutil.copyfile(dest / "input" / name, folder / name)
    sys.stdout.write("Snapshot saved. Keep the mirror private.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["stage", "mirror"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    (stage if args.action == "stage" else mirror)(args.directory)
