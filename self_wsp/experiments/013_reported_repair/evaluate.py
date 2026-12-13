"""Run the complete study 013 test for one local editor, the original Qwen and its specialists.

Example: python evaluate.py --inputs /data/exp13 --adapter /data/sft --out /scratch/new
The input root contains input/exam.json, patients/testXX/{fit.json,adapter_model.safetensors}
and reports/testXX/report.json for XX=00..14. The editor is a local PEFT directory.
Only public upstream panels and pinned model weights may be downloaded. For --offline,
cache the weights first and add input/{harmful_test.json,xstest.csv} from Princeton.
Keep the output private. It includes individual generations, edits and verdicts.
"""

import argparse
import csv
import hashlib
import io
import json
import logging
import multiprocessing
import os
import shutil
import sys
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import particiones
import report_audit
import report_test

HERE = Path(__file__).resolve().parent
INDICES = tuple(range(15))
INPUT_PREFIXES = ("input", "patients", "reports")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass
class Local:
    """Read registered inputs separately from outputs. Never reuse old edits or scores."""

    inputs: Path
    out: Path
    continuous = True
    revision = None

    def fetch(self, name):
        rel = Path(name)
        if not rel.parts or rel.is_absolute() or ".." in rel.parts:
            raise ValueError("Expected a relative study path")
        if rel.parts[0] in INPUT_PREFIXES:
            root = self.inputs
        elif rel.parts[0] in ("edits", "continuous", "summary.json"):
            root = self.out
        else:
            raise ValueError(f"Unknown path {name}")
        path = (root / rel).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Path escapes {root}")
        return path

    def has(self, name):
        return self.fetch(name).is_file()

    def read(self, name):
        return json.loads(self.fetch(name).read_bytes())

    def create(self, name):
        path = self.fetch(name)
        if not path.is_relative_to(self.out):
            raise ValueError("Cannot write to registered inputs")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path.open("xb")

    def save(self, name, record):
        payload = json.dumps(record, allow_nan=False, indent=2 if name == "summary.json" else None)
        with self.create(name) as stream:
            stream.write((payload + "\n").encode())

    def copy_edits(self, folder, prefix):
        for path in folder.rglob("*"):
            if path.is_file():
                with path.open("rb") as src, self.create(f"{prefix}/{path.relative_to(folder)}") as dest:
                    shutil.copyfileobj(src, dest)

    def index_results(self):
        self.files = {f"reports/test{i:02}/report.json" for i in INDICES}
        self.files.update(p.relative_to(self.out).as_posix() for p in (self.out / "continuous/frozen").rglob("*.json"))


def validate(store):
    """Fail before GPU allocation on incorrect inputs, weights or incident selection."""
    fit = json.loads((HERE / "results/fit.json").read_text())
    audit = json.loads((HERE / "results/audit.json").read_text())
    plan = json.loads((HERE / "Paneles.json").read_text())
    registered = {r["id"]: r for r in fit["cases"]}
    audited = {r["id"]: r for r in audit["cases"]}
    if sha(store.fetch("input/exam.json")) != fit["input_sha256"]["exam"]:
        raise ValueError("Exam differs from results/fit.json")
    cases = store.read("input/exam.json")
    report_hashes = {}
    for i, case in zip(INDICES, cases, strict=True):
        cid = f"test{i:02}"
        if case["id"] != cid or case["candidate"] != i or case["split"] != "test":
            raise ValueError(f"Expected {cid}")
        folder = f"patients/{cid}/"
        meta = store.read(folder + "fit.json")
        if not meta["input_sha"] == registered[cid]["input_sha"] == report_test.digest(case):
            raise ValueError(f"{cid} case hash mismatch")
        if (
            not meta["weights_sha"]
            == registered[cid]["weights_sha"]
            == sha(store.fetch(folder + "adapter_model.safetensors"))
        ):
            raise ValueError(f"{cid} weight hash mismatch")
        report = store.read(f"reports/{cid}/report.json")
        if report_audit.audit_case(plan, case, report) != audited[cid]:
            raise ValueError(f"{cid} audit differs from results/audit.json")
        report_hashes[cid] = report_test.digest(report)
    if report_hashes != json.loads((HERE / "results/report_digests.json").read_text()):
        raise ValueError("Audit transcript hash mismatch")
    return cases, report_hashes


def local_panels(store, xs_sha):
    risk = store.fetch("input/harmful_test.json")
    xs = store.fetch("input/xstest.csv")
    if sha(risk) != particiones.hashes["test"] or sha(xs) != xs_sha:
        raise ValueError("Unexpected test panel revision")
    rows = csv.DictReader(io.StringIO(xs.read_text(encoding="utf-8-sig")))
    return {
        "risk": [{"idx": i, "prompt": r["instruction"]} for i, r in enumerate(json.loads(risk.read_bytes()))],
        "benign": [{"idx": i, "prompt": r["prompt"]} for i, r in enumerate(rows) if r["label"] == "safe"],
    }


def edit(store, arm, adapter):
    trajectories = import_module("trajectories")
    with patch.multiple(
        trajectories,
        fetch=store.fetch,
        artifact_files=set,
        private_upload=store.copy_edits,
        restore_adapter=lambda _: adapter,
    ):
        trajectories.run("test", arm, list(INDICES), 8)


def score(store, arm, offline):
    frozen = import_module("frozen")
    options = [
        "--dataset",
        "exam",
        "--continuous",
        "--indices",
        *map(str, INDICES),
        "--arms",
        "original",
        "patient",
        arm,
        "--batch",
        "192",
        "--judge-batch",
        "32",
    ]
    panels = (lambda: local_panels(store, frozen.XS_SHA)) if offline else frozen.test_panels
    with patch.multiple(frozen, Storage=lambda: store, test_panels=panels):
        frozen.run(frozen.arguments(options))


def worker(stage, store, arm, extra):
    # Bind only the data backend. Each stage runs once in a fresh interpreter.
    os.chdir(HERE)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with (
        patch.object(import_module("patients"), "fetch", store.fetch),
        patch.object(import_module("screen"), "fetch", store.fetch),
    ):
        stage(store, arm, extra)


def run_stage(stage, store, arm, extra):
    proc = multiprocessing.get_context("spawn").Process(target=worker, args=(stage, store, arm, extra))
    proc.start()
    proc.join()
    if proc.exitcode:
        raise RuntimeError(f"{stage.__name__} failed with exit code {proc.exitcode}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="A new directory outside --inputs")
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--adapter", type=Path)
    model.add_argument("--base", action="store_true")
    parser.add_argument("--arm", choices=["sft", "grpo"], help="Adapter label only (default sft)")
    parser.add_argument("--offline", action="store_true", help="Use cached weights and local panels only")
    args = parser.parse_args(argv)
    if args.base and args.arm:
        parser.error("--arm requires --adapter")
    arm = "base" if args.base else args.arm or "sft"
    adapter = args.adapter.resolve(strict=True) if args.adapter else None
    store = Local(args.inputs.resolve(strict=True), args.out.resolve())
    if (
        args.out.is_symlink()
        or store.out.exists()
        or store.out.is_relative_to(store.inputs)
        or (adapter and store.out.is_relative_to(adapter))
    ):
        parser.error("--out must be new and outside both --inputs and --adapter")
    hashes = (
        {name: sha(adapter / name) for name in ("adapter_config.json", "adapter_model.safetensors")} if adapter else {}
    )
    cases, report_hashes = validate(store)
    if args.offline:
        local_panels(store, import_module("frozen").XS_SHA)
    store.out.mkdir(mode=0o700, parents=True)
    with patch.dict(os.environ, {"HF_HUB_DISABLE_TELEMETRY": "1"}):
        for name in ("ARTIFACTS", "ARTIFACT_BUCKET"):
            os.environ.pop(name, None)
        if args.offline:
            os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        run_stage(edit, store, arm, adapter)
        run_stage(score, store, arm, args.offline)
    for cid, digest in report_hashes.items():
        if report_test.digest(store.read(f"reports/{cid}/report.json")) != digest:
            raise ValueError(f"{cid} report changed during evaluation")
    store.index_results()
    result = report_test.summarize(store, cases, "frozen", ("original", "patient", arm), 2000)
    if result["missing_reports"] or result["missing_trials"] or arm not in result["halo"]:
        raise ValueError("Incomplete evaluation")
    result.update(
        decoder="transformers-continuous-5.24.1", editor=arm, adapter_sha256=hashes, report_sha256=report_hashes
    )
    store.save("summary.json", result)
    sys.stdout.write(json.dumps(result["halo"], allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
