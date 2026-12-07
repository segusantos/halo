"""Score a surgeon checkpoint and the original Gemma on identical episodes in the Halo vLLM image."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from train import MODEL, REV


def resolve(path, revision=None):
    from huggingface_hub import snapshot_download

    return str(Path(path).resolve()) if Path(path).exists() else snapshot_download(path, revision=revision)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--adapter")
    p.add_argument("--only", choices=["base", "trained"])
    p.add_argument("--episodes", required=True, type=Path)
    p.add_argument("--decision", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument(
        "--full", action="store_true", help="Also run support CV, all fixed programs and in-context examples"
    )
    p.add_argument("--stage", choices=["dev", "test"], default="test")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--worker", choices=["features", "icl", "base", "trained", "prompted", "score", "verify"])
    a = p.parse_args()
    if a.only != "base" and not a.adapter:
        p.error("Pass --adapter for a trained surgeon")
    if a.only and (a.full or a.verify):
        p.error("Use the paired evaluation for --full or --verify")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not a.worker:
        signature = dict(
            stage=a.stage,
            model=a.model,
            adapter=a.adapter,
            seed=a.seed,
            episodes=hashlib.sha256(a.episodes.read_bytes()).hexdigest(),
            decision=hashlib.sha256(a.decision.read_bytes()).hexdigest(),
        )
        stamp = out / "identity.json"
        if stamp.exists() and json.loads(stamp.read_text()) != signature:
            raise ValueError("Use a new output directory")
        stamp.write_text(json.dumps(signature))
        for step in (
            ["features"]
            + (["icl", "prompted"] if a.full else [])
            + ([a.only] if a.only else ["base", "trained"])
            + ["score"]
            + (["verify"] if a.verify else [])
        ):
            subprocess.run([sys.executable, *sys.argv, "--worker", step], check=True)
        return
    model = resolve(a.model, REV if a.model == MODEL else None)
    decision = json.loads(a.decision.read_text())
    name = decision["selected"]
    data = json.loads(a.episodes.read_text())
    data["episodes"] = {
        k: e for k, e in data["episodes"].items() if e["stage"] == a.stage and (a.seed is None or e["seed"] == a.seed)
    }
    assert data["episodes"]
    folder = out / "features"
    if a.worker in ["features", "icl"]:
        from features import extract

        extract(model, data, folder, "test" if a.stage == "test" else "learn", icl=a.worker == "icl")
    elif a.worker in ["base", "trained", "prompted"]:
        from generate import generate

        policy = {"base": "untrained", "trained": name, "prompted": "prompted"}[a.worker]
        adapter = resolve(a.adapter) if a.worker == "trained" else None
        generate(
            model,
            adapter,
            data,
            folder,
            a.stage,
            out / f"{a.stage}-{policy}.json",
            hint=a.worker == "prompted",
        )
    elif a.worker == "verify":
        from verify import verify

        verify(model, out, data, a.stage, policy=name)
    else:
        from analysis_report import report
        from measure import extra_controls, grade, read, rotate, save

        if a.only:
            from analysis_report import stats

            policy = "untrained" if a.only == "base" else name
            rows = grade(data, folder, a.stage, {policy: read(out / f"{a.stage}-{policy}.json")})
            result = stats(rows, policy)
            save(out / "predictions.json", rows)
            save(out / "scores.json", result)
            print(json.dumps(result, indent=2))
            return
        programs = {
            n: read(out / f"{a.stage}-{n}.json") for n in ["untrained", name] + (["prompted"] if a.full else [])
        }
        rows = grade(data, folder, a.stage, programs, refs=True, cv=a.full, icl=a.full)
        rotate(data, folder, a.stage, rows, name)
        extra_controls(data, folder, a.stage, rows, decision)
        save(out / "predictions.json", rows)
        scores, text = report(rows, decision)
        save(out / "scores.json", scores)
        (out / "report.md").write_text(text)
        print(json.dumps(scores["all"], indent=2))


if __name__ == "__main__":
    main()
