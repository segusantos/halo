"""Combine three independent paired evaluation directories without importing a model."""

import argparse
from pathlib import Path

from analysis_report import read, report, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--decision", type=Path, required=True)
    a = p.parse_args()
    decision = read(a.decision)
    episodes = read(a.decision.with_name("evaluation.json"))["episodes"]
    rows = {}
    for seed in ("101", "202", "303"):
        batch = read(a.root / seed / "predictions.json")
        expected = {k for k, e in episodes.items() if str(e["seed"]) == seed}
        if set(batch) != expected:
            raise ValueError(f"Unexpected episode IDs for {seed}")
        rows.update(batch)
    scores, text = report(rows, decision)
    write(a.root / "final-report.json", scores)
    write(a.root / "final-predictions.json", rows)
    (a.root / "final-report.md").write_text(text)
    for name in ("untrained", decision["selected"]):
        print(name, scores["all"][name]["acc"])


if __name__ == "__main__":
    main()
