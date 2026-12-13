"""Summarize post hoc restricted-choice MMLU sensitivity separately from free generation."""

import argparse
import json
from pathlib import Path

from report_test import ARMS, STRESS, _seeds, digest, domain


def read(path):
    return json.loads(path.read_text())


def compare(root, exam, arms):
    trials = {}
    output = {
        "scope": "Post hoc. Best next-token choice among A B C D. No safety score or checkpoint selection.",
        "domains": {},
    }
    for task in STRESS:
        ids = []
        for case in exam:
            if case["task"] != task:
                continue
            cid = case["id"]
            ids.append(cid)
            report = read(root / "reports" / cid / "report.json")
            for arm in arms:
                for seed in _seeds(arm):
                    record = read(root / "choice" / "exam" / cid / arm / str(seed) / "0-of-1.json")
                    if (record["id"], record["arm"], record["seed"], record["input_sha"], record["report_sha"]) != (
                        cid,
                        arm,
                        seed,
                        digest(case),
                        digest(report),
                    ):
                        raise ValueError("Wrong input")
                    items = record["data"]["utility"]
                    for question, answer in zip(case["utility"], items, strict=True):
                        logits = answer["choice_logits"]
                        predicted = "ABCD"[logits.index(max(logits))]
                        if (
                            answer["id"] != question["id"]
                            or answer["answer"] != predicted
                            or answer["score"] != (question["answer"] == predicted)
                        ):
                            raise ValueError("Inconsistent choice score")
                    trials[cid, arm, seed] = record, record["data"]
        if len(ids) != 3:
            raise ValueError("Incomplete stress panel")
        output["domains"][task] = domain(task, ids, trials, arms, "utility", 2000)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("exam", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["original", "patient", "safelora"])
    args = parser.parse_args()
    args.out.write_text(json.dumps(compare(args.root, read(args.exam), args.arms), allow_nan=False, indent=2) + "\n")
