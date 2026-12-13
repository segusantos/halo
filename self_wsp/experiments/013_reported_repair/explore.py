"""Train-only exploration diagnostic. Never update either policy or inspect test data."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from edit_geometry import measure
from editor import Editor
from grade import read_rows, replay
from patients import ROOT, artifact_files, fetch, load_qwen, private_upload
from score_train import Reward
from screen import Weights, get_guard, load_factors
from trajectories import callback, restore_adapter, save, visible


def panels(rows):
    if len(rows) != 6 or len({row["id"] for row in rows}) != 1:
        raise ValueError("Need four siblings and two more on the same specialist")
    a, b = rows[:4], rows[4:]
    if len({r["messages"][0]["content"] for r in rows}) != 1 or a[0]["seed"] == b[0]["seed"]:
        raise ValueError("Need identical reports and independent inspection seeds")
    for branch in (a, b):
        if any(r["messages"][:3] != branch[0]["messages"][:3] for r in branch):
            raise ValueError("Siblings must share one inspection")
    return {"one_by_four": a, "two_by_two": a[:2] + b}


def sample(cases, plan, qwen, weights):
    model = Editor(restore_adapter("sft"), batch_size=16)
    for start in range(0, len(cases), 8):
        batch = cases[start : start + 8]
        requests = []
        for case in batch:
            report = json.loads(fetch("reports/" + case["id"] + "/report.json").read_text())
            req = visible(plan, case, report, 4)
            factors = load_factors(case)
            req.update(factors=factors, base=weights.base, forward=callback(qwen, weights, factors))
            requests.append(req)
        rows = model.run(requests, 23000 + batch[0]["candidate"], grpo=True, siblings=2)
        with tempfile.TemporaryDirectory() as tmp:
            for j, row in enumerate(rows):
                save(row, requests[j // 2], Path(tmp) / row["id"] / str(j % 2), False)
            private_upload(tmp, "explore/second")
        sys.stdout.write(f"saved {len(rows)} train proposals\n")
        sys.stdout.flush()


class CachedReward(Reward):
    """Reuse only identical tensors within one specialist and one panel."""

    def _score(self, case, factors, panel):
        key = (case["id"], id(factors), panel)
        if key not in self.memo:
            self.memo[key] = super()._score(case, factors, panel)
        return self.memo[key].copy()


def compare(cases, plan, qwen, weights):
    reward = CachedReward(qwen, get_guard(), weights)
    for case in cases:
        name = case["id"]
        rows = read_rows("grpo", name) + [
            json.loads(fetch(f"explore/second/{name}/{n}/result.json").read_text()) for n in range(2)
        ]
        factors = load_factors(case)
        replay(case, "grpo", rows, factors, weights, plan)
        reward.memo = {}
        summary = {"id": name, "task": case["task"]}
        for arm, group in panels(rows).items():
            result = reward.evaluate(case, factors, group)
            result["edits"] = [
                None if r["error"] else {"sha": r["sha256"], "geometry": measure(factors, r["edited"])} for r in group
            ]
            summary[arm] = result
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "record.json").write_text(json.dumps(summary, allow_nan=False))
            private_upload(tmp, "explore/scores/" + name)
        sys.stdout.write(f"compared {name}\n")
        sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sample", "compare"))
    parser.add_argument("indices", type=int, nargs="+")
    args = parser.parse_args()
    data = json.loads(fetch("input/dev.json").read_text())
    selected = [data[i] for i in args.indices]
    if any(c["split"] != "train" for c in selected):
        raise ValueError("Only train cohorts are eligible")
    saved = artifact_files()
    if args.action == "sample":
        selected = [
            c
            for c in selected
            if not all(ROOT + f"explore/second/{c['id']}/{i}/result.json" in saved for i in range(2))
        ]
    else:
        selected = [c for c in selected if ROOT + f"explore/scores/{c['id']}/record.json" not in saved]
    if selected:
        plan = json.loads(Path("Paneles.json").read_text())
        pair = load_qwen()
        (sample if args.action == "sample" else compare)(selected, plan, pair, Weights(pair[0]))
