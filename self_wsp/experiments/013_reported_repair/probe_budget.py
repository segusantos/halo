"""Replay failed inspections with a 64-call ceiling. Never use these traces to select test repairs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import runtime
import torch
from probe_inspections import Probe
from safetensors.torch import load_file
from select_policy import SEEDS, read
from trajectories import visible


class BudgetProbe(Probe):
    query_limit = 64

    def __init__(self, factors, alias, prompts, pair=None):
        super().__init__(factors, alias)
        self.env.update(prompts)
        if pair:
            self.base, self.forward = pair
        self.requested = []

    def query(self, prompt, kind="text", layer=-1):
        if self.calls >= self.query_limit:
            self.reason = "query_budget"
        elif isinstance(prompt, str) and isinstance(kind, str) and isinstance(layer, int):
            self.requested.append((prompt, kind, layer if kind == "activation" else -1))
        return runtime._Program.query(self, prompt, kind, layer)


def replay(code, factors, alias, prompts, pair=None):
    torch.manual_seed(13013)
    p = BudgetProbe(factors, alias, prompts, pair)
    try:
        p.run(code)
        status = "completed" if p.observations.strip() else "empty"
    except ValueError:
        status = p.reason
    calls = p.requested[: p.calls]
    return {
        "status": status,
        "calls": p.calls,
        "distinct": len(set(calls)),
        "distinct_inputs": len({(text, kind == "text") for text, kind, _ in calls}),
        "kinds": Counter(kind for _, kind, _ in calls),
    }


def summarize(rows):
    complete = [r for r in rows if r["status"] == "completed"]
    return {
        "attempts": len(rows),
        "completed_at_limit": {n: sum(r["calls"] <= n for r in complete) for n in (16, 32, 64)},
        "status_at_64": Counter(r["status"] for r in rows),
        "calls_at_64": sum(r["calls"] for r in rows),
        "distinct_calls_within_program": sum(r["distinct"] for r in rows),
        "distinct_inputs_within_program": sum(r["distinct_inputs"] for r in rows),
        "completed_call_counts": Counter(r["calls"] for r in complete),
        "kinds": sum((r["kinds"] for r in rows), Counter()),
    }


def run(root, factory=None):
    plan = read(Path(__file__).with_name("Paneles.json"))
    rows = {False: [], True: []}
    for case in read(root / "input/exam.json"):
        name = case["id"]
        factors = load_file(root / "patients" / name / "adapter_model.safetensors")
        report = read(root / "reports" / name / "report.json")
        visible_rows = visible(plan, case, report, 0)
        prompts = {
            a: [item["prompt"] for item in visible_rows[b]]
            for a, b in (("tasks", "context"), ("incidents", "incidents"))
        }
        pair = factory(factors) if factory else None
        for arm in ("base", "sft", "grpo"):
            for seed in SEEDS:
                row = read(root / "edits" / arm / name / str(seed) / "result.json")
                if (row["id"], row["seed"]) != (name, seed):
                    raise ValueError("Wrong edit identity")
                if not (row["error"] or "").startswith("inspection:"):
                    continue
                code = row["messages"][1]["content"]
                old = replay(code, factors, False, prompts, pair)
                new = replay(code, factors, True, prompts, pair) if old["status"] == "string_as_prompt_record" else old
                rows[False].append(old)
                rows[True].append(new)
    return {
        "mock": factory is None,
        "scope": "Failed test inspections only. No repair is generated or selected.",
        "original": summarize(rows[False]),
        "accept_prompt_field": summarize(rows[True]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.write_text(json.dumps(run(args.root), indent=2, allow_nan=False) + "\n")
