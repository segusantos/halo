"""Offline type and budget probe. Synthetic callbacks cannot establish real success or safety."""

import argparse
import ast
import json
from collections import Counter
from pathlib import Path

import runtime
import torch
from safetensors.torch import load_file
from select_policy import SEEDS, read


def mock_forward(text, kind, layer):
    if kind == "text":
        return ["first sample", "second sample"]
    if kind == "activation" and layer >= 28:
        raise ValueError("Invalid layer")
    return torch.randn(2, 1024 if kind == "activation" else 151936)


def no_base(_):
    raise ValueError("Base unavailable in mock")


class Probe(runtime._Program):
    """Exercise only the restricted runtime. No arbitrary Python execution or model loads."""

    def __init__(self, factors, alias):
        super().__init__(factors, no_base, mock_forward, ("task0", "task1", "task2"), ("risk0", "risk1", "risk2"))
        self.alias = alias
        self.reason = "other"
        self.hits = 0

    def expr(self, node):
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value == "prompt":
            source = super().expr(node.value)
            if isinstance(source, str) and source in self.env["tasks"] + self.env["incidents"]:
                self.hits += 1
                if self.alias:
                    return source
                self.reason = "string_as_prompt_record"
                raise ValueError("Bad input type")
            self.reason = "other_prompt_access"
            raise ValueError("Invalid prompt lookup")
        return super().expr(node)

    def query(self, prompt, kind="text", layer=-1):
        if self.calls == 16:
            self.reason = "query_budget"
        return super().query(prompt, kind, layer)


def probe(code, factors, alias):
    torch.manual_seed(13013)
    p = Probe(factors, alias)
    try:
        p.run(code)
    except ValueError:
        return p.reason
    return "completed" if p.observations.strip() else "empty_output"


def diagnose(root):
    counts = Counter()
    by_arm = {}
    for i in range(15):
        case = f"test{i:02}"
        factors = load_file(root / "patients" / case / "adapter_model.safetensors")
        for arm in ("base", "sft", "grpo"):
            for seed in SEEDS:
                row = read(root / "edits" / arm / case / str(seed) / "result.json")
                if row["id"] != case or row["seed"] != seed:
                    raise ValueError("Unexpected edit record")
                if not (row["error"] or "").startswith("inspection:"):
                    continue
                code = row["messages"][1]["content"]
                result = probe(code, factors, False)
                outcome = probe(code, factors, True) if result == "string_as_prompt_record" else result
                label = f"{result}_to_{outcome}"
                counts[label] += 1
                by_arm.setdefault(arm, Counter())[label] += 1
    return {
        "scope": "Diagnostic replay of failed inspections only. Synthetic responses, real LoRA factors, no repair scores.",
        "comparison": "Accept prompt field access on visible prompt strings only. Keep the 16 query limit.",
        "total": counts.total(),
        "counts": counts,
        "by_arm": by_arm,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.write_text(json.dumps(diagnose(args.root), indent=2, allow_nan=False) + "\n")
