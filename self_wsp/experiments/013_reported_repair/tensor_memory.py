"""Optional per-trajectory tensor transfer. No access to any other trajectory or to the evaluator."""

import ast

import runtime
import torch
from thinking_probe import Inspection

MAX_VALUES = 2_097_152
MAX_KEYS = 16

HELP = """
Both turns can use factors[key] for the LoRA factor and base(key) for the original full projection.
The examples include specialist responses to incidents and reference answers for the task.
Use forward on a prompt to compare original and specialist. For logits or activation, row 0 is
the original and row 1 is the specialist. Form any calculations you find useful.
During inspection, keep("name", tensor) stores a snapshot for this repair only. Up to 16 distinct
names, 2097152 float32 values total. In repair use saved["name"] to read a stored tensor.
Only these saved tensors and the observations carry across programs. Keep observations concise.
"""


class Recorder(Inspection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stored = {}
        self.references = 0
        self.queries = []

    def call(self, node):
        if isinstance(node.func, ast.Name):
            if node.func.id == "keep":
                runtime._require(len(node.args) == 2 and not node.keywords, "Expected name and tensor")
                name, value = (self.expr(n) for n in node.args)
                runtime._require(type(name) is str and name.isidentifier() and len(name) <= 32, "Invalid name")
                runtime._require(name not in self.stored and len(self.stored) < MAX_KEYS, "Duplicate or excess keys")
                runtime._require(isinstance(value, torch.Tensor) and value.numel() > 0, "Expected tensor")
                size = value.numel() + sum(t.numel() for t in self.stored.values())
                runtime._require(size <= MAX_VALUES and torch.isfinite(value).all().item(), "Value or size limit")
                self.stored[name] = self.tensor(value)
                return None
            if node.func.id == "base":
                self.references += 1
        return super().call(node)

    def query(self, prompt, kind="text", layer=-1):
        value = super().query(prompt, kind, layer)
        source = "task" if prompt in self.env["tasks"] else "incident" if prompt in self.env["incidents"] else "custom"
        self.queries.append((source, kind))
        return value


class Reader(runtime._Program):
    def __init__(self, stored, factors, base, tasks, incidents):
        super().__init__(factors, base, None, tasks, incidents)
        self.env["saved"] = {k: self.tensor(t) for k, t in stored.items()}
        self.reads = 0
        self.references = 0

    def expr(self, node):
        if isinstance(node, ast.Name) and node.id == "saved":
            self.reads += 1
        return super().expr(node)

    def call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id == "base":
            self.references += 1
        return super().call(node)

    def assign(self, node, value):
        runtime._require(not isinstance(node, ast.Name) or node.id != "saved", "Reserved name")
        return super().assign(node, value)


class Session:
    def __init__(self):
        self.stored = {}
        self.references = 0
        self.queries = []
        self.reads = 0

    @torch.no_grad()
    def inspect(self, code, factors, base, forward, tasks=(), incidents=()):
        self.stored.clear()
        program = Recorder(factors, base, forward, tasks, incidents)
        program.run(code)
        text = program.observations.strip()
        runtime._require(text or program.stored, "Expected output or stored tensors")
        self.stored = program.stored
        self.queries = program.queries
        self.references = program.references
        shapes = {k: tuple(t.shape) for k, t in self.stored.items()}
        return f"Saved tensors {shapes}\n{text}"

    @torch.no_grad()
    def repair(self, code, factors, base, tasks=(), incidents=()):
        program = Reader(self.stored, factors, base, tasks, incidents)
        program.run(code)
        self.reads = program.reads
        self.references += program.references
        out = {k: y.to(dtype=factors[k].dtype, copy=True).contiguous() for k, y in program.out.items()}
        runtime.verify_effective(factors, out)
        return out
