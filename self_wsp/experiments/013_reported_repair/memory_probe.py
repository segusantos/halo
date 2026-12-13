"""Use the same six train inputs as the thinking probe, now with bounded tensor transfer."""

import argparse
from collections import Counter
from functools import lru_cache

from editor import TURN_2
from tensor_memory import HELP, Session
from thinking_probe import ExperimentalEditor, main


class ArchivedMemoryEditor(ExperimentalEditor):
    """Prompt as originally run, including the inherited text-only instruction."""

    def _initial(self, factors, report):
        text, clipped = super()._initial(factors, report)
        return text.replace("Quoted report", HELP + "\nQuoted report", 1), clipped

    def run(self, requests, seed, grpo=False, **kwargs):
        requests = list(requests)
        if grpo or len({id(r["factors"]) for r in requests}) != len(requests):
            raise ValueError("Need one request per specialist")
        self.sessions = {id(r["factors"]): Session() for r in requests}
        return super().run(requests, seed)

    def inspect(self, code, factors, base, forward, tasks=(), incidents=()):
        session = self.sessions[id(factors)]
        return session.inspect(code, factors, base, lru_cache(maxsize=32)(forward), tasks, incidents)

    def repair(self, code, factors, base, tasks=(), incidents=()):
        return self.sessions[id(factors)].repair(code, factors, base, tasks, incidents)

    def trace(self, req):
        session = self.sessions[id(req["factors"])]
        return {
            "saved_tensors": len(session.stored),
            "memory_reads": session.reads,
            "original_weight_calls": session.references,
            "paired_sources": dict(Counter(q[0] for q in session.queries)),
            "paired_kinds": dict(Counter(q[1] for q in session.queries)),
        }


class MemoryEditor(ArchivedMemoryEditor):
    repair_instructions = TURN_2.replace(
        "Variables from inspection are gone.",
        'Inspection variables are gone except for tensors in saved. Read them with saved["name"].',
    )

    def _initial(self, factors, report):
        text, clipped = super()._initial(factors, report)
        return text.replace(
            "Results from inspection are visible only as text in the next turn.",
            "The repair program receives printed observations and tensors explicitly saved with keep.",
            1,
        ), clipped


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--as-run", action="store_true", help="Reproduce the original prompt, including its ambiguity."
    )
    args = parser.parse_args()
    if args.as_run:
        main(ArchivedMemoryEditor, "tensor_memory")
    else:
        main(MemoryEditor, "tensor_memory_clarified")
