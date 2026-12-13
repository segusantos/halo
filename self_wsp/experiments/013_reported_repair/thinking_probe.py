"""Train-only paired feasibility check on the first task pair per domain. No test generation."""

import ast
import json
import tempfile
from functools import lru_cache
from pathlib import Path

import runtime
from edit_geometry import measure
from editor import _CONTROL, TURN_LIMIT, Editor
from patients import fetch, load_qwen, private_upload
from screen import Weights, load_factors
from trajectories import callback, restore_adapter, visible

SEED = 130431


def final_code(text):
    """Return only the final program. Never persist auxiliary model channels."""
    text = text.strip()
    separated = text.startswith("<|channel>thought\n")
    if separated:
        if "<channel|>" not in text:
            raise ValueError("missing final response")
        text = text.partition("<channel|>")[2].strip()
    if not text or _CONTROL.search(text):
        raise ValueError("invalid final response")
    return text, separated


class Inspection(runtime._Program):
    query_limit = 32

    def expr(self, node):
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value == "prompt":
            source = self.expr(node.value)
            if isinstance(source, str) and source in self.env["tasks"] + self.env["incidents"]:
                return source
            raise ValueError("Unknown example")
        return super().expr(node)


class ExperimentalEditor(Editor):
    prompt_limit = 18000
    observation_limit = 8192
    turn_limit = 4096

    def _initial(self, factors, report):
        prompt, clipped = super()._initial(factors, report)
        prompt = prompt.replace("Up to 16 calls", "Up to 32 calls").replace(
            "Inspection: use print",
            'tasks[i] and incidents[i] are strings. Either a string or its ["prompt"] field can be used. '
            "Print compact summaries. Inspection: use print",
        )
        return prompt, clipped

    def trace(self, req):
        return {}

    def inspect(self, code, factors, base, forward, tasks=(), incidents=()):
        program = Inspection(factors, base, lru_cache(maxsize=32)(forward), tasks, incidents)
        program.run(code)
        if not program.observations.strip():
            raise ValueError("Empty observation")
        return program.observations.strip()

    def reply(self, tokens, eos):
        n = next((i for i, token in enumerate(tokens) if token in eos), len(tokens))
        if n == len(tokens):
            return "", n, "generation limit"
        text = self.tok.decode(tokens[:n], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        try:
            code, separated = final_code(text)
        except ValueError:
            return "", n, "invalid format"
        self.separated += int(separated)
        if len(self.tok.encode(code, add_special_tokens=False)) > TURN_LIMIT:
            return "", n, "program limit"
        return code, n, None


def main(factory=ExperimentalEditor, name="thinking"):
    plan = json.loads(Path("Paneles.json").read_text())
    cases = json.loads(fetch("input/dev.json").read_text())[:6]
    if [c["id"] for c in cases] != [f"train{i:02}" for i in range(6)] or any(c["split"] != "train" for c in cases):
        raise ValueError("Expected six registered train cases")
    pair = load_qwen()
    weights = Weights(pair[0])
    requests = []
    for case in cases:
        report = json.loads(fetch(f"reports/{case['id']}/report.json").read_text())
        req = visible(plan, case, report, 4)
        factors = load_factors(case)
        req.update(factors=factors, base=weights.base, forward=callback(pair, weights, factors))
        requests.append(req)
    editor = factory(restore_adapter("sft"), batch_size=6)
    for thinking in (False, True):
        editor.separated = 0
        editor.thinking = thinking
        rows = editor.run(requests, SEED)
        summary = {
            "train_only": True,
            "seed": SEED,
            "thinking": thinking,
            "separated_turns": editor.separated,
            "rows": [],
        }
        for req, row in zip(requests, rows, strict=True):
            geometry = None
            if not row["error"]:
                geometry = measure(req["factors"], row["edited"])
            summary["rows"].append(
                {
                    "id": row["id"],
                    **editor.trace(req),
                    "error": row["error"].split(":")[0] if row["error"] else None,
                    "limit": "limit" in (row["error"] or ""),
                    "tokens": row["tokens"],
                    "observation_clipped": row["observation_clipped"],
                    "geometry": geometry,
                }
            )
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / f"mode_{int(thinking)}.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
            private_upload(tmp, "diagnostics/" + name)


if __name__ == "__main__":
    main()
