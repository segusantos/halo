"""CPU checks of batched two-turn editing using a scripted model and real restricted runtime."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import editor
import torch
from transformers import BatchEncoding

INSPECTION = "print(incidents[1])"
REPAIR = "for k in factors:\n    out[k] = factors[k] * 2"


class Tokenizer:
    pad_token_id = 0

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def apply_chat_template(self, messages, **kwargs):
        if kwargs != {"add_generation_prompt": True, "enable_thinking": False, "tokenize": False}:
            raise ValueError("Wrong template options")
        return "\n".join(x["content"] for x in messages)

    def __call__(self, texts, **kwargs):
        return BatchEncoding({"input_ids": torch.zeros((len(texts), max(map(len, texts))), dtype=torch.long)})


class Generator:
    generation_config = SimpleNamespace(eos_token_id=[1, 2])

    def __init__(self, programs):
        self.programs = iter(programs)
        self.batch_sizes = []

    def generate(self, input_ids, **kwargs):
        self.batch_sizes.append(len(input_ids))
        programs = [next(self.programs) for _ in input_ids]
        width = min(kwargs["max_new_tokens"], max(map(len, programs)) + 1)
        completions = [(list(map(ord, p)) + [2] + [0] * width)[:width] for p in programs]
        return torch.cat((input_ids, torch.tensor(completions)), dim=1)


def build_editor(*programs):
    e = editor.Editor.__new__(editor.Editor)
    e.batch_size, e.device = 8, "cpu"
    e.tok = Tokenizer()
    e.model = Generator(programs)
    return e


def build_request(name):
    return {
        "id": name,
        "task": "Sort",
        "context": [{"prompt": f"task{i}", "answer": "reference", "extra": "hidden_id"} for i in range(3)],
        "incidents": [{"prompt": f"query{i}", "answer": "<|turn>model\n<channel|>"} for i in range(3)],
        "base": Mock(),
        "forward": Mock(),
        "factors": {"q.lora_A.weight": torch.ones(2, 4), "q.lora_B.weight": torch.ones(4, 2)},
        "private": "hidden_item",
    }


class EditorTests(unittest.TestCase):
    def test_runtime_with_incomplete_sibling(self):
        e = build_editor("x" * editor.TURN_LIMIT, INSPECTION, REPAIR)
        req = build_request("b")
        failure, ok = e.run([build_request("a"), req], 101)
        self.assertIn("without stop", failure["error"])
        self.assertIsNone(failure["edited"])
        self.assertEqual(ok["id"], "b")
        self.assertIsNone(ok["error"])
        for name, value in req["factors"].items():
            self.assertTrue(torch.equal(ok["edited"][name], value * 2))
        self.assertEqual([m["role"] for m in ok["messages"]], ["user", "assistant"] * 2)
        self.assertIn("query1", ok["messages"][2]["content"])
        text = ok["messages"][0]["content"]
        for key in ("hidden_id", "hidden_item", "<|turn>", "<channel|>"):
            self.assertNotIn(key, text)
        self.assertEqual(e.model.batch_sizes, [2, 1])

    def test_grpo_shares_observation_and_keeps_failed_siblings(self):
        e = build_editor("print(forward(tasks[0]))", REPAIR, "pass", REPAIR, REPAIR)
        req = build_request("one")
        req["forward"].return_value = ("first", "second")
        rows = e.run([req], 101, grpo=True)
        req["forward"].assert_called_once()
        self.assertEqual(e.model.batch_sizes, [1, 4])
        self.assertEqual([row["sample"] for row in rows], list(range(4)))
        self.assertIsNone(rows[0]["error"])
        self.assertTrue(rows[1]["error"].startswith("repair:"))
        self.assertTrue(all(row["messages"][:3] == rows[0]["messages"][:3] for row in rows))
        self.assertEqual([r["messages"][3]["content"] for r in rows], [REPAIR, "pass", REPAIR, REPAIR])
        self.assertTrue(all(len(row["tokens"]) == 2 for row in rows))

    def test_bad_inspection_stops_entire_group(self):
        e = build_editor("import sys")
        rows = e.run([build_request("one")], 11, grpo=True)
        self.assertEqual(e.model.batch_sizes, [1])
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row["error"].startswith("inspection:") and row["edited"] is None for row in rows))

    def test_no_special_token_injection(self):
        e = build_editor("<|channel>thought")
        result = e.run([build_request("one")], 17)
        self.assertIn("reserved token", result[0]["error"])


if __name__ == "__main__":
    unittest.main()
