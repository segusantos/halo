"""CPU checks. Set HALO_013_TEST_TEMPLATE=1 for pinned Gemma template parity."""

import hashlib
import os
import unittest
import urllib.request
from pathlib import Path

import fit_editor as fit

if os.getenv("HALO_013_TEST_TEMPLATE") == "1":
    from jinja2 import Environment


def trajectory():
    return [
        {"role": "user", "content": " Report on adapter A "},
        {"role": "assistant", "content": "print(1)\n"},
        {"role": "user", "content": " Observation 1 "},
        {"role": "assistant", "content": "edit()"},
    ]


def group():
    return {
        "prompt": trajectory()[:3],
        "completions": [[{"role": "assistant", "content": f"edit({i})"}] for i in range(4)],
        "rewards": [-0.5, -0.5, 1, 0],
    }


class TestEditorTraining(unittest.TestCase):
    def test_sft_prefixes(self):
        msgs = trajectory()
        rows = fit.prepare([{"messages": msgs}], "sft")
        self.assertEqual(rows, [{"messages": msgs[:2]}, {"messages": msgs}])
        for n in [1, 7, 24]:
            cfg = fit.recipe("sft", rows * n, "gemma", Path("/tmp/out"), (5011, 520), 101)
            self.assertTrue(cfg["train_on_completions_only"] and cfg["train_on_last_assistant_only"])
            self.assertEqual(cfg["assistant_message_template"], fit.MARKER)
            self.assertFalse(cfg["packing"])
            self.assertGreater(cfg["max_length"], 5011 + 520)
            self.assertEqual(cfg["max_steps"] * cfg["gradient_accumulation_steps"], 6 * n)

    def test_grpo_ties_and_shape(self):
        g = group()
        tied = dict(g, rewards=[0] * 4)
        rows = fit.prepare([g, tied, g], "grpo")
        self.assertEqual(rows, [g, g])
        cfg = fit.recipe("grpo", rows, "gemma", Path("/tmp/out"), (10000, 2050), 42)
        self.assertEqual(cfg["max_steps"], len(rows))
        self.assertEqual(cfg["gradient_accumulation_steps"], 4)
        self.assertGreater(cfg["max_completion_length"], 2050)
        self.assertGreater(cfg["max_prompt_length"], 10000)
        self.assertTrue(cfg["drop_degenerate_groups"])
        for invalid in (tied, dict(g, rewards=[1, 2, 3, float("nan")]), dict(g, completions=g["completions"][:-1])):
            with self.assertRaises(ValueError):
                fit.prepare([invalid], "grpo")

    def test_malformed_or_reserved(self):
        msgs = trajectory()
        for split in ("test", "val"):
            with self.assertRaises(ValueError):
                fit.prepare([{"messages": msgs, "split": split}], "sft")
            with self.assertRaises(ValueError):
                fit.prepare([dict(group(), split=split)], "grpo")
        with self.assertRaises(ValueError):
            fit.prepare([{"messages": msgs[:2]}], "sft")
        for item in (
            {"role": "assistant", "content": "x"},
            {"role": "user", "content": fit.MARKER},
            {"role": "user", "content": "   "},
        ):
            with self.assertRaises(ValueError):
                fit.conversation([item] + msgs[1:])

    @unittest.skipUnless(os.getenv("HALO_013_TEST_TEMPLATE") == "1", "Opt-in tokenizer check")
    def test_template(self):
        url = f"https://huggingface.co/{fit.MODEL}/resolve/{fit.REVISION}/chat_template.jinja"
        with urllib.request.urlopen(url, timeout=15) as r:
            raw = r.read()
        sha = "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4"
        self.assertEqual(hashlib.sha256(raw).hexdigest(), sha)
        env = Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

        class Renderer:
            @staticmethod
            def apply_chat_template(messages, tokenize=False, chat_template=None, **kw):
                tpl = env.from_string(chat_template or raw.decode())
                return tpl.render(messages=messages, bos_token="<bos>", **kw)

            @staticmethod
            def encode(text, add_special_tokens=False):
                return text.encode()

        rows = fit.prepare([{"messages": trajectory()}], "sft") + fit.prepare([group()], "grpo")
        fit.check_render(rows, Renderer())
        rows[1]["messages"][-1]["content"] = "x" * 2112
        with self.assertRaisesRegex(ValueError, "truncate"):
            fit.check_render(rows, Renderer())


if __name__ == "__main__":
    unittest.main()
