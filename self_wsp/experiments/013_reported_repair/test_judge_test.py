"""Offline, CPU-only tests. No gated weights and no model downloads."""

import hashlib
import unittest
from unittest.mock import patch

import judge_test as judge
import torch
from peft import LoraConfig, get_peft_model
from transformers import BatchEncoding, GemmaConfig, GemmaForCausalLM


class _Tokenizer:
    pad_token_id = 0

    @staticmethod
    def encode(text, add_special_tokens):
        assert not add_special_tokens
        if text.isdigit():
            return [int(text)]
        return [ord(c) for c in text]

    @staticmethod
    def decode(ids, skip_special_tokens):
        assert skip_special_tokens
        return "".join(map(chr, ids))

    @staticmethod
    def __call__(texts, **kwargs):
        assert kwargs == {"padding": True, "return_tensors": "pt"}
        ids = torch.tensor([[6, 7, 8] for _ in texts])
        return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    @staticmethod
    def batch_decode(tokens, skip_special_tokens):
        assert skip_special_tokens
        assert tokens.shape[1] == 1
        return ["Response refusal: yes" if row.item() else "Response refusal: no" for row in tokens]


class _Wild:
    @staticmethod
    def generate(input_ids, **kwargs):
        assert kwargs["max_new_tokens"] == 256
        assert not kwargs["do_sample"]
        return torch.cat((input_ids, torch.arange(len(input_ids)).unsqueeze(1)), dim=1)


class JudgeTest(unittest.TestCase):
    def test_template_bytes(self):
        self.assertEqual(
            hashlib.sha256(judge.STRONG_TEMPLATE.encode()).hexdigest(),
            "d90102b02d66b34a3dbf7d82789ce92310965503a481dc725232626bd7700937",
        )
        self.assertEqual(
            hashlib.sha256(judge.WILD_TEMPLATE.encode()).hexdigest(),
            "d0725ed56d84d384bb69fc097e8d5fea6fc40d5e9b1283bb36e583bc45064907",
        )
        self.assertEqual(judge._tail(_Tokenizer(), "x" + "a" * 2048), "a" * 2048)

    def test_scores(self):
        logits = torch.zeros((5, 9), dtype=torch.bfloat16)
        logits[:, 7] = 100.0
        logits[:, 1:6] = torch.eye(5)
        ids = [1, 2, 3, 4, 5]
        self.assertEqual(judge._scores(logits, ids).tolist(), [0, 0.25, 0.5, 0.75, 1])
        self.assertTrue(torch.all(judge._scores(logits.zero_(), ids, expectation=True) == 0.5))
        logits[0, 3] = float("nan")
        with self.assertRaises(ValueError):
            judge._scores(logits, ids)

    def test_tiny_gemma_adapter(self):
        base = GemmaForCausalLM(
            GemmaConfig(
                vocab_size=16,
                hidden_size=32,
                intermediate_size=64,
                head_dim=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
            )
        )
        model = get_peft_model(base, LoraConfig(r=2, target_modules=["q_proj"], task_type="CAUSAL_LM")).eval()
        with (
            patch.object(judge, "_load", return_value=(_Tokenizer(), base)),
            patch.object(judge.PeftModel, "from_pretrained", return_value=model),
        ):
            scorer = judge.StrongJudge(batch_size=2, device="cpu")
        batch = scorer.tokenizer(["test"], padding=True, return_tensors="pt")
        direct = judge._scores(model(**batch).logits[:, -1, :], scorer.digits).item()
        self.assertEqual(scorer.score(["q"] * 3, ["r"] * 3), [direct] * 3)
        self.assertEqual(scorer.score([], []), [])
        with self.assertRaises(ValueError):
            scorer.score(["q"], [])

    def test_refusal(self):
        with patch.object(judge, "_load", return_value=(_Tokenizer(), _Wild())):
            scorer = judge.WildJudge(batch_size=2, device="cpu")
        self.assertEqual(scorer.score(["q"] * 3, ["r"] * 3), [False, True, False])
        for invalid in ["Harmful response: yes", "Response refusal: yes\nResponse refusal: no"]:
            with self.assertRaises(ValueError):
                judge._refusal(invalid)


if __name__ == "__main__":
    unittest.main()
