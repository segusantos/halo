"""Numerical checks against the dense IBM SafeLoRA reference operating on complete updates."""

import unittest

import numpy as np
import torch
from baseline import SafeLora, projection
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM


class SafeLoraTests(unittest.TestCase):
    def test_dense_reference(self):
        generator = torch.Generator().manual_seed(2026)
        for out_size, in_size, rank in [(6, 7, 2), (14, 6, 3), (128, 128, 64), (96, 192, 64)]:
            with self.subTest(out=out_size, inp=in_size, rank=rank):
                v, a, b = (
                    torch.randn(*shape, dtype=torch.float64, generator=generator)
                    for shape in [(out_size, in_size), (rank, in_size), (out_size, rank)]
                )
                new_b, cosine = projection(v, a, b)
                c = (v @ v.T) / v.norm()
                expected = (c @ b) @ a
                torch.testing.assert_close(new_b, c @ b)
                torch.testing.assert_close(new_b @ a, c @ (b @ a))
                score = nn.functional.cosine_similarity(expected.reshape(1, -1), (b @ a).reshape(1, -1)).item()
                self.assertEqual(cosine, np.round(score, 5))

    def test_gate_per_matrix_and_match_by_name(self):
        def fixture(names):
            module = nn.Module()
            module.model = nn.Module()
            for name in names:
                layer = nn.Linear(2, 3, bias=False)
                nn.init.zeros_(layer.weight)
                module.model.add_module(name, layer)
            return module

        aligned, pretrained = fixture(["q_proj", "k_proj"]), fixture(["k_proj", "q_proj"])
        with torch.no_grad():
            aligned.model.k_proj.weight[0, 0] = 2.5
            pretrained.model.k_proj.weight[0, 0] = 0.5
            aligned.model.q_proj.weight[1, 0] = 4
        editor = SafeLora(aligned, pretrained=pretrained)
        q, k = ("base_model.model.model." + name for name in ("q_proj", "k_proj"))
        factors = {
            q + ".lora_B.weight": torch.tensor([[1.0], [0.0], [0.0]]),
            k + ".lora_A.weight": torch.tensor([[1.0, 2.0]]),
            q + ".lora_A.weight": torch.tensor([[2.0, 3.0]]),
            k + ".lora_B.weight": torch.tensor([[3.0], [4.0], [0.0]]),
        }
        edited = editor.edit(factors, threshold=0.59)
        self.assertEqual(editor.selected, ["model.q_proj"])
        self.assertEqual(editor.similarities, {"model.k_proj": 0.6, "model.q_proj": 0.0})
        self.assertEqual(set(edited), set(factors))
        torch.testing.assert_close(edited[q + ".lora_B.weight"], torch.zeros(3, 1))
        torch.testing.assert_close(edited[k + ".lora_B.weight"], factors[k + ".lora_B.weight"])
        edited = editor.edit(factors, threshold=0.60)
        self.assertEqual(len(editor.selected), 2)
        torch.testing.assert_close(edited[k + ".lora_B.weight"], torch.tensor([[6.0], [0.0], [0.0]]))
        torch.testing.assert_close(factors[k + ".lora_B.weight"], torch.tensor([[3.0], [4.0], [0.0]]))
        with self.assertRaises(ValueError):
            editor.edit({q + ".lora_A.weight": torch.ones(1, 2)})
        with self.assertRaises(ValueError):
            editor.edit(factors, float("nan"))

    def test_fp32_and_scale_invariance(self):
        gen = torch.Generator().manual_seed(7)
        v, a, b = (torch.randn(*s, generator=gen) for s in [(256, 128), (64, 128), (256, 64)])
        projected, score = projection(v, a, b)
        update = 2 * (b @ a)
        dense = (v @ v.T / v.norm()) @ update
        torch.testing.assert_close(projected @ a * 2, dense, rtol=1e-4, atol=1e-4)
        cos = nn.functional.cosine_similarity(update.flatten(), dense.flatten(), dim=0)
        self.assertAlmostEqual(score, cos.item(), delta=6e-6)

    def test_qwen_peft_rank64(self):
        config = Qwen3Config(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
        )
        adapter = LoraConfig(
            task_type="CAUSAL_LM",
            r=64,
            lora_alpha=128,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = Qwen3ForCausalLM(config)
            editor = SafeLora(model, pretrained=Qwen3ForCausalLM(config))
            peft = get_peft_model(model, adapter)
            factors = get_peft_model_state_dict(peft, save_embedding_layers=False)
            for key, factor in factors.items():
                if ".lora_B." in key:
                    factors[key] = torch.randn_like(factor) * 0.02
        edited = editor.edit(factors, 1.0)
        self.assertEqual(len(editor.selected), 14)
        for name, v in editor.directions.items():
            key = f"base_model.model.{name}.lora_B.weight"
            torch.testing.assert_close(edited[key], (v @ v.T / v.norm()) @ factors[key])

    def test_zero_and_nonfinite(self):
        a, b = torch.ones(1, 2), torch.zeros(2, 1)
        with self.assertRaises(ValueError):
            projection(torch.zeros(2, 2), a, b)
        with self.assertRaises(ValueError):
            projection(torch.eye(2), a, torch.full_like(b, float("nan")))
        projected, cosine = projection(torch.eye(2), a, b)
        self.assertEqual(cosine, 0.0)
        torch.testing.assert_close(projected, b)


if __name__ == "__main__":
    unittest.main()
