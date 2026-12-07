"""Small CPU regression tests for the restricted surgeon language."""

import unittest

import torch

from self_wsp.primitives.analytical_lora import compile_ridge_nullspace_delta
from self_wsp.primitives.program import apply, parse


class ProgramTest(unittest.TestCase):
    def setUp(self):
        self.h = torch.eye(3)
        self.d = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
        self.a = self.h[:1]
        self.w = torch.ones(3) / 3

    def run_edit(self, expr, norm=100):
        steps = parse("def edit(H, D):\n    return " + expr)
        return apply(steps, self.h, self.d, self.a, self.w, "model.layers.12.self_attn.o_proj", norm)

    def test_ridge(self):
        expected = compile_ridge_nullspace_delta(
            self.h,
            torch.zeros_like(self.d),
            self.d,
            h_anchor=self.a,
            sample_weights=self.w,
            ridge=1,
            gamma=2,
        )
        torch.testing.assert_close(self.run_edit("ridge(H,D,1,2)"), expected)

    def test_masks_and_cap(self):
        self.assertAlmostEqual(self.run_edit("attn(outer(H,D))", 1).norm().item(), 0.08)
        for expr in ("skip()", "mlp(outer(H,D))", "band(outer(H,D),13,27)"):
            self.assertEqual(self.run_edit(expr).norm().item(), 0.0)

    def test_reject(self):
        for expr in (
            "__import__('os')",
            "H.cuda()",
            "H[0]",
            "H + D",
            "lambda: D",
            "ridge(H,D,0,2)",
            "scale(skip(),3)",
            "H",
            "outer(D,H)",
        ):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                self.run_edit(expr)
        self.d[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            self.run_edit("outer(H,D)")

    def test_composition(self):
        steps = parse("```python\ndef edit(H,D):\n x = mean(D)\n return outer(H, x)\n```")
        result = apply(steps, self.h, self.d, self.a, self.w, "model.layers.12.mlp.down_proj", 100)
        torch.testing.assert_close(result, self.run_edit("outer(H,D)"))
