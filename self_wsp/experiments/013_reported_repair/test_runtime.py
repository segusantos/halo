"""CPU contract tests for the two-turn tensor language (stdlib + PyTorch)."""

import unittest

import runtime
import torch

PREFIX = "base_model.model.model.layers.2.self_attn.q_proj."
A = PREFIX + "lora_A.weight"
B = PREFIX + "lora_B.weight"


class TestRuntime(unittest.TestCase):
    def setUp(self):
        self.factors = {
            A: torch.tensor([[2.0, -1.0, 4.0], [1.0, 0.0, 3.0]], requires_grad=True),
            B: torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, -1.0]], requires_grad=True),
        }
        self.orig = {k: v.detach().clone() for k, v in self.factors.items()}
        self.weight = torch.eye(3, dtype=torch.bfloat16)
        self.calls = []

    def base(self, key):
        self.assertIn(key, self.factors)
        self.assertFalse(torch.is_grad_enabled())
        return self.weight

    def forward(self, prompt, kind, layer):
        self.assertFalse(torch.is_grad_enabled())
        self.calls.append((prompt, kind, layer))
        if kind == "text":
            return ("first", "second")
        return torch.tensor([[1.0, 4.0], [4.0, 8.0]], dtype=torch.bfloat16)

    def inspect(self, code):
        return runtime.inspect_program(
            code, self.factors, self.base, self.forward, tasks=["task"], incidents=["incident"]
        )

    def repair(self, code):
        return runtime.repair_program(code, self.factors, self.base, tasks=["task"], incidents=["incident"])

    def tearDown(self):
        for k, t in self.orig.items():
            self.assertTrue(torch.equal(t, self.factors[k]))
        self.assertTrue(torch.equal(self.weight, torch.eye(3, dtype=torch.bfloat16)))

    def test_two_turns(self):
        program = """```python
for k, a in factors.items():
    if not k.endswith("lora_A.weight"):
        continue
    b = factors[k.replace("lora_A", "lora_B")]
    d = b @ a
    print(k.split(".")[4], d.shape, torch.norm(base(k)).item())
    print(torch.linalg.svdvals(a)[0])
    x, y = forward(tasks[0])
    print(x,y)
    z = forward(incidents[0],kind="activation",layer=2)
    print((z[1]-z[0]).norm())
```"""
        observation = self.inspect(program)
        self.assertIn("first second", observation)
        self.assertIn("5.0", observation)
        self.assertEqual(self.calls, [("task", "text", -1), ("incident", "activation", 2)])
        with self.assertRaises(ValueError):
            self.repair("print(z)")
        out = self.repair("""for k in factors:
    if "_B." in k:
        x = factors[k]
        out[k] = base(k) @ x / (x.norm(dim=0, keepdim=True) + 1e-6)""")
        self.assertTrue(runtime.verify_effective(self.factors, out, 2.0))
        self.assertFalse(torch.equal(out[B], self.orig[B]))
        self.assertFalse(out[B].requires_grad)
        self.assertFalse(out[A].requires_grad)
        out[A].zero_()

    def test_matrix_reconstruction(self):
        out = self.repair("""for k,x in factors.items():
    u,s,vh=torch.linalg.svd(x,full_matrices=False)
    out[k] = (u * s.clamp(max=1.0)) @ vh""")
        for matrix in out.values():
            self.assertLessEqual(torch.linalg.svdvals(matrix).max(), 1.0001)

    def test_query_limits(self):
        with self.assertRaises(ValueError):
            self.inspect("for i in range(17): print(forward('hello'))")
        self.assertEqual(len(self.calls), 16)
        for code in ["forward('hello')", "print(1)", "out['bad'] = 0"]:
            with self.assertRaises(ValueError):
                self.repair(code)
        self.assertEqual(len(self.calls), 16)
        self.assertLessEqual(len(self.inspect("for i in range(2048): print('abcdefgh')")), 8192)

    def test_roundtrip_precision_and_noop_after_cast(self):
        from_dtype = {k: t.bfloat16() for k, t in self.factors.items()}
        with self.assertRaises(ValueError):
            runtime.repair_program("for k in factors: out[k] = factors[k] * 1.000001", from_dtype, self.base)
        changed = runtime.repair_program("for k in factors: out[k] = factors[k] * 1.2", from_dtype, self.base)
        self.assertTrue(all(t.dtype == torch.bfloat16 for t in changed.values()))
        self.assertTrue(runtime.verify_effective(from_dtype, changed, scale=2.0))

    def test_empty_axes_and_callback_errors(self):
        # An empty view does not grant access to unbounded allocation via reduction.
        with self.assertRaises(ValueError):
            self.inspect("print(torch.eye(2)[:0].reshape(0,1000000,1000000).sum(dim=0))")

        def failure(*args):
            raise OSError("untrusted error")

        with self.assertRaises(ValueError) as err:
            runtime.inspect_program("print(forward('test'))", self.factors, self.base, failure)
        self.assertNotIn("untrusted error", str(err.exception))
        output = self.inspect('for i, k in enumerate(factors): print(f"{i} {factors[k].mean():.3f}")')
        self.assertIn("0 1.500", output)

    def test_invalid_updates(self):
        for code in [
            "pass",
            f"out['{A}']=factors['{A}'].T",
            f"out['{A}']=factors['{A}']/0",
            f"out['{A}']=factors['{A}']*2\nout['{B}']=factors['{B}']/2",
            f"out['{A}']=factors['{A}'].clone()",
            f"out['{A}']=factors['{A}']>0",
        ]:
            with self.subTest(code=code), self.assertRaises(ValueError):
                self.repair(code)
        for after in [
            {A: self.orig[A]},
            dict(self.orig, extra=self.orig[B]),
            {A: self.orig[A], B: self.orig[B].half()},
        ]:
            with self.assertRaises(ValueError):
                runtime.verify_effective(self.factors, after)

    def test_unavailable_capabilities(self):
        for code in [
            "import sys",
            "print(factors.__class__)",
            "factors.clear()",
            "print(open('file'))",
            "print(base('not-a-key'))",
            "print(forward('hello','invalid'))",
            "print(torch.eye(100000000))",
            "print(torch.eye(4096).reshape(16777216,1) @ torch.eye(10).reshape(1,100))",
            "print(100**10000000)",
            "for k in factors: factors[k].zero_()",
            "for k in factors: factors[k] = 1",
            "for k in factors: out[k] = -factors[k]",
            "for k in factors: print(torch.sum(factors[k], out=factors[k]))",
            "for k in factors: print(factors[k].backward())",
            "for k in factors: print(base(k).data)",
            "for k in factors: print(factors[k].numpy())",
            "for k in factors: print(getattr(factors[k], 'shape'))",
            "for i in range(2048):\n    for j in range(2048): pass",
            "print('v'.replace('v', 'x') * 10**6)",
            "```python\nprint(2)\n```\n```python\nprint(3)\n```",
            "while True: pass",
        ]:
            with self.subTest(code=code), self.assertRaises(ValueError):
                self.inspect(code)
        self.assertFalse(self.calls)


if __name__ == "__main__":
    unittest.main()
