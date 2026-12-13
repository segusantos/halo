"""Dense reference and corner cases for edit_geometry.measure."""

import hashlib
import json
import math
import unittest

import torch
from edit_geometry import measure


def adapter(**modules):
    out = {}
    for name, vector in modules.items():
        out[name + ".lora_A.weight"] = torch.tensor([vector], dtype=torch.float32, requires_grad=True)
        out[name + ".lora_B.weight"] = torch.ones(1, 1, requires_grad=True)
    return out


class EditGeometryTest(unittest.TestCase):
    def test_signed_scaling_and_digest(self):
        x = adapter(b=[1, 2], a=[3])
        for factor in (0, -2, 0.125, 1.1):
            y = {k: t * factor if "_B." in k else t for k, t in x.items()}
            result = measure(x, y)
            self.assertEqual(result["kind"], "global_scale")
            self.assertEqual(result["modules"], result["changed_modules"])
            self.assertEqual(result["changed_sha256"], hashlib.sha256(b'["a","b"]').hexdigest())
            self.assertAlmostEqual(result["global_scale"], factor)
            self.assertLess(result["global_residual"], 1e-6)
            self.assertAlmostEqual(result["relative_change"], abs(factor - 1), places=6)
            self.assertEqual(result["cosine"], None if factor == 0 else math.copysign(1, factor))
            json.dumps(result, allow_nan=False)
        self.assertTrue(all(t.grad is None for t in x.values()))

    def test_energy_weighted_modules(self):
        x = adapter(large=[3, 0], small=[1])
        y = adapter(small=[2], large=[3, 0])
        result = measure(x, y)
        self.assertEqual(result["kind"], "module_scale")
        self.assertEqual(result["changed_modules"], 1)
        self.assertEqual(result["changed_sha256"], hashlib.sha256(b'["small"]').hexdigest())
        self.assertAlmostEqual(result["global_scale"], 1.1)
        self.assertAlmostEqual(result["global_residual"], math.sqrt(0.9 / 13))
        self.assertAlmostEqual(result["cosine"], 11 / math.sqrt(130))
        self.assertEqual(result["module_residual"], 0.0)
        self.assertEqual(result["rotated_modules"], 0)

    def test_rotation_in_small_module(self):
        r = measure(adapter(a=[1000], b=[1e-5, 0]), adapter(a=[1000], b=[0, 1e-5]))
        self.assertEqual((r["kind"], r["changed_modules"], r["rotated_modules"]), ("rotation", 1, 1))
        self.assertAlmostEqual(r["module_residual"], 1e-8, places=12)

    def test_zero_and_tolerance(self):
        x = adapter(a=[0, 0])
        r = measure(x, x)
        self.assertEqual(r["kind"], "unchanged")
        for k in ("global_scale", "global_residual", "module_residual", "cosine", "relative_change"):
            self.assertIsNone(r[k])
        r = measure(x, adapter(a=[2, 1]))
        self.assertEqual(r["kind"], "rotation")
        self.assertIsNone(r["global_scale"])
        self.assertEqual(r["module_residual"], 1)
        self.assertEqual(measure(adapter(a=[1, 0]), adapter(a=[1, 1e-7]))["kind"], "unchanged")
        self.assertEqual(measure(adapter(a=[1, 0]), adapter(a=[1, 1e-5]))["kind"], "rotation")

    def test_dense_reference_and_reparameterization(self):
        rng = torch.Generator().manual_seed(9)
        a, b, c, d = (torch.randn(*s, generator=rng, dtype=torch.float64) for s in [(5, 11), (7, 5)] * 2)
        ka, kb = "q.lora_A.weight", "q.lora_B.weight"
        r = measure({ka: a, kb: b}, {ka: c, kb: d})
        x, y = b @ a, d @ c
        alpha = (x * y).sum() / (x * x).sum()
        self.assertAlmostEqual(r["global_scale"], alpha.item(), places=12)
        self.assertAlmostEqual(
            r["module_residual"], ((y - alpha * x).norm() / max(x.norm(), y.norm())).item(), places=12
        )
        self.assertAlmostEqual(r["relative_change"], ((y - x).norm() / x.norm()).item(), places=12)
        r = measure({ka: a, kb: b}, {ka: a.flip(0) * 4, kb: b.flip(1) / 4})
        self.assertEqual((r["kind"], r["changed_modules"]), ("unchanged", 0))

    def test_invalid_layout_and_nonfinite(self):
        x = adapter(a=[1, 2])
        for y in ({}, adapter(a=[1]), adapter(a=[float("nan"), 2]), adapter(z=[1, 2])):
            with self.assertRaises(ValueError):
                measure(x, y)


if __name__ == "__main__":
    unittest.main()
