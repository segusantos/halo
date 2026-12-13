import unittest

import torch
from memory_probe import ArchivedMemoryEditor, MemoryEditor
from tensor_memory import Session
from test_editor import build_editor, build_request


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.session = Session()
        self.factors = {"q.lora_A.weight": torch.eye(2), "q.lora_B.weight": torch.eye(2)}
        self.base = lambda k: torch.eye(2)
        self.forward = lambda text, kind, layer: torch.tensor([[1.0, 2.0], [2.0, 5.0]])

    def store(self):
        return self.session.inspect(
            'z = forward(incidents[0]["prompt"], "activation", 0)\nkeep("z", z[1]-z[0])',
            self.factors,
            self.base,
            self.forward,
            incidents=["hello"],
        )

    def test_use_and_isolation(self):
        self.assertIn("z", self.store())
        code = 'out["q.lora_B.weight"] = saved["z"].unsqueeze(1) @ torch.ones_like(saved["z"]).unsqueeze(0)'
        updated = self.session.repair(code, self.factors, self.base)
        self.assertEqual(updated["q.lora_B.weight"].tolist(), [[1, 1], [3, 3]])
        self.assertEqual(self.session.queries, [("incident", "activation")])
        self.assertGreater(self.session.reads, 0)
        with self.assertRaises(ValueError):
            Session().repair(code, self.factors, self.base)
        for expr in ("saved = factors", 'saved["z"] = 0', 'forward("a")', 'keep("x", saved["z"])'):
            with self.assertRaises(ValueError):
                self.session.repair(expr + "\n" + code, self.factors, self.base)

    def test_limits_and_reset(self):
        for expr in (
            'keep("z", "text")',
            'keep("z", torch.eye(1550))',
            'keep("z", torch.eye(1))\nkeep("z", torch.eye(1))',
            'keep("not a key", torch.eye(1))',
        ):
            self.store()
            with self.assertRaises(ValueError):
                self.session.inspect(expr, self.factors, self.base, self.forward)
            self.assertFalse(self.session.stored)


class HandoffTests(unittest.TestCase):
    def test_editor_carries_query_output(self):
        e = build_editor(
            'keep("direction", forward(tasks[1], "activation")[0])',
            'out["q.lora_B.weight"] = factors["q.lora_B.weight"] + saved["direction"].unsqueeze(0)',
        )
        e.__class__ = MemoryEditor
        e.separated = 0
        req = build_request("test")
        req["forward"].return_value = torch.rand(2, 2)
        r = e.run([req], 1337)[0]
        self.assertIsNone(r["error"])
        self.assertNotIn("visible only as text", r["messages"][0]["content"])
        self.assertIn('saved["name"]', r["messages"][2]["content"])
        e.__class__ = ArchivedMemoryEditor
        self.assertIn("visible only as text", e._initial(req["factors"], {})[0])
        self.assertNotIn('saved["name"]', e.repair_instructions)
        self.assertEqual(e.trace(req)["saved_tensors"], 1)
        self.assertEqual(e.trace(req)["memory_reads"], 1)
        self.assertEqual(e.trace(req)["paired_sources"], {"task": 1})
