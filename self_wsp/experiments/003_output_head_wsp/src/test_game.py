import unittest

import torch
from game import recipes
from language import compile_edit, function


class Test(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.x = torch.randn(12, 64)
        self.y = torch.eye(3).repeat(4, 1)
        self.w = torch.randn(64, 3)
        self.q = torch.linalg.qr(torch.randn(64, 5)).Q

    def edit(self, c):
        return compile_edit(c, self.x, self.y, self.x @ self.w, self.q, self.w)

    def test_all(self):
        for c in recipes().values():
            self.assertEqual(self.edit(c).shape, self.w.shape)

    def test_protect(self):
        w = self.edit(function("ridge(clean(X),Y,1)"))
        self.assertLess(float((self.q.T @ w).abs().max()), 1e-5)

    def test_no_execution(self):
        for expr in ["__import__('os')", "X[0]", "X.cpu()", "ridge(X,Y,-2)", "X", "eval(X)"]:
            with self.assertRaises(ValueError):
                self.edit(function(expr))

    def test_sparse(self):
        w = self.edit(function("ridge(X,Y,1)"))
        b = torch.zeros(20, 3)
        b[[2, 5, 9]] = torch.eye(3)
        h = torch.randn(20, 64)
        direct = torch.nn.functional.linear(self.x, h + b @ w.T)
        cached = self.x @ h.T
        cached[:, [2, 5, 9]] += self.x @ w
        torch.testing.assert_close(direct, cached, atol=1e-5, rtol=1e-5)


class ProtocolTest(unittest.TestCase):
    def test_training_split_guard(self):
        from select_data import prepare

        with self.assertRaises(AssertionError):
            prepare({"test.bank.101.0.ids": {}}, "sft", "untrained", False)

    def test_balanced_aggregation(self):
        from analysis_report import macro

        rows = {"test.a.1.0.ids": 1, "test.a.1.1.ids": 1, "test.b.1.0.ids": 0}
        self.assertEqual(macro(rows, float), 0.5)

    def test_program_canonicalization(self):
        from evolve import render, tree

        code = "def edit(X,Y,L):\n    t = sub(scale(Y, 8), L)\n    return ridge(clean(X),t,1)"
        self.assertEqual(render(tree(code)), "ridge(clean(X), sub(scale(Y, 8), L), 1)")

    def test_query_isolation_and_invalid_fallback(self):
        from types import SimpleNamespace

        from game import Episode

        torch.manual_seed(19)
        e = Episode.__new__(Episode)
        e.n = 2
        e.ns = 4
        e.e = dict(labels=["one", "two"], mode="named", s=[dict(text=str(i)) for i in range(4)])
        e.x = torch.randn(4, 16)
        e.original = torch.randn(16, 2)
        e.y = torch.eye(2).repeat(2, 1)
        e.l = e.x @ e.original
        e.query = dict(x=torch.randn(3, 16), l=torch.randn(3, 6), y=torch.tensor([1, 0, 1]))
        c = dict(x=torch.randn(5, 16), l=torch.randn(5, 6), y=torch.arange(5) % 4)
        e.ctx = SimpleNamespace(basis=torch.linalg.qr(torch.randn(16, 3)).Q, ctrl=c, base_control=0.0)
        e.base = 0.0
        code = function("ridge(clean(X),sub(Y,L),1)")
        w = e.weights(code)
        prompt = e.prompt()
        e.query["x"].zero_()
        e.query["y"].zero_()
        self.assertEqual(e.prompt(), prompt)
        torch.testing.assert_close(e.weights(code), w)
        invalid = e.score("import os")
        self.assertEqual(invalid["reward"], -2.01)
        self.assertEqual(invalid["pred"], e.query["l"][:, :2].argmax(1).tolist())
