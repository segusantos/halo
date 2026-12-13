import unittest
from unittest.mock import Mock

import torch
from bounded_probe import ReserveCode, ReservedEditor


class ReservationTests(unittest.TestCase):
    def test_mixed_batch(self):
        tok = Mock()
        tok.encode.side_effect = [[100], [101]]
        processor = ReserveCode(tok, prefix=2, budget=4)
        seq = torch.tensor([[101, 1, 100, 2, 3], [100, 1, 100, 101, 4], [100, 1, 2, 3, 4]])
        scores = torch.randn(3, 110)
        self.assertIs(processor(seq[:, :-1], scores), scores)
        new = processor(seq, scores)
        self.assertEqual(torch.isfinite(new[0]).sum().item(), 1)
        self.assertEqual(new[0].argmax().item(), 101)
        self.assertTrue(torch.equal(new[1:], scores[1:]))
        self.assertIs(processor(torch.cat([seq, seq], dim=1), scores), scores)

    def test_default_is_unchanged(self):
        e = ReservedEditor.__new__(ReservedEditor)
        self.assertEqual(e.generation_options(300), {})
        e.thinking = True
        e.tok = Mock()
        e.tok.encode.side_effect = [[100], [101]]
        (proc,) = e.generation_options(300)["logits_processor"]
        self.assertEqual(proc.budget, 2047)
