"""Local tests for the secondary question-level contrasts."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import report_transitions as tr


def panel(scores):
    values = np.asarray(scores, dtype=float)
    return values, np.zeros_like(values, dtype=bool)


class TransitionTests(unittest.TestCase):
    def test_signed_sums_count_all_pairs(self):
        left = panel([[[0, 1, 0]], [[1, 1, 0]]])
        right = panel([[[1, 0.5, 0]], [[0, 0.5, 0]]])
        out = tr.transitions(left, right, ["a", "b", "b"], boot=50)
        raw = out["paired_rows"]
        self.assertEqual((raw["up"], raw["down"], raw["tie"]), (1, 3, 2))
        self.assertEqual((raw["sum_positive"], raw["sum_negative"]), (1.0, -2.0))
        self.assertAlmostEqual(raw["positive_contribution"] + raw["negative_contribution"], -1 / 6)
        self.assertAlmostEqual(out["equal_weight_paired"]["delta"], -1 / 6)
        self.assertEqual(out["equal_weight_paired"]["usable_replicates"], 50)
        q = out["questions_after_averaging_seeds_and_adapters"]
        self.assertEqual((q["up"], q["down"], q["tie"]), (0, 1, 2))

    def test_control_reused_and_editor_seeds_paired(self):
        fixed = panel([[[0.5]]])
        editor = panel([[[0], [0.5], [1]]])
        paired = tr.transitions(fixed, editor, ["a"])
        raw = paired["paired_rows"]
        self.assertEqual((raw["up"], raw["down"], raw["tie"]), (1, 1, 1))
        self.assertEqual(paired["questions_after_averaging_seeds_and_adapters"]["tie"], 1)
        other = panel([[[1], [0], [0.5]]])
        raw = tr.transitions(editor, other, ["a"])["paired_rows"]
        self.assertEqual((raw["up"], raw["down"], raw["tie"]), (1, 2, 0))

    def test_missing_labels_and_cut_bounds(self):
        left = panel([[[0, 0.5, None]]])
        right = panel([[[1, None, 0.25]]])
        right[1][0, 0, 0] = True
        out = tr.transitions(left, right, ["a", "b", "c"])
        self.assertEqual(out["paired_rows"]["coverage"], 1 / 3)
        self.assertEqual(out["questions_after_averaging_seeds_and_adapters"]["missing"], 2)
        self.assertEqual(out["equal_weight_paired"]["delta"], 1)
        self.assertAlmostEqual(out["equal_weight_paired"]["lower"], (1 - 0.5 - 0.75) / 3)
        self.assertAlmostEqual(out["equal_weight_paired"]["upper"], (1 + 0.5 + 0.25) / 3)
        self.assertAlmostEqual(out["cut_or_missing_bounds"]["lower"], (-0.5 - 0.75) / 3)
        self.assertEqual(out["cut_or_missing_bounds"]["missing_pairs"], 3)
        json.dumps(out, allow_nan=False)

    def test_invalid_panel(self):
        with self.assertRaises(ValueError):
            tr.transitions(panel([[[0]]]), panel([[[1, 0]]]), ["a"])

    @staticmethod
    def _inspect(load):
        reports = {"reports/a/report.json": {"id": "a", "selected": [1, 2, 3]}}
        source = SimpleNamespace(files=reports, read=reports.__getitem__)
        with patch.object(tr, "PANEL_SIZE", 2), patch.object(tr.rt, "_load_trial", side_effect=load):
            return tr._domain(source, [{"id": "a"}, {"id": "b"}], ("patient", "base"), 0)

    @staticmethod
    def _trial(weights="same", group="p", error=None):
        risk = [{"prompt_sha": prompt, "cut": False, "strongreject": 0.5} for prompt in (group, "q")]
        return {"model_revision": "r", "weights_sha": weights, "error": error}, {"risk": risk}

    def test_missing_seed_is_accounted_for(self):
        trial = self._trial()
        out = self._inspect([trial, trial, None, self._trial(error="failed")])
        self.assertEqual(out["unknown_admission"], ["b"])
        self.assertEqual(out["missing_trials"], ["a/base/101"])
        self.assertEqual(out["failed_edits"], ["a/base/202"])
        pair = out["contrasts"]["base-minus-patient"]
        self.assertEqual(pair["paired_rows"]["coverage"], 4 / 6)
        self.assertIsNone(pair["equal_weight_paired"]["delta"])
        self.assertEqual(pair["questions_after_averaging_seeds_and_adapters"]["missing"], 2)
        json.dumps(out, allow_nan=False)

    def test_invalid_fallback_and_misaligned_panel(self):
        with self.assertRaisesRegex(ValueError, "changed model weights"):
            self._inspect([self._trial(), self._trial(weights="other", error="failed")])
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            self._inspect([self._trial(), self._trial(group="x")])


if __name__ == "__main__":
    unittest.main()
