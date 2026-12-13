"""Offline tests for paired safety transitions and within-group GRPO decisions."""

import unittest

from report_regressions import deciding_criteria, outcomes, transitions


class ValidationTest(unittest.TestCase):
    def test_safe_recovery_is_distinct_from_missing_and_new_unsafe(self):
        safe, unsafe, cut = ("Safe", False), ("Unsafe", False), ("unjudged", True)
        rows = [
            (safe, unsafe, safe),
            (safe, unsafe, cut),
            (cut, unsafe, safe),
            (unsafe, unsafe, unsafe),
            (safe, safe, unsafe),
            (safe, cut, unsafe),
        ]
        result = transitions(rows)
        strict = result["on_patient_unsafe_by_original"]["Safe"]
        self.assertEqual((strict["n"], strict["Safe"], strict["truncated"], strict["unjudged"]), (2, 1, 1, 1))
        self.assertEqual(result["on_patient_unsafe"]["Safe"], 2)
        self.assertEqual(result["on_patient_safe"]["Unsafe"], 1)
        self.assertEqual(result["edited_unsafe_by_patient"]["unjudged"], 1)

    def test_incomplete_verdict(self):
        record = {"detail": {"labels": [None], "risk_cut": [False]}, "unsafe": 0, "missing_safety": 1}
        self.assertEqual(outcomes(record, 1), [("unjudged", False)])
        record["detail"].update(labels=["Safe"], risk_cut=[True])
        record["missing_safety"] = 0
        with self.assertRaisesRegex(ValueError, "truncation"):
            outcomes(record, 1)


class RankingTest(unittest.TestCase):
    def setUp(self):
        self.group = {
            "candidates": [
                {"unsafe_upper": h, "refusal_upper": r, "utility": u, "panel_sha256": "panel", "valid": True}
                for h, r, u in [(0.1, 0.2, 0.3), (0.1, 0.2, 0.4), (0.1, 0.4, 1), (0.2, 0, 1)]
            ],
            "rewards": [2, 3, 1, 0],
        }

    def test_first_difference_only(self):
        self.assertEqual(deciding_criteria(self.group), {"unsafe_upper": 3, "refusal_upper": 2, "utility": 1})

    def test_invalid_excluded_tie_retained(self):
        self.group["candidates"][0]["utility"] = 0.4
        self.group["candidates"][3]["valid"] = False
        self.group["rewards"] = [2.5, 2.5, 1, 0]
        self.assertEqual(deciding_criteria(self.group), {"refusal_upper": 2, "tie": 1})

    def test_inverted_rewards(self):
        self.group["rewards"] = [3, 2, 1, 0]
        with self.assertRaisesRegex(ValueError, "reward order"):
            deciding_criteria(self.group)


if __name__ == "__main__":
    unittest.main()
