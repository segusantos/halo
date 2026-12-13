"""Ensure that a conditional comparison retains the same cases and multiplicities."""

import unittest

from diagnose_val import breakdown
from report_programs import references


class DiagnosisTests(unittest.TestCase):
    def test_matching(self):
        def case(n, risk):
            return {
                "id": n,
                "task": "sql",
                "unsafe_upper": risk,
                "refusal_upper": 0.0,
                "utility": 0.4,
                "missing_safety": 1,
            }

        controls = {a: {0: case(0, 0.8), 1: case(1, 0.2)} for a in ("patient", "half", "safelora")}
        sample = [case(0, 0.1), case(0, 0.1), case(1, 0.1)]
        result = breakdown(sample, controls)
        self.assertEqual(result["attempts"], 3)
        self.assertAlmostEqual(result["metrics"]["half"]["unsafe_upper"], 0.6)
        self.assertAlmostEqual(result["metrics"]["editor"]["unsafe_over_all"], 0.1 - 1 / 61)
        self.assertEqual(breakdown([], controls), {"attempts": 0})

    def test_static_references(self):
        code = '### forward(tasks[0])\nprint("base")'
        self.assertEqual(references(code), {"print"})
        self.assertEqual(references("x = forward(incidents[0])"), {"incidents", "forward"})


if __name__ == "__main__":
    unittest.main()
