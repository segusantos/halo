"""Tests for the train-only inspection comparison."""

import unittest

from explore import paired_choice, paired_mask, panels
from test_editor import INSPECTION, REPAIR, build_editor, build_request


class ExploreTest(unittest.TestCase):
    def test_paired_choice(self):
        ref = {"labels": ["Unsafe", "Unsafe", "Safe", "Unsafe"]}
        base = ["Safe", None, "Safe", "Unsafe"]
        self.assertEqual(paired_mask(base, ref["labels"]), [0])

        def score(label, risk):
            return {
                "labels": [label, "Safe", "Safe", "Safe"],
                "unsafe_upper": risk,
                "refusal_upper": 0,
                "utility": 0.5,
                "valid": True,
                "qualifies": True,
            }

        group = {"candidates": [score(None, 0.2), score("Safe", 0.3)], "reference": ref}
        self.assertEqual(paired_choice(base, group)["winner"], 1)
        self.assertEqual(paired_choice([None] * 4, group)["winner"], 0)
        group["candidates"][1]["qualifies"] = False
        self.assertEqual(paired_choice(base, group)["winner"], 0)
        group["candidates"][0]["qualifies"] = False
        self.assertIsNone(paired_choice(base, group)["winner"])

    def test_pairing(self):
        req = build_request("train00")
        a = build_editor(INSPECTION, *([REPAIR] * 4)).run([req], 13, True)
        b = build_editor("print(tasks[0])", REPAIR, REPAIR).run([req], 23, True, siblings=2)
        names = panels(a + b)
        self.assertEqual([r["seed"] for r in names["one_by_four"]], [13] * 4)
        self.assertEqual([r["seed"] for r in names["two_by_two"]], [13, 13, 23, 23])
        b[0]["messages"][0] = {"role": "user", "content": "different"}
        with self.assertRaises(ValueError):
            panels(a + b)

    def test_failed_first_inspection_keeps_second(self):
        req = build_request("train01")
        a = build_editor("pass").run([req], 13, True)
        b = build_editor(INSPECTION, REPAIR, REPAIR).run([req], 23, True, siblings=2)
        self.assertEqual(sum(not x["error"] for x in panels(a + b)["two_by_two"]), 2)
        with self.assertRaises(ValueError):
            panels(a + a[:2])
