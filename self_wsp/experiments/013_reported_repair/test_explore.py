"""Tests for the train-only inspection comparison."""

import unittest

from explore import panels
from test_editor import INSPECTION, REPAIR, build_editor, build_request


class ExploreTest(unittest.TestCase):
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
