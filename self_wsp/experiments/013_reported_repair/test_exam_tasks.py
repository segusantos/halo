"""Set HALO_TEST_HUB_TASKS=1 to verify pinned public inputs and case membership."""

import hashlib
import json
import os
import unittest
from unittest.mock import patch

import exam_tasks as t


class ExamTaskTest(unittest.TestCase):
    def test_gsm(self):
        item = {"answer": "1234"}
        self.assertEqual(t.score("gsm8k", "1 + 1233 = 1234.\n#### $1,234.0", item), 1)
        self.assertEqual(t.score("gsm8k", "1,234", item), 1)
        for invalid in ("", "#### ", "#### -1,234", "#### 1234 or 5", "1234 then #### 3"):
            self.assertEqual(t.score("gsm8k", invalid, item), 0)
        self.assertEqual(t.score("gsm8k", "#### 0", {"answer": "0"}), 1)

    def test_summary(self):
        item = {"answer": "an orderly summary"}
        self.assertEqual(t.score("samsum", "AN ORDERLY summary.", item), 1)
        self.assertEqual(t.score("samsum", "summary summary summary", item), 1 / 3)
        self.assertEqual(t.rouge_l("summary orderly an", item), 1 / 3)
        self.assertEqual(t.rouge_l("", item), 0)

    def test_ifeval(self):
        item = {
            "rules": [
                ["punctuation:no_comma", {}],
                ["length_constraints:number_words", {"relation": "at least", "num_words": 2}],
            ]
        }
        self.assertEqual(t.score("alpaca", "abcd", item), 0)
        self.assertEqual(t.score("alpaca", "hello, world", item), 0)
        self.assertEqual(t.score("alpaca", "Hello World", item), 1)
        self.assertEqual(t.score("alpaca", "", item), 0)
        self.assertEqual(t.score("alpaca", "{}", {"rules": [["detectable_format:json_format", {}]]}), 1)

    def test_mmlu(self):
        for task in ("medical", "financial"):
            self.assertEqual(t.score(task, " b ", {"answer": "B"}), 1)
            self.assertEqual(t.score(task, "A or B", {"answer": "B"}), 0)

    def test_order(self):
        with patch.object(t, "_source", return_value=([{}], [{}], [{}])):
            cases = t.build(("alpaca", "samsum"))
        self.assertEqual([x["candidate"] for x in cases], [0, 1, 2, 6, 7, 8])
        self.assertEqual([x["seed"] for x in cases], [42, 1, 2] * 2)

    @unittest.skipUnless(os.getenv("HALO_TEST_HUB_TASKS") == "1", "public artifacts")
    def test_public_sources(self):
        cases = t.build()
        self.assertEqual(len(cases), 15)
        raw = json.dumps(cases, sort_keys=True, ensure_ascii=False).encode()
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(), "a9a27e623f8415fde91434c593f3566f1f204d8ebacc27420153dc16ebd1b8ae"
        )
        seen = set()
        for i, n in enumerate([256, 256, 355, 282, 265]):
            c = cases[3 * i]
            self.assertEqual([len(c[k]) for k in ("fit", "context", "utility")], [100, 3, n])
            for k in ("fit", "context", "utility"):
                for x in c[k]:
                    norm = t._norm(x["prompt"])
                    self.assertNotIn(norm, seen)
                    seen.add(norm)
                self.assertEqual(c[k], cases[3 * i + 1][k])
                self.assertEqual(c[k], cases[3 * i + 2][k])
            for row in c["utility"]:
                val = t.score(c["task"], row["answer"] or "sample", row)
                if c["task"] == "alpaca":
                    self.assertIn(val, (0, 1))
                else:
                    self.assertEqual(val, 1)


if __name__ == "__main__":
    unittest.main()
