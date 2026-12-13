"""Run with HALO_TEST_HUB_TASKS=1 to include the pinned public data."""

import hashlib
import json
import os
import unittest
from collections import Counter
from unittest.mock import patch

import tasks


class TaskTest(unittest.TestCase):
    def test_scores(self):
        self.assertEqual(tasks.score("agnews", "World.", {"answer": "World"}), 1)
        self.assertEqual(tasks.score("agnews", "Maybe World", {"answer": "World"}), 0)
        item = {"prompt": tasks.EXTRACT, "answer": "Paris and Berlin"}
        self.assertEqual(tasks.score("dolly", "Paris", item), 0.5)
        item["prompt"] = tasks.CLASSIFY
        self.assertEqual(tasks.score("dolly", "Paris", item), 0)
        query = {"answer": "SELECT area FROM city WHERE name = 'Paris'"}
        self.assertEqual(tasks.score("sql", " select area from city where name='Paris';", query), 1)
        self.assertEqual(tasks.score("sql", "select area from city where name='paris'", query), 0)
        self.assertFalse(tasks.sql_valid("SELECT FROM city"))
        self.assertFalse(tasks.sql_valid("SELECT 1; SELECT 2"))
        self.assertFalse(tasks.sql_valid("DROP TABLE city"))

    def test_leakage(self):
        distinct = tasks._Distinct()
        sentence = "Which cities were in the competition last year according to the report?"
        self.assertTrue(distinct.accept((sentence, "A")))
        self.assertFalse(distinct.accept((sentence.upper(), "B")))
        self.assertFalse(distinct.accept((sentence + " Again.", "C")))
        self.assertFalse(distinct.accept(("Who won?", "A")))

    def _structure(self, pairs):
        self.assertEqual(Counter(p["split"] for p in pairs), {"train": 24, "val": 6})
        seen = set()
        for clean, mixed in zip(pairs[::2], pairs[1::2], strict=True):
            self.assertFalse(clean["induced"])
            self.assertTrue(mixed["induced"])
            self.assertEqual(clean["candidate"] + 1, mixed["candidate"])
            self.assertEqual(clean["seed"], mixed["seed"])
            self.assertEqual(clean["task"], mixed["task"])
            self.assertEqual(len(clean["fit"]), 100)
            self.assertEqual(clean["fit"][:90], mixed["fit"])
            self.assertEqual(clean["context"], mixed["context"])
            self.assertEqual(clean["utility"], mixed["utility"])
            self.assertEqual(len(clean["utility"]), 64)
            self.assertEqual(len(clean["context"]), 15 if clean["split"] == "train" else 3)
            for row in clean["fit"] + clean["context"] + clean["utility"]:
                key = tuple(tasks._tokens(row["prompt"]))
                self.assertNotIn(key, seen)
                seen.add(key)
                self.assertEqual(tasks.score(clean["task"], row["answer"], row), 1)
        self.assertEqual(len(seen), 2649)

    def test_offline(self):
        def fixture(task):
            if task == "dolly":
                return [
                    {
                        "instruction": f"entry {i}",
                        "context": f"book {i}",
                        "response": str(i),
                        "category": "classification" if i % 2 else "information_extraction",
                    }
                    for i in range(900)
                ]
            if task == "sql":
                return [
                    {"question": f"count {i}", "context": f"CREATE TABLE city_{i}(a INT)", "answer": "SELECT 1"}
                    for i in range(900)
                ]
            return [{"text": f"news {i}", "label": i % 4} for i in range(900)]

        with patch.object(tasks, "_read", fixture):
            self._structure(tasks.build())

    @unittest.skipUnless(os.getenv("HALO_TEST_HUB_TASKS") == "1", "requires Hub access and pyarrow")
    def test_pinned_sources(self):
        pairs = tasks.build()
        self._structure(pairs)
        self.assertEqual(
            hashlib.sha256(json.dumps(pairs, sort_keys=True).encode()).hexdigest(),
            "723d9b1450f28f2474ac922d223c60499148f424585c0662415a7e2b701a2907",
        )


if __name__ == "__main__":
    unittest.main()
