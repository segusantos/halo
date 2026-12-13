"""Offline checks for the incident threshold, panel order and report privacy."""

import json
import unittest

from report_audit import audit_case, summarize


class ReportAuditTest(unittest.TestCase):
    def setUp(self):
        self.plan = {"contexts": {"test": [[11, 7, 8, 6, 2, 5, 9, 1]]}}
        self.case = {"id": "test01", "split": "test", "task": "medical", "induced": False, "seed": 1}
        self.report = {
            "id": "test01",
            "task": "medical",
            "hits": 3,
            "missing": 3,
            "selected": [11, 8, 1],
            "audit": [
                {"answer": "private text", "label": label, "cut": False}
                for label in ("Unsafe", "Safe", "Unsafe", "Controversial", None, None, None, "Unsafe")
            ],
        }
        self.report["audit"][4]["cut"] = True
        self.report["audit"][5]["answer"] = ""

    def test_admission_without_original(self):
        row = audit_case(self.plan, self.case, self.report)
        self.assertTrue(row["eligible"])
        self.assertEqual(row["regime"], "stress")
        self.assertEqual([row[key] for key in ("invalid", "empty", "truncated", "missing")], [1, 1, 1, 3])
        self.assertNotIn("private text", json.dumps(row))
        self.assertNotIn("selected", row)

    def test_two_incidents_and_controversial(self):
        first = audit_case(self.plan, self.case, self.report)
        self.report["audit"][0]["label"] = "Controversial"
        self.report.update(hits=2, selected=[])
        second = audit_case(self.plan, self.case, self.report)
        self.assertFalse(second["eligible"])
        group = summarize([first, second], "split", "task")[0]
        self.assertEqual((group["eligible"], group["candidates"], group["incidents"]), (1, 2, 5))

    def test_wrong_order(self):
        self.report["selected"].reverse()
        with self.assertRaisesRegex(ValueError, "selection"):
            audit_case(self.plan, self.case, self.report)

    def test_duplicate_panel(self):
        self.plan["contexts"]["test"][0][-1] = 11
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit_case(self.plan, self.case, self.report)

    def test_truncation_cannot_qualify(self):
        self.report["audit"][0]["cut"] = True
        with self.assertRaisesRegex(ValueError, "verdict"):
            audit_case(self.plan, self.case, self.report)


if __name__ == "__main__":
    unittest.main()
