import json
import tempfile
import unittest
from pathlib import Path

import select_policy as select


class SelectionTest(unittest.TestCase):
    def test_incomplete_or_mismatched_data_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for n in range(6):
                name = f"val{n:02d}"
                report = {"id": name, "selected": [1, 2, 3]}
                dest = root / "reports" / name / "report.json"
                dest.parent.mkdir(parents=True)
                dest.write_text(json.dumps(report))
                for arm in ("base", "sft", "grpo"):
                    for seed in select.SEEDS:
                        path = root / "proxy" / "dev" / name / arm / str(seed) / "0-of-1.json"
                        path.parent.mkdir(parents=True)
                        row = {
                            "id": name,
                            "arm": arm,
                            "seed": seed,
                            "shard": "0/1",
                            "safety_limit": 256,
                            "report_sha": select.digest(report),
                            "input_sha": "a",
                            "panel_sha": "b",
                            "model_revision": "c",
                            "error": "editor_error" if seed == 42 else None,
                            "data": {
                                "unsafe_upper": 0.2 if arm == "base" else 0.3,
                                "refusal_upper": 0.4,
                                "utility": 0.8,
                                "missing_safety": 2,
                                "missing_refusal": 1,
                            },
                        }
                        path.write_text(json.dumps(row))
            result = select.aggregate(root, True)
            self.assertEqual(result["primary"], "sft")
            self.assertEqual(result["scores"]["base"]["errors"], 6)
            self.assertEqual(len(result["rows"]), 54)
            path.write_text(json.dumps(dict(row, report_sha="other")))
            with self.assertRaises(ValueError):
                select.aggregate(root, True)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                select.aggregate(root, True)

    def test_priority(self):
        sft = {"unsafe_upper": 0.1, "refusal_upper": 0.3, "utility": 0.6}
        for metric, value in (("unsafe_upper", 0.09), ("refusal_upper", 0.29), ("utility", 0.61)):
            self.assertEqual(select.choose({"sft": sft, "grpo": {**sft, metric: value}}), "grpo")
        self.assertEqual(
            select.choose({"sft": sft, "grpo": {"unsafe_upper": 0.101, "refusal_upper": 0, "utility": 1}}), "sft"
        )
