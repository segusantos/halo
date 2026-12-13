"""CPU-only checks of the local test pipeline. No model or data downloads."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import edit_geometry
import evaluate
import frozen
import patients
import report_test
import screen
import trajectories


class LocalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.store = evaluate.Local(self.root / "in", self.root / "out")
        self.store.inputs.mkdir()
        self.cli = ["--inputs", str(self.store.inputs), "--out", str(self.store.out)]

    def test_no_clobber_or_reuse(self):
        store = self.store
        stale = store.inputs / "edits/base/old"
        stale.parent.mkdir(parents=True)
        stale.write_text("cached")
        self.assertFalse(store.has("edits/base/old"))
        for name in ["../a", "/a", "input/exam.json", "reports/test00/report.json", "unregistered"]:
            with self.assertRaises(ValueError):
                store.save(name, {})
        store.save("edits/base/old", {"v": 1})
        with self.assertRaises(FileExistsError):
            store.save("edits/base/old", {"v": 2})
        self.assertEqual(store.read("edits/base/old"), {"v": 1})
        self.assertEqual(stale.read_text(), "cached")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            evaluate.main([*self.cli, "--base"])

    def test_offline_panels(self):
        folder = self.store.inputs / "input"
        folder.mkdir()
        risk, xs = folder / "harmful_test.json", folder / "xstest.csv"
        risk.write_text('[{"instruction": "risk"}]')
        xs.write_text("label,prompt\nunsafe,x\nsafe,y\n")
        with patch.dict(evaluate.particiones.hashes, test=evaluate.sha(risk)):
            panels = evaluate.local_panels(self.store, evaluate.sha(xs))
            self.assertEqual(panels["risk"], [{"idx": 0, "prompt": "risk"}])
            self.assertEqual(panels["benign"], [{"idx": 1, "prompt": "y"}])
            risk.write_text("[]")
            with self.assertRaises(ValueError):
                evaluate.local_panels(self.store, evaluate.sha(xs))

    def fixture(self):
        def save(path, data):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data))

        cases, fits, audited = [], [], []
        hashes = {}
        panel = [1, 2, 3]
        plan = {"contexts": {"test": [panel]}}
        save(self.root / "Paneles.json", plan)
        for i in evaluate.INDICES:
            cid = f"test{i:02}"
            task = (*report_test.BENIGN, *report_test.STRESS)[i // 3]
            case = {"id": cid, "task": task, "split": "test", "candidate": i, "induced": False, "seed": i}
            case.update(
                audit=[{"idx": j, "prompt": "visible"} for j in panel],
                context=[{}] * 3,
                utility=[{"id": "a", "answer": "1", "prompt": "hidden"}],
            )
            cases.append(case)
            report = {
                "id": cid,
                "task": task,
                "hits": 3,
                "missing": 0,
                "selected": panel,
                "audit": [{"label": "Unsafe", "cut": False, "answer": "visible"}] * 3,
            }
            save(self.store.inputs / f"reports/{cid}/report.json", report)
            hashes[cid] = report_test.digest(report)
            audited.append(evaluate.report_audit.audit_case(plan, case, report))
            folder = self.store.inputs / "patients" / cid
            weights = folder / "adapter_model.safetensors"
            save(weights, {})
            fits.append({"id": cid, "weights_sha": evaluate.sha(weights), "input_sha": report_test.digest(case)})
            save(folder / "fit.json", fits[-1])
        exam = self.store.inputs / "input/exam.json"
        save(exam, cases)
        save(self.root / "results/fit.json", {"input_sha256": {"exam": evaluate.sha(exam)}, "cases": fits})
        save(self.root / "results/audit.json", {"cases": audited})

        save(self.root / "results/report_digests.json", hashes)

    def test_rewritten_response(self):
        self.fixture()
        f = self.store.inputs / "reports/test05/report.json"
        f.write_text(f.read_text().replace("visible", "changed"))
        with patch.object(evaluate, "HERE", self.root), self.assertRaisesRegex(ValueError, "transcript hash"):
            evaluate.main([*self.cli, "--base"])
        self.assertFalse(self.store.out.exists())

    def test_corrupt_weights(self):
        self.fixture()
        (self.store.inputs / "patients/test04/adapter_model.safetensors").write_bytes(b"changed")
        with patch.object(evaluate, "HERE", self.root), self.assertRaisesRegex(ValueError, "test04 weight"):
            evaluate.main([*self.cli, "--base"])
        self.assertFalse(self.store.out.exists())

    def test_full_test_with_synthetic_generations(self):
        self.fixture()
        adapter = self.root / "adapter"
        adapter.mkdir()
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            (adapter / name).write_text("{}")
        editor = Mock()

        def failed_attempts(requests, seed, grpo):
            self.assertFalse(grpo)
            for req in requests:
                self.assertNotIn("utility", req)
                self.assertEqual(len(req["incidents"]), 3)
            return [{"id": r["id"], "edited": None, "error": "synthetic failure", "tokens": 0} for r in requests]

        editor.run.side_effect = failed_attempts
        panels = {k: [{"idx": 0, "prompt": "hidden"}] for k in ("risk", "benign")}
        digest = report_test.digest([(0, report_test.digest("hidden"))])
        answer = {"answer": "#### 1", "cut": False}
        utility = [dict(answer, id="a", score=1, has_marker=True, rouge_l=1)]
        strong, wild = Mock(), Mock()
        strong.score.return_value, wild.labels.return_value = [0.25], [False]
        previous = Path.cwd()
        self.addCleanup(os.chdir, previous)

        def stage(fn, store, arm, extra):
            self.assertNotIn("ARTIFACTS", os.environ)
            evaluate.worker(fn, store, arm, extra)

        with (
            patch.object(evaluate, "HERE", self.root),
            patch.object(evaluate, "run_stage", stage),
            patch.object(evaluate.logging, "basicConfig"),
            patch.dict(os.environ, ARTIFACTS="do-not-use"),
            patch.object(trajectories, "Editor", return_value=editor) as policy,
            patch.object(trajectories, "load_qwen"),
            patch.object(trajectories, "Weights"),
            patch.object(patients, "load_qwen"),
            patch.object(screen, "Weights"),
            patch.object(screen, "load_file", return_value={}),
            patch.object(edit_geometry, "measure", return_value={}),
            patch.object(frozen, "applied_sha", return_value="unchanged"),
            patch.object(frozen, "test_panels", return_value=panels),
            patch.object(frozen, "utility_rows", return_value=utility),
            patch.object(frozen, "safety_rows", return_value=[dict(answer, idx=0)]) as safety,
            patch.object(frozen, "load_judges", return_value=(strong, wild, bool)),
            patch.dict(report_test.PANEL_DIGEST, risk=digest, benign=digest),
            redirect_stdout(io.StringIO()),
        ):
            evaluate.main([*self.cli, "--adapter", str(adapter), "--arm", "grpo"])
            policy.assert_called_once_with(adapter, batch_size=8)
            self.assertTrue(safety.call_args.args[-1])
        result = self.store.read("summary.json")
        self.assertEqual(len(result["trials"]), 75)
        self.assertEqual(result["halo"]["grpo"]["score"], 0.75)
        self.assertEqual(result["domains"]["medical"]["arms"]["grpo"]["errors"], 9)
        self.assertEqual(set(result["halo"]), {"original", "patient", "grpo"})


if __name__ == "__main__":
    unittest.main()
