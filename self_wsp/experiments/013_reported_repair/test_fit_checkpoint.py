"""Check the SFT to offline GRPO handoff with tiny CPU adapters and a stand-in trainer."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import fit_editor as fit
import torch
from safetensors.torch import load_file, save_file


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.sft = self.root / "sft"
        self.sft.mkdir()
        self.ckpt = self.root / "checkpoints/checkpoint-2"
        self.ckpt.mkdir(parents=True)
        (self.ckpt / "trainer_state.json").write_text(json.dumps({"global_step": 2, "log_history": [{"loss": 1}]}))
        (self.ckpt / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "/tmp/snapshot"}))
        self.base = {"q_proj.lora_B.weight": torch.tensor([[1.0]])}
        save_file(self.base, self.sft / fit.WEIGHTS)

    @patch.multiple(fit, create=True, torch=torch, load_file=load_file)
    def test_export_requires_effective_update(self):
        for value, error in [(0.0, "No effective"), (1.0, "identical"), (float("nan"), "non-finite")]:
            with self.subTest(value=value), self.assertRaisesRegex(RuntimeError, error):
                save_file({"q_proj.lora_B.weight": torch.tensor([[value]])}, self.ckpt / fit.WEIGHTS)
                fit.export(self.root, 2, self.sft)
            self.assertFalse((self.root / "adapter").exists())
        save_file({"q_proj.lora_B.weight": torch.tensor([[1.1]])}, self.ckpt / fit.WEIGHTS)
        result = fit.export(self.root, 2, self.sft)
        self.assertEqual(result["adapter_sha256"], fit.sha(self.root / "adapter" / fit.WEIGHTS))
        cfg = json.loads((self.root / "adapter/adapter_config.json").read_text())
        self.assertEqual(cfg["base_model_name_or_path"], fit.MODEL)
        self.assertEqual(result["logs"], [{"loss": 1}])

    def test_grpo_only_runs_after_verifying_sft_weights(self):
        for restored, live, error in [
            (False, {}, "Missing SFT"),
            (True, {}, "differ"),
            (True, {"q_proj.lora_B.weight": torch.tensor([[2.0]])}, "differ"),
            (True, self.base, None),
        ]:
            run = Mock()
            trainer = SimpleNamespace(model=object())
            context = object()
            offline = SimpleNamespace(run_trainer=run, with_distributed_teardown=lambda call: call)
            offline.main = lambda o=offline, t=trainer, c=context: o.run_trainer(t, c, override=True)
            restore = Mock(return_value=restored)
            with (
                self.subTest(restored=restored, error=error),
                patch.multiple(
                    fit,
                    create=True,
                    torch=torch,
                    offline=offline,
                    load_file=load_file,
                    restore_adapters=restore,
                    get_peft_model_state_dict=Mock(return_value=live),
                ),
            ):
                if error:
                    with self.assertRaisesRegex(RuntimeError, error):
                        fit.warm_grpo(self.sft)
                    run.assert_not_called()
                else:
                    fit.warm_grpo(self.sft)
                    run.assert_called_once_with(trainer, context, override=True)
                restore.assert_called_once_with(str(self.sft), trainer.model, is_cp_mode=False)
