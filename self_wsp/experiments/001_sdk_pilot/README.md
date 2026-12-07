# SDK pilot

This entry indexes the implementation at commit 8640b7c8 on work. The original paths and commands are unchanged.

The [contract](../../sdk/contract.py) lets a generated Python program inspect support performance, evaluate a strategy and probe layer shifts. It can emit a C1 edit, request bounded micro-LoRA training or abstain. The [host](../../sdk/host_harness.py) and [runner](../../sdk/sandbox_runner.py) mediate calls. See the [task suite](../../tasks/suite_v1.py) for the split.

The [builder](../../modal_build_sft_pilot.py) used GPT-4.1 to propose programs. The [build report](../../sft_pilot_build_report.json) records 36 accepted examples from 48 attempts plus 16 replay rows. See the [training](../../modal_train_sft_pilot.py) and [evaluation](../../modal_eval_sft_pilot.py) entry points for launch instructions and artifact requirements.

## Held-out pilot

The [v1c 8K report](../../heldout_eval_sft_pilot_v1c_8k.json) covers four episodes. P1 supplies support only. P2 adds a task specification.

| Method | P1 | P2 | Overall |
|---|---:|---:|---:|
| Original programmer with SDK | 95.16% | 31.25% | 62.70% |
| Trained programmer with SDK | 95.16% | 41.41% | 67.86% |
| In-context reference | 100% | 78.12% | 88.89% |

The gain comes entirely from the two P2 episodes. More families are needed to estimate transfer.
