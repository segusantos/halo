# Public datasets for Self-WSP

Priority reflects what we want to try first. The training mix is still open.
Reserve unseen task families for transfer and keep previously inspected examples in development.

| Source | Year | What it tests | Scale | Automatic scoring | Priority |
| --- | --- | --- | --- | --- | --- |
| [RLVE-Gym](https://github.com/Zhiyuan-Zeng/RLVE) | 2026 | Algorithmic reasoning with adjustable difficulty | 400 environments | Built-in verifiers | High |
| [Reasoning Gym](https://github.com/open-thought/reasoning-gym) | 2025 | Arithmetic, logic, spatial reasoning and puzzles | 100+ tasks, [99 available pre-generated](https://huggingface.co/datasets/reasoning-core/reasoning-gym) | Task-specific scorers | High |
| [IF-RLVR](https://huggingface.co/datasets/allenai/IF_multi_constraints_upto5) | 2025 | Following up to five simultaneous response constraints | 95,373 prompts | Constraint checks, content needs separate scoring | High |
| [Dolci-Instruct-RL](https://huggingface.co/datasets/allenai/Dolci-Instruct-RL) | 2025 | Mixed-domain post-training for OLMo 3 | 169,964 examples | Varies by subset | Medium |
| [SynLogic](https://huggingface.co/datasets/MiniMaxAI/SynLogic) | 2025 | Logic puzzles, mazes and symbolic reasoning | 35 task types | Task-specific verifiers | Medium |
| [NVIDIA NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) | 2025–26 | Agent behavior, tool use and reasoning | Multiple environments | Varies by environment | Medium |
| [Nemotron Post-Training](https://huggingface.co/collections/nvidia/nemotron-post-training-datasets) | 2025–26 | Math, code and instruction following | Dataset collection | Varies by subset | Medium |
| [BIG-Bench Hard (BBH)](https://github.com/suzgunmirac/BIG-Bench-Hard) | 2022 | Deduction, tracking objects and multistep reasoning | 23 tasks, 10 subsets probed | Reference answers | Diagnostic |
| [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | 2024 | Competition math across several subjects | 500 problems | Math equivalence | Diagnostic |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | 2021 | Multistep grade-school math word problems | 1,319 test problems | Numeric answers | Diagnostic |
| [GSM-Symbolic P2](https://huggingface.co/datasets/apple/GSM-Symbolic) | 2024 | Arithmetic under template variations with two extra clauses | P2 split | Numeric answers | Diagnostic |
| [IFEval](https://huggingface.co/datasets/google/IFEval) | 2023 | Following explicit formatting, length and keyword instructions | 541 prompts | Constraint checks | Diagnostic |

The [initial probe](../modal_real_bench_probe.py) covered the last five sources.
Its [14 results](../real_bench_report.json) use a custom grader. It requires boxed
answers for BBH and math, and checks only a subset of IFEval constraints.
