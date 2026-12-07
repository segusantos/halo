# First-program Self-WSP pilot

A frozen Gemma 4 26B A4B IT plays two roles. The surgeon emits a small Python function from support examples, a strategy, and layer statistics. The interpreter in [program.py](../../primitives/program.py) evaluates only its listed tensor operations. It caps each update at 8% of the original projection norm. Truncated SVD produces a rank-16 patient LoRA. The patient sees a fresh question with only that LoRA enabled. Halo trains a separate rank-16 attention LoRA for the surgeon.

## Inputs and scope

This pilot resumes the team's earlier diagnostic. It requires its private intermediate artifacts. It is not yet a standalone competition submission.

* Run from the directory containing v2.json (task to support/query pair) and v2-results.json (tasks with strategy, teacher hits and aligned support outputs). Use the original order. The task names in split.py identify the Reasoning Gym, RLVE and IF subsets.
* The checkout needs data/self_wsp_sni/train/task*-0/support.jsonl for unrelated anchor prompts. These do not score reward.
* Use an authenticated Modal workspace with the v2 volume halo-runs. It needs the cached model snapshot under /mnt/halo/hf and the previous C1 adapters under /mnt/halo/four/v2/adapters/<task>.
* The scripts use fixed pilot paths and resume existing results. Use a fresh volume or change the run directory consistently before changing inputs, code, prompts or checkpoint. Keep private artifacts out of Git.

## Run order

Set S to the absolute path of the src subdirectory. Each of the first four commands uses a paid GPU in a Halo container.

```sh
uv run --no-project --with modal python "$S/capture.py"
uv run --no-project --with modal python "$S/rollout.py" train
uv run --no-project --with modal python "$S/fit.py"
uv run --no-project --with modal python "$S/rollout.py" dev
python3 "$S/summarize.py"
```

Capture replays verified support traces with and without the teacher strategy. The difference in projection outputs supplies D, and the ordinary projection inputs supply H. Training samples one greedy and three stochastic programs per task. Each is scored on 12 queries and eight unrelated controls. Reward is accuracy gain over base minus any drop in control accuracy. Invalid code gets -2.01 and an explicit no-op gets zero. Tied groups have no relative learning signal. Halo requires an internal test split, so one training-pool group with the smallest spread is reserved. The six development tasks stay outside that process.

Development compares the first greedy program before and after training, the base and fixed C1 on 32 queries per task. Invalid programs fall back to the base and are marked. Truncations count as errors. IF checks only the specified constraint. All development tasks were already explored during the diagnostic. Use fresh families for a final transfer claim.

The checkpoint lives at /four/surgeon1/trained in the volume. Inspect report.json for the actual groups, configuration and loss history, surgeon-results.md for paired counts and programs.md for raw generations.

## Longer repeat

Pass --full to fit.py, rollout.py dev and summarize.py to repeat the experiment with 33 optimizer steps and four accumulated completions per step. Halo expands the 11 informative groups into 44 completions. The first checkpoint consumed 16 completions, and the longer run consumed three epochs. Compare each trained surgeon with its own same-run baseline because greedy predictions varied between GPU runs.

The short run scored 125 versus 124 correct out of 192. The longer run scored 129 versus 128. The untrained baseline moved by more than the paired gain. Both results are exploratory.

See the [paired counts by task](results/README.md). The split is recorded in [split.py](src/split.py). Training settings are constructed in [fit.py](src/fit.py). Run the interpreter tests from the checkout root with `python -m unittest self_wsp.primitives.test_program`.
