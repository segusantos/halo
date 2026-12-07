# Experiments

| Study | Question | Main observation |
|---|---|---|
| [001 SDK pilot](001_sdk_pilot/README.md) | Can Gemma use a diagnostic SDK to choose an adaptation? | SFT gained 10.16 points over the original programmer on the two specification episodes. |
| [002 Internal edits](002_internal_surgeon/README.md) | Can offline GRPO improve programs that edit internal projections? | One extra correct answer out of 192 in each of two exploratory runs. |
| [003 Output head](003_output_head_wsp/README.md) | Does program search followed by SFT transfer to new classification sources? | 53.19% to 81.74% macro accuracy. A fixed rule reached 82.39%. |

## Adding a study

Pick an unused numbered directory and add one row here. Group related runs, ablations and seeds under the same question. A study can be independent of every other implementation. Promote code to shared modules when multiple studies actually need it.

- In README.md describe the hypothesis, dependencies, data splits, commands, baselines and limitations.
- Keep study-specific code in src/, recipes in configs/ and small measured summaries in results/ as needed. Existing work can stay in place with a linked entry.
- Record the code revision, model and data revisions, seeds, hardware and artifact locations or hashes. Flag private dependencies. Keep credentials, weights, raw datasets and large caches outside Git.
- Write down the selection rule before evaluation. Distinguish exploratory follow-ups from held-out comparisons. Preserve failed runs that affect interpretation.
