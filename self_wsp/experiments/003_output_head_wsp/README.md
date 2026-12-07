# Self-WSP for few-shot classification

Can Gemma learn to write a weight update for another copy of itself? The surgeon reads a small labeled support set and diagnostics. It writes one Python function. A restricted interpreter evaluates the function on support tensors and exports a low-rank update to the frozen patient's output projection. The patient never loads the surgeon LoRA and receives no demonstrations at query time. The in-context baseline receives all the demonstrations.

The primary comparison changes only the surgeon checkpoint. Both surgeons get the same information, allowed operations and one greedy generation. See [the evaluation plan](protocol.md) and the [measured results](results/RESULTS.md). The earlier experiment on internal attention and MLP projections is in [surgeon](../002_internal_surgeon/README.md).

## What changes in the weights

For K classes, X contains the last hidden state of each support prompt, Y its one-hot target and L the original K letter logits. The function returns W of shape hidden_size by K. The patient head receives the additive update B @ A, where A is W transposed and the columns of B select the vocabulary rows of the K letters. The rank is at most K. Input embeddings stay frozen, including when the original head shares their storage. The exported patient factors use scale 1 and are specific to this output-only convention. The trained surgeon itself is a standard PEFT attention LoRA.

The primary metric takes the argmax among the allowed letters using float32 readout on frozen bfloat16 hidden states. Since upstream activations stay fixed, caching them makes scoring many programs cheap. A separate check runs the factor addition inside the full model. Native bfloat16 rounding can change close decisions. We also score exact first-token accuracy over the whole vocabulary.

The interpreter parses a small subset of Python. It never executes model text. See [language.py](src/language.py) for operations, shape checks and the bound on RMS support-logit change. Invalid outputs receive a training penalty and count in evaluation with a base fallback. Strict accuracy assigns zero to the entire failed episode.

## Reproduce evaluation

Use the public Halo vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on one B200. Run from the checkout root. Set DATA to the downloaded data directory, ADAPTER to the surgeon adapter directory or Hub ID, and OUT to a new writable directory outside the checkout. The base defaults to the pinned public Gemma snapshot. A local copy can be supplied with --model.

```sh
python self_wsp/experiments/003_output_head_wsp/src/evaluate.py --episodes "$DATA/evaluation.json" --decision "$DATA/decision.json" --adapter "$ADAPTER" --seed 101 --out "$OUT/101" --full --verify
```

Repeat with 202 and 303 and distinct output directories. These seeds select fixed support/query samples. Each invocation scores the original and trained surgeons on the same patient. The full run includes in-context learning, a stronger prompt, support cross-validation and factor verification. Omit --full and --verify for a shorter comparison. Do not reuse a cache after changing artifacts. Each output contains predictions.json, scores.json and report.md. Average the three seed scores equally. The controls are shared across episodes and the support/query samples overlap across seeds. Treat the episode bootstrap as descriptive.

## Reproduce training

Use the public Halo training image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one B200. Set PYTHONPATH to include the checkout root. Use the exact training input accompanying the checkpoint. This includes the rows, required internal split, optimizer settings, seed and provenance. The internal split satisfies the trainer interface and is excluded from optimization. Search and program selection may have seen it. Use the independent development split for model selection.

```sh
export PYTHONPATH="$PWD:$PYTHONPATH"
python self_wsp/experiments/003_output_head_wsp/src/reproduce.py train --input "$DATA/training-input.json" --name surgeon --out "$OUT/train"
```

This writes a Halo YAML recipe, invokes the Halo trainer and exports the PEFT weights under surgeon/adapter. For an experiment explicitly initialized from a previous adapter, also supply --adapter pointing to that checkpoint. Warm-start GRPO uses the team's existing [entry point](../../train_offline_grpo_from_sft.py). The fresh GRPO and SFT runs use stock Halo scripts.

## Regenerate data and programs

The source revisions, file names and original feature metadata are pinned in [sources.json](src/sources.json). To rebuild episodes from the original public datasets, run download.py then episodes.py in a fresh data directory with DuckDB available. The original preparation used DuckDB 2.0.1. Check the resulting file with audit.py episodes.json. It rejects normalized character 5-gram Jaccard overlap of at least 0.75 across classification partitions. This lexical check cannot detect all paraphrases, translations or pretraining exposure. Italian MASSIVE is development only.

Use the same OUT for the following steps, mounting it in both images. Capture in the training image, sample in the vLLM image, and score or search in the training image. The public training input is the authoritative frozen sample because GPU generation can vary.

```sh
R=self_wsp/experiments/003_output_head_wsp/src/reproduce.py
python "$R" capture --episodes "$DATA/training-episodes.json" --out "$OUT"
python "$R" sample --episodes "$DATA/training-episodes.json" --out "$OUT"
python "$R" score --episodes "$DATA/training-episodes.json" --out "$OUT"
python "$R" evolve --episodes "$DATA/training-episodes.json" --out "$OUT"
python "$R" pool --episodes "$DATA/training-episodes.json" --out "$OUT"
```

* **Self** distills the best valid sampled program per training episode. **Direct** uses offline GRPO on sampled groups with reward variation. **Hybrid** also considers fixed analytical recipes. Use select_data.py with scores-untrained.json, a run name, sft or grpo, and untrained. Add --library for Hybrid.
* **Distilled** samples with an explicit training-selected example. Pass --prompted to sample and score. Distill the best measured outputs with the hint removed.
* **Evolved** starts from unprompted Gemma programs and the option to abstain. It mutates syntax trees and scores descendants on the training patient's held-out queries and separate controls. It supervises the surgeon on one winner per episode.
* **Pooled** shares these descendants across training episodes, searches again, and selects targets using both local and cross-source results. See [pool.py](src/pool.py) for the exact weights. A strong fixed-program comparison measures how much of the gain survives without generating new code.
* **Refined** samples again from Evolved and applies offline GRPO to that checkpoint.

The search uses labeled training queries only. No search runs on evaluation queries. The source datasets supply all questions and labels. The generated supervision consists of programs and measured outcomes. Check upstream terms and attribution before redistributing texts, model weights or derived datasets.

## Selected run

We froze **Pooled**, seed 42, before scoring the three final datasets. The [exact YAML](configs/pooled.yaml) records the original container paths. The training wrapper substitutes paths under OUT. It trains on 158 rows for 80 optimizer steps with four accumulated examples per update. The extra **PoolRL** ablation uses offline GRPO on samples from Pooled. Neither GRPO stage is needed to reproduce Pooled.

For the single-checkpoint judging interface, DATA may also be a public Hugging Face dataset ID. Run the same command with CHECKPOINT set to `base` or the surgeon adapter. Use a separate output directory per checkpoint and seed.

```sh
python self_wsp/experiments/003_output_head_wsp/src/judge.py --data "$DATA" --checkpoint "$CHECKPOINT" --seed 101 --out "$OUT/judge-101"
```

The headline is `acc` in scores.json, on a 0 to 1 scale. Average equally over the three seeds. The original surgeon and the bare patient answer different questions experimentally. The former generates an edit without post-training. The latter receives no edit.

To generate a different episode draw, pass --test-seeds to episodes.py and use its episodes.json as --episodes in evaluate.py. A new draw can reuse items from the finite source pools. For genuinely new texts, supply disjoint support and query rows in the same schema. Full comparisons expect both presentations for each source, seed and episode index. Keep labels aligned to the local letter order. Never pass query answers to the surgeon.

For a serving diagnostic, run serving.py with --model pointing at the downloaded snapshot, --out pointing at the paired seed-101 evaluation directory, --episodes pointing at evaluation.json and --policy pooled. It measures warm single-request first-token forwards with and without prefix reuse. Setup and adapter creation are excluded.

For CPU checks inside the training image, run `cd self_wsp/experiments/003_output_head_wsp/src && python -m unittest -v test_game`.

## Aggregate a fresh paired run

After the three full evaluations above, run the following from the checkout root. It checks the paired episode IDs and produces the detailed tables and prediction file. Verification receipts stay in the individual seed directories.

```sh
python self_wsp/experiments/003_output_head_wsp/src/aggregate.py --root "$OUT" --decision "$DATA/decision.json"
```

The historical freeze.py and combine.py scripts consume the original campaign layout, including development predictions and per-job JSON envelopes. They document selection and the original report. Use the frozen decision distributed with the data when reproducing the result. Re-selecting a checkpoint after viewing test data would invalidate the comparison.

For the exploratory controls added after test inspection, run the following on CPU in the training image after aggregation. It uses the three existing feature caches. The common program is selected by frequency in the observed test outputs. The weight donor cycles within presentation and class count. The shuffled-label control holds the program fixed. These checks never feed back into checkpoint selection.

```sh
python self_wsp/experiments/003_output_head_wsp/src/diagnose.py --root "$OUT" --episodes "$DATA/evaluation.json"
```

If regenerating source data, verify download.py printed no failures and compare the episodes hash with protocol.md. The code paths prefixed by code/ in the original protocol correspond to src/.

## Artifact availability

This branch includes source, aggregate evidence and a [run inventory](configs/runs.json). The exact training bundle and adapters are still private. Ask the team for the bundle to replay the original checkpoint. To rebuild independently, follow the data and program generation steps above, train on the resulting pooled-input.json and use [publish_data.py](src/publish_data.py) to package the episodes. Supply [the frozen selection](configs/decision.json) as --decision. Its hashes refer to the original pre-reorganization files. The original protocol uses the historical code/ prefix for files now under src/. GPU sampling and retraining may vary.

For a complete paired evaluation with a prepared local bundle, run the following from the checkout root in the evaluation image. Use a fresh output directory.

```sh
bash self_wsp/experiments/003_output_head_wsp/reproduce.sh "$DATA" "$ADAPTER" "$OUT"
```
