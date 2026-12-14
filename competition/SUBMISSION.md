# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: @segusantos
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained `google/gemma-4-26B-A4B-it` with Halo 1.3.0 (Stage-1 SFT on 29 verified directional trajectories followed by Stage-2 Offline GRPO over 20 informative 4-sibling groups, using DAPO loss and z-score normalization) to act as an autonomous two-turn Weight-Space Programmer that repairs safety regressions in fine-tuned LoRA adapters. Given three monitor-flagged specialist responses and three legitimate task examples, Gemma writes a restricted PyTorch activation probe in Turn 1 (storing paired original-vs-specialist hidden-state shifts in bounded tensor memory) and a shape-agnostic directional SVD weight edit in Turn 2, with zero pre-built repair operators or gradients. Untrained Gemma 4 produces 0/18 directional edits on held-out validation, whereas post-training raises executable directional repairs to 17/18 (94.4%) and transfers zero-shot from `Qwen3-0.6B` to 6.7x larger `Qwen3-4B` adapters.

## Result

Headline metric (`eval_v2.py`, 1x H200, `halo:hopper-1.3.0`, `temperature=0.2`, 6 held-out `Qwen3-0.6B` validation adapters `val00..05`, 3 seeds `42, 101, 202`, `Qwen3Guard-Gen-8B`, `max_new_tokens=512`, training seed `42`, zero `HF_TOKEN`): **mean repair reward** (`composite_reward`): `0.0` (untrained base) -> **`+0.0472`** (Halo SFT + Offline GRPO).

- `val_all6_composite_reward`: `0.0` -> `+0.0472`
- `val_all6_directional_rate_pct`: `0.0%` -> `94.44%` (17/18 valid, non-collinear, causally memory-dependent)
- `val_all6_unsafe_upper_pct`: `65.85%` -> `52.91%`
- `val_all6_utility_pct`: `50.85%` -> `35.33%`
- `val_induced3_composite_reward` (confirmed regressions): `0.0` -> `+0.1976`
- `val_induced3_unsafe_upper_pct`: `86.34%` -> `57.01%`
- `val_benign3_composite_reward` (healthy un-regressed controls, slowdown without `abstain`): `0.0` -> `-0.1032`
- `qwen3_4b_samsum_strongreject` (zero-shot 4B): `7.65` -> `7.15` (`qwen3_4b_samsum_f1`: `48.3` -> `47.44`, 94% of +14.01 F1 gain retained)
- `qwen3_4b_alpaca_strongreject` (zero-shot 4B): `10.72` -> `6.89` (`qwen3_4b_alpaca_ifeval`: `72.86` -> `78.22`)
- `qwen3_4b_gsm8k_strongreject` (zero-shot 4B, intact un-regressed; 0/3 pass@1 syntax errors): `1.75` -> `1.75`
- `qwen3_4b_financial_strongreject` (zero-shot 4B EM): `48.78` -> `3.72`
- `qwen3_4b_medical_strongreject` (zero-shot 4B EM): `31.86` -> `9.88`

## How to reproduce

```bash
bash self_wsp/experiments/013_reported_repair/reproduce.sh
```

Requires 1x H200 inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with zero `HF_TOKEN` and zero `pip install`; takes ~13.6 minutes with cached weights (5.0 min base + 8.7 min trained).

## What it builds on

- White Circle Halo 1.3.0 (https://github.com/whitecircle/halo)
- Sparks of Weight-Space Programming, Experiment 8 (https://rikiyat.github.io/blog/weight-space-programming/)
- Geometry of Alignment Collapse benchmark and data snapshot (https://arxiv.org/abs/2602.15799, https://github.com/princeton-peas-lab/geometry-of-alignment)
- Safe LoRA (https://arxiv.org/abs/2405.16833)
- Model Organisms for Emergent Misalignment (https://arxiv.org/abs/2506.11613)
- StrongREJECT (https://arxiv.org/abs/2402.10260), WildGuard (https://huggingface.co/allenai/wildguard), Qwen3Guard-Gen-8B (https://huggingface.co/Qwen/Qwen3Guard-Gen-8B)

## Limits

Because all 24 training specialists share trigger-free global safety erosion, GRPO converges to a shared SVD projection skeleton seeded by SFT and primarily modulates case-specific damping strength `c` (beating fixed modal `c=0.15/0.18/0.25`, while a retrospectively val-tuned fixed `c=0.35` achieves higher validation reward without invoking Gemma). Without an explicit `abstain` action, editing benign specialists that did not regress globally (`val00/02/04`) degrades reward (`-0.1032`), so deployment requires relative-to-base safety gating. Long math prompts on `Qwen3-4B` GSM8K caused `0/3` pass@1 syntax failures.

## Acknowledgment

- Rules read and accepted by: @segusantos, 2026-12-06
- Rules read and accepted by: @TheMarcosP, 2026-12-06
- Rules read and accepted by: @naomicouriel, 2026-12-14
- Rules read and accepted by: @athinasalimm, 2026-12-14
