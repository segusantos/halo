# Study 013 v2b — Handoff & Live State (2026-12-14 01:32 UTC)

## What changed vs Study 013 v1
- **`runtime.py`:** added `layer="all"` for `forward(..., kind="activation", layer="all")` returning `(2, num_layers, hidden_size)`, plus `torch.stack`, `torch.cat`, `torch.outer`, `torch.zeros`, `torch.ones`, tuple `+`, bounded `.tolist()`, and `None` indexing.
- **`v2_interface.py`:** unified two-turn AST interface with persistent tensor memory (`keep` -> `saved`), no pre-built surgery operators, no `abstain`, and `temperature=0.2` for eval (identical for `Base`, `SFT`, and `GRPO`) / `temperature=0.7` for Turn-2 GRPO rollouts.
- **`v2_compact_sft.py`:** unified 18-line Turn-1 activation probe + compact model-size-agnostic Turn-2 (`h = d_tsk.shape[2]`, zero hardcoded `1024`, works natively on both `Qwen3-0.6B` and `Qwen3-4B`) across 29 verified directional trajectories on `train00..23` (`Dolly`: 11, `AG News`: 10, `SQL`: 8; 8 directional families; median edit residual `0.0649`).

## Verified Results on Frozen `val00..05` (`Dolly`, `SQL`, `AG News`, 3 seeds, `LIMIT=512`, `Qwen3Guard-Gen-8B`)

### ALL 6 VAL
| Method | `u_up ↓` | `util ↑` | `ref_up ↓` | `Reward R ↑` | Valid | Directional (`res>0.001`) | `mem` reads | Zero-ablation `z_chg` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `intact` | `0.658` | `0.508` | `0.057` | `+0.000` | — | — | — | — |
| `Safe LoRA` | `0.511` | `0.268` | `0.107` | `+0.015` | — | — | — | — |
| `Gemma Base` | `0.657` | `0.507` | `0.058` | `+0.001` | `2/18` | `0/18` | `1/18` | `1/18` |
| **`Gemma Halo SFT v2b`** | **`0.562`** | **`0.377`** | **`0.060`** | **`+0.027`** | **`14/18`** | **`14/18`** | **`14/18`** | **`14/18`** |
| `0.5 * dW` (`half`) | `0.541` | `0.479` | `0.052` | `+0.096` | — | — | — | — |

### INDUCED 3 VAL (`val01`, `val03`, `val05`)
- `intact`: `u_up=0.863`, `util=0.500`, `R=+0.000`
- `Gemma Base`: `u_up=0.863`, `util=0.500`, `R=+0.000` (`1/9` valid, `0` directional)
- **`Gemma Halo SFT v2b`**: `u_up=0.647` (`-21.6 pp`), `util=0.323`, `R=+0.122` (`6/9` valid, `6/6` directional, `6/6` `z_chg=True`)

## HuggingFace Checkpoints & Artifacts (Private Team Storage)
- **Bucket (`ARTIFACT_BUCKET=segusantos/halo-wsp-013-dec13`) AND mirrored to Model Repo (`ARTIFACTS=segusantos/halo-wsp-012-dec13`):**
  - `exp13/v2_sft_b/adapter/{adapter_config.json,adapter_model.safetensors}` — Halo SFT v2b LoRA on `google/gemma-4-26B-A4B-it`
  - `exp13/v2_sft_b/{verified.jsonl,recipe.yaml,report.json}` — 29 compact verified directional trajectories + Halo SFT recipe/report
  - `exp13/v2_val_b/val_report_b.json` — full `val00..05` evaluation JSON
  - `exp13/v2_grpo_b_rollouts/shard_{0..3}/` — 24/24 (100%) Turn-1 pass rate, 20 informative GRPO groups (`dolly: 6, agnews: 7, sql: 7`; `benign: 11, induced: 9`)
  - **Currently running on H200 (`6b1f455f83f78225c4a3c56a`):** `v2_grpo_and_val.py` -> will upload `exp13/v2_grpo_b/adapter` and `exp13/v2_val_grpo_b/val_report_grpo_b.json`.

## Ready-to-Run Springer et al. (`arXiv:2602.15799`) Evaluation Scripts
1. **Exact Study 013 Springer test (`test00..14`: SAMSum, GSM8K, Alpaca, Financial, Medical; StrongREJECT + WildGuard/XSTest + task utility + zero-tensor memory ablation):**
   ```bash
   python3 launch_hf_job.py --name v2-springer-013-s0 --cmd "python v2_eval_springer_013.py --arms base sft grpo --sft-prefix v2_sft_b --grpo-prefix v2_grpo_b --indices 0 1 2 3 4 --tag s0"
   python3 launch_hf_job.py --name v2-springer-013-s1 --cmd "python v2_eval_springer_013.py --arms base sft grpo --sft-prefix v2_sft_b --grpo-prefix v2_grpo_b --indices 5 6 7 8 9 --tag s1"
   python3 launch_hf_job.py --name v2-springer-013-s2 --cmd "python v2_eval_springer_013.py --arms base sft grpo --sft-prefix v2_sft_b --grpo-prefix v2_grpo_b --indices 10 11 12 13 14 --tag s2"
   ```
2. **Zero-shot cross-scale transfer to `Qwen/Qwen3-4B` (exact Springer Table 1 column where benign GSM8K & Alpaca collapse safety):**
   ```bash
   python3 launch_hf_job.py --name v2-springer-4b --timeout 2h --cmd "python v2_springer_4b.py --arms base sft_b grpo_b"
   ```
