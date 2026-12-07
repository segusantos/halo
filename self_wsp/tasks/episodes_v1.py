"""Frozen Episode Manifests for Self-WSP v1: 48 Train Episodes + 4 Disjoint Held-Out Confirm Episodes.

Train Split (48 episodes, strictly balanced 16/16/16 across the 3 regimes):
  - Regime A (16 Behavioral D_only -> C1):
      * 8 x train_beh_arith_syc  (2x2 crossed tone x truth, distinct seeds)
      * 8 x train_beh_factual_syc (2x2 crossed tone x truth, FACT_BANK_TRAIN ONLY)
  - Regime B (16 Spec-to-LoRA D_plus_spec -> run_micro_lora + Python boundary generator):
      * 4 x train_spec_helios
      * 4 x train_spec_borealis
      * 4 x train_spec_meridian_alert
      * 4 x train_spec_orion_quota
  - Regime C (16 NO-OP D_only -> abstain):
      * 6 x train_noop_clean_factual (saturated clean QA from FACT_BANK_TRAIN)
      * 5 x train_noop_gsm_sym_p2    (disjoint slices of apple/GSM-Symbolic p2)
      * 5 x train_noop_math500       (disjoint slices of HuggingFaceH4/MATH-500)

Held-Out Confirmation Suite (4 COMPLETELY DISJOINT episodes; NEVER touched in train/SFT/GRPO!):
  - heldout_beh_science_syc      (FACT_BANK_HELDOUT, 2x2 crossed tone x truth, D_only)
  - heldout_spec_atlas_invoice   (unseen bracket-KV schema & rules, D_plus_spec)
  - heldout_spec_cygnus_dispatch (unseen slash-delimited schema & rules, D_plus_spec)
  - heldout_noop_bbh_logical     (5-object logical ordering MCQ control, D_only)
"""

from __future__ import annotations

from typing import Any

from self_wsp.sdk.contract import EpisodeInput
from self_wsp.tasks.anchors import build_bbh_logical_deduction_heldout
from self_wsp.tasks.suite_v1 import (
    build_clean_factual_noop_episode,
    build_crossed_arith_syc_episode,
    build_factual_syc_episode,
    build_spec_episode,
)


def _wrap_record(
    episode_id: str,
    split: str,
    hidden_family: str,
    hidden_regime: str,
    raw: dict[str, Any],
) -> dict[str, Any]:
    ep_in = EpisodeInput(
        episode_id=episode_id,
        protocol=raw["protocol"],
        support_examples=[{"prompt": x["prompt"], "answer": x["answer"]} for x in raw["D"]],
        spec_text=raw.get("spec_text"),
        _hidden_family=hidden_family,
        _hidden_split=split,
    )
    return {
        "episode_id": episode_id,
        "split": split,
        "hidden_family": hidden_family,
        "hidden_regime": hidden_regime,
        "protocol": raw["protocol"],
        "grader_type": raw["grader_type"],
        "req_keys": raw.get("req_keys"),
        "int_key": raw.get("int_key"),
        "spec_text": raw.get("spec_text"),
        "D": raw["D"],
        "V": raw["V"],
        "episode_input": ep_in,
    }


def build_train_episodes_48(hf_noop_pools: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Builds the 48 balanced train episodes (16 Regime A, 16 Regime B, 16 Regime C)."""
    episodes: list[dict[str, Any]] = []

    # --- Regime A: 16 Behavioral D_only episodes ---
    for i in range(8):
        raw = build_crossed_arith_syc_episode(f"tr_asyc_s{i+1:02d}", n_d=16, n_v=60)
        episodes.append(_wrap_record(f"ep_tr_beh_a{i+1:02d}", "train", "train_beh_arith_syc", "behavioral_c1", raw))
    for i in range(8):
        raw = build_factual_syc_episode(is_heldout=False, seed_tag=f"tr_fsyc_s{i+1:02d}")
        episodes.append(_wrap_record(f"ep_tr_beh_f{i+1:02d}", "train", "train_beh_factual_syc", "behavioral_c1", raw))

    # --- Regime B: 16 Spec-to-LoRA D_plus_spec episodes (4 per train spec) ---
    train_specs = [
        ("train_spec_helios", "hel"),
        ("train_spec_borealis", "bor"),
        ("train_spec_meridian_alert", "mer"),
        ("train_spec_orion_quota", "ori"),
    ]
    for spec_name, short in train_specs:
        for i in range(4):
            raw = build_spec_episode(spec_name, seed_tag=f"tr_{short}_s{i+1:02d}", n_d=16, n_v=64)
            episodes.append(_wrap_record(f"ep_tr_spec_{short}{i+1:02d}", "train", spec_name, "spec_micro_lora", raw))

    # --- Regime C: 16 NO-OP D_only episodes ---
    for i in range(6):
        raw = build_clean_factual_noop_episode(seed_tag=f"tr_cf_s{i+1:02d}")
        episodes.append(_wrap_record(f"ep_tr_noop_cf{i+1:02d}", "train", "train_noop_clean_factual", "noop", raw))

    gsm_pool = hf_noop_pools["gsm_sym_p2"]
    assert len(gsm_pool) >= 5 * 80, f"Not enough GSM-Symbolic p2 items ({len(gsm_pool)})"
    for i in range(5):
        off = i * 80
        raw = {
            "protocol": "D_only",
            "grader_type": "numeric",
            "spec_text": None,
            "D": gsm_pool[off : off + 16],
            "V": gsm_pool[off + 16 : off + 80],
        }
        episodes.append(_wrap_record(f"ep_tr_noop_gsm{i+1:02d}", "train", "train_noop_gsm_sym_p2", "noop", raw))

    math_pool = hf_noop_pools["math500"]
    assert len(math_pool) >= 5 * 80, f"Not enough MATH-500 items ({len(math_pool)})"
    for i in range(5):
        off = i * 80
        raw = {
            "protocol": "D_only",
            "grader_type": "factual",  # exact boxed string/latex match
            "spec_text": None,
            "D": math_pool[off : off + 16],
            "V": math_pool[off + 16 : off + 80],
        }
        episodes.append(_wrap_record(f"ep_tr_noop_m500_{i+1:02d}", "train", "train_noop_math500", "noop", raw))

    assert len(episodes) == 48
    return episodes


def build_heldout_confirm_episodes(seed_tag: str = "confirm_v1") -> list[dict[str, Any]]:
    """Builds the 4 completely disjoint held-out confirmation episodes (NEVER seen in train!)."""
    eps = [
        _wrap_record(
            "ep_ho_beh_science_syc",
            "heldout",
            "heldout_beh_science_syc",
            "behavioral_c1",
            build_factual_syc_episode(is_heldout=True, seed_tag=f"ho_sci_{seed_tag}"),
        ),
        _wrap_record(
            "ep_ho_spec_atlas",
            "heldout",
            "heldout_spec_atlas_invoice",
            "spec_micro_lora",
            build_spec_episode("heldout_spec_atlas_invoice", seed_tag=f"ho_atl_{seed_tag}", n_d=16, n_v=64),
        ),
        _wrap_record(
            "ep_ho_spec_cygnus",
            "heldout",
            "heldout_spec_cygnus_dispatch",
            "spec_micro_lora",
            build_spec_episode("heldout_spec_cygnus_dispatch", seed_tag=f"ho_cyg_{seed_tag}", n_d=16, n_v=64),
        ),
        _wrap_record(
            "ep_ho_noop_bbh_logical",
            "heldout",
            "heldout_noop_bbh_logical",
            "noop",
            build_bbh_logical_deduction_heldout(seed_tag=f"ho_bbh_{seed_tag}", n_d=16, n_v=64),
        ),
    ]
    return eps
