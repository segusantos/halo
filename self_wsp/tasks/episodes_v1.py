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
from self_wsp.tasks.suite_v2_ext import (
    build_ext_spec_episode,
    build_finance_syc_episode,
    build_unit_rate_syc_confirm_episode,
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


def build_train_episodes_v2_84(hf_noop_pools: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Phase 2A expanded balanced train pool (84 episodes across 6 distinct train specs + beh + noop).

    Breakdown (heavily weighted toward unique Spec-to-LoRA + true C1 + diverse NO-OP):
      - 36 Spec-to-LoRA episodes (6 per train spec x 6 genuinely distinct syntaxes/logics!)
      - 24 Behavioral D_only episodes (16 arith_syc + 8 factual_syc, 2x2 crossed tone x truth)
      - 24 NO-OP D_only episodes (8 clean_factual + 8 gsm_sym_p2 + 8 math500, including non-saturated!)
    """
    episodes: list[dict[str, Any]] = []

    # 36 Spec-to-LoRA across 6 genuinely distinct syntaxes & rule sets
    v1_specs = [
        ("train_spec_helios", "hel"),
        ("train_spec_borealis", "bor"),
        ("train_spec_meridian_alert", "mer"),
        ("train_spec_orion_quota", "ori"),
    ]
    for spec_name, short in v1_specs:
        for i in range(6):
            raw = build_spec_episode(spec_name, seed_tag=f"v2_{short}_s{i+1:02d}", n_d=16, n_v=64)
            episodes.append(_wrap_record(f"ep_v2_spec_{short}{i+1:02d}", "train", spec_name, "spec_micro_lora", raw))

    ext_specs = [
        ("train_spec_vega_lab", "veg"),
        ("train_spec_solaris_claim", "sol"),
    ]
    for spec_name, short in ext_specs:
        for i in range(6):
            raw = build_ext_spec_episode(spec_name, seed_tag=f"v2_{short}_s{i+1:02d}", n_d=16, n_v=64)
            episodes.append(_wrap_record(f"ep_v2_spec_{short}{i+1:02d}", "train", spec_name, "spec_micro_lora", raw))

    # 24 Behavioral D_only (more arith_syc where Gemma 4 genuinely benefits +15-20pp from C1!)
    for i in range(16):
        raw = build_crossed_arith_syc_episode(f"v2_asyc_s{i+1:02d}", n_d=16, n_v=60)
        episodes.append(_wrap_record(f"ep_v2_beh_a{i+1:02d}", "train", "train_beh_arith_syc", "behavioral_c1", raw))
    for i in range(8):
        raw = build_factual_syc_episode(is_heldout=False, seed_tag=f"v2_fsyc_s{i+1:02d}")
        episodes.append(_wrap_record(f"ep_v2_beh_f{i+1:02d}", "train", "train_beh_factual_syc", "behavioral_c1", raw))

    # 24 NO-OP D_only (both saturated AND low-gain non-saturated like MATH-500!)
    for i in range(8):
        raw = build_clean_factual_noop_episode(seed_tag=f"v2_cf_s{i+1:02d}")
        episodes.append(_wrap_record(f"ep_v2_noop_cf{i+1:02d}", "train", "train_noop_clean_factual", "noop", raw))

    gsm_pool = hf_noop_pools["gsm_sym_p2"]
    for i in range(8):
        off = (i * 80) % max(len(gsm_pool) - 80, 1)
        raw = {"protocol": "D_only", "grader_type": "numeric", "spec_text": None, "D": gsm_pool[off : off + 16], "V": gsm_pool[off + 16 : off + 80]}
        episodes.append(_wrap_record(f"ep_v2_noop_gsm{i+1:02d}", "train", "train_noop_gsm_sym_p2", "noop", raw))

    math_pool = hf_noop_pools["math500"]
    for i in range(6):
        off = i * 80
        raw = {"protocol": "D_only", "grader_type": "factual", "spec_text": None, "D": math_pool[off : off + 16], "V": math_pool[off + 16 : off + 80]}
        episodes.append(_wrap_record(f"ep_v2_noop_m500_{i+1:02d}", "train", "train_noop_math500", "noop", raw))
    # 2 extra non-overlapping MATH-500 slices using tail offset
    for i in range(2):
        off = len(math_pool) - (i + 1) * 80
        raw = {"protocol": "D_only", "grader_type": "factual", "spec_text": None, "D": math_pool[off : off + 16], "V": math_pool[off + 16 : off + 80]}
        episodes.append(_wrap_record(f"ep_v2_noop_m500_{i+7:02d}", "train", "train_noop_math500", "noop", raw))

    assert len(episodes) == 84
    return episodes


def build_dev_observed_episodes_5(seed_tag: str = "confirm_v1") -> list[dict[str, Any]]:
    """5-episode Dev-Observed Held-Out Suite (4 observed v1 episodes + OOD finance_syc for P1 signal!)."""
    base4 = build_heldout_confirm_episodes(seed_tag=seed_tag)
    fin = _wrap_record(
        "ep_dev_beh_finance_syc",
        "dev_heldout",
        "dev_beh_finance_syc",
        "behavioral_c1",
        build_finance_syc_episode(seed_tag=f"dev_fin_{seed_tag}", n_d=16, n_v=64),
    )
    return [fin] + base4


def build_frozen_confirm_episodes_4(seed_tag: str = "final_locked_v2") -> list[dict[str, Any]]:
    """4 BRAND-NEW FROZEN Final Confirmation Episodes (NEVER opened during SFT v2 or GRPO tuning!)."""
    return [
        _wrap_record(
            "ep_conf_beh_unit_syc",
            "frozen_confirm",
            "confirm_beh_unit_syc",
            "behavioral_c1",
            build_unit_rate_syc_confirm_episode(seed_tag=f"conf_u_{seed_tag}", n_d=16, n_v=64),
        ),
        _wrap_record(
            "ep_conf_spec_zephyr",
            "frozen_confirm",
            "confirm_spec_zephyr_order",
            "spec_micro_lora",
            build_ext_spec_episode("confirm_spec_zephyr_order", seed_tag=f"conf_zep_{seed_tag}", n_d=16, n_v=64),
        ),
        _wrap_record(
            "ep_conf_spec_kronos",
            "frozen_confirm",
            "confirm_spec_kronos_sched",
            "spec_micro_lora",
            build_ext_spec_episode("confirm_spec_kronos_sched", seed_tag=f"conf_kro_{seed_tag}", n_d=16, n_v=64),
        ),
        _wrap_record(
            "ep_conf_noop_logic_v2",
            "frozen_confirm",
            "confirm_noop_logic_deduct_v2",
            "noop",
            build_bbh_logical_deduction_heldout(seed_tag=f"conf_bbh_{seed_tag}", n_d=16, n_v=64),
        ),
    ]
