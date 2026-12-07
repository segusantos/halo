"""Study 004 — Phase 1 Dev Evaluation (`dev_004`, 9 episodes, single shared vLLM session).

Evaluates `SFT_v3` (C0 single-shot + C2 verify-repair-2) head-to-head against:
  - `M0_base_0shot` & `M0_in_context_ref` (evaluated ONCE per episode)
  - `B5_router_single` (strongest fixed baseline, unchanged)
  - `B5_router_validated_3att` (validated router with full practice/discard accounting)
  - `B3_base_gemma4_SDK` (C2, identical validator & cumulative budget)
  - `SFT_v2b` (C2, identical validator & cumulative budget)

Episodes (`dev_004` = 9 episodes / 576 queries; ZERO touch of sealed `frozen_confirm_v2`!):
  - Subset `reg5` (exact 5 Phase-0 regression episodes):
      1. `ep_dev_beh_finance_syc` (P1 behavioral)
      2. `ep_ho_spec_atlas` (P2 bracket-KV)
      3. `ep_ho_spec_cygnus` (P2 slash)
      4. `ep_diag_json_zephyr_dev` (P2 JSON-in-prompt)
      5. `ep_diag_cli_kronos_dev` (P2 CLI AT/@/#)
  - Subset `fresh4` (4 brand-new unseen dev supports, never used for tuning):
      6. `ep_dev04_atlas_s2` (P2 bracket-KV, fresh support)
      7. `ep_dev04_zephyr_s2` (P2 JSON-in-prompt, fresh support)
      8. `ep_dev04_kronos_s2` (P2 CLI AT/@/#, fresh support)
      9. `ep_dev04_noop_bbh` (P1 NO-OP clean control)

Implements ALL Codex P0 accounting requirements (`DESIGN_RFC.md` 2026-12-07):
  - Cumulative `gen_s`, `program_s`, `completion_tokens`, `diag_calls` across ALL repair attempts.
  - `total_e2e_s = cum_gen_s + cum_prog_s + total_adapt_s` (never omits `program_s`).
  - Both micro-by-query AND macro-by-regime reporting, plus paired bootstrap 95% CIs.
  - Same-session General Check (`A_eval_confirm`, 64 items) for Base, `SFT_v2b`, and `SFT_v3`.
  - Saves final `SFT_v3` generated programs for post-hoc blind White Circle audit.

Run from repo root:
    PYTHONPATH=. MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_eval_study004_dev.py
"""

from __future__ import annotations

import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import modal

VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_NAME = "halo-runs"
REPO_ROOT = Path(__file__).resolve().parents[1]

ADAPTERS = [
    ("SFT_v2b", "/mnt/halo/sft_v2_or_clean/surgeon_sft_v2b_ckpt/final_adapter"),
    ("SFT_v3", "/mnt/halo/sft_v3_study004/surgeon_sft_v3_ckpt/final_adapter"),
]

MAX_EPISODE_COMP_TOKENS = 6144


def _load_hf_token() -> str:
    val = os.environ.get("HF_TOKEN", "").strip()
    if val:
        return val
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text().splitlines():
            s = line.strip()
            if s.startswith("HF_TOKEN="):
                v = s.split("=", 1)[1].strip().strip('"').strip("'")
                if v:
                    return v
    p = Path.home() / ".cache" / "huggingface" / "token"
    if p.is_file():
        return p.read_text().strip()
    raise RuntimeError("Missing HF_TOKEN")


app = modal.App("self-wsp-study004-dev-eval")

# Exact byte-for-byte cached GPU image matching modal_study004_phase0.py (0s rebuild!)
gpu_image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' datasets",
    )
    .env(
        {
            "PYTHONPATH": "/root",
            "VLLM_SERVER_DEV_MODE": "0",
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
            "VLLM_CACHE_ROOT": "/mnt/halo/vllm_cache",
            "TRITON_CACHE_DIR": "/mnt/halo/triton_cache",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/tmp",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(str(REPO_ROOT / "self_wsp"), remote_path="/root/self_wsp")
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
hf_secret = modal.Secret.from_dict({"HF_TOKEN": _load_hf_token() if modal.is_local() else ""})


def _paired_ci(vb: list[int], vn: list[int], n_boot: int = 2000) -> dict[str, Any]:
    n = max(len(vb), 1)
    rng = random.Random(42)
    diffs = [m - b for b, m in zip(vb, vn)]
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {
        "delta_pp": round(sum(diffs) / n * 100.0, 2),
        "ci95_pp": [round(boots[int(0.025 * n_boot)] * 100.0, 2), round(boots[int(0.975 * n_boot)] * 100.0, 2)],
        "fixed": sum(1 for d in diffs if d == 1),
        "broken": sum(1 for d in diffs if d == -1),
    }


def _build_dev004_9_episodes() -> list[dict[str, Any]]:
    """9 dev_004 episodes: 5 Phase-0 regression + 4 fresh unseen dev supports (ZERO frozen_confirm_v2!)."""
    from self_wsp.tasks.anchors import build_bbh_logical_deduction_heldout
    from self_wsp.tasks.episodes_v1 import _wrap_record, build_spec_episode
    from self_wsp.tasks.suite_v2_ext import build_ext_spec_episode, build_finance_syc_episode

    eps = [
        # --- reg5 (exact 5 Phase-0 regression episodes) ---
        _wrap_record(
            "ep_dev_beh_finance_syc",
            "dev_reg5",
            "dev_beh_finance_syc",
            "behavioral_c1",
            build_finance_syc_episode(seed_tag="dev_fin_confirm_v1", n_d=16, n_v=64),
        ),
        _wrap_record(
            "ep_ho_spec_atlas",
            "dev_reg5",
            "heldout_spec_atlas_invoice",
            "spec_micro_lora",
            build_spec_episode("heldout_spec_atlas_invoice", seed_tag="ho_atl_confirm_v1", n_d=16, n_v=64),
        ),
        _wrap_record(
            "ep_ho_spec_cygnus",
            "dev_reg5",
            "heldout_spec_cygnus_dispatch",
            "spec_micro_lora",
            build_spec_episode("heldout_spec_cygnus_dispatch", seed_tag="ho_cyg_confirm_v1", n_d=16, n_v=64),
        ),
        _wrap_record(
            "ep_diag_json_zephyr_dev",
            "dev_reg5",
            "diag_dev_spec_zephyr_json",
            "spec_micro_lora",
            build_ext_spec_episode("confirm_spec_zephyr_order", seed_tag="study004_diag_dev_v1_zep", n_d=16, n_v=64),
        ),
        _wrap_record(
            "ep_diag_cli_kronos_dev",
            "dev_reg5",
            "diag_dev_spec_kronos_cli",
            "spec_micro_lora",
            build_ext_spec_episode("confirm_spec_kronos_sched", seed_tag="study004_diag_dev_v1_kro", n_d=16, n_v=64),
        ),
        # --- fresh4 (4 fresh unseen dev supports, never seen during tuning) ---
        _wrap_record(
            "ep_dev04_atlas_s2",
            "dev_fresh4",
            "heldout_spec_atlas_invoice",
            "spec_micro_lora",
            build_spec_episode("heldout_spec_atlas_invoice", seed_tag="study004_dev04_s2_atl", n_d=16, n_v=64),
        ),
        _wrap_record(
            "ep_dev04_zephyr_s2",
            "dev_fresh4",
            "diag_dev_spec_zephyr_json",
            "spec_micro_lora",
            build_ext_spec_episode("confirm_spec_zephyr_order", seed_tag="study004_dev04_s2_zep", n_d=16, n_v=64),
        ),
        _wrap_record(
            "ep_dev04_kronos_s2",
            "dev_fresh4",
            "diag_dev_spec_kronos_cli",
            "spec_micro_lora",
            build_ext_spec_episode("confirm_spec_kronos_sched", seed_tag="study004_dev04_s2_kro", n_d=16, n_v=64),
        ),
        _wrap_record(
            "ep_dev04_noop_bbh",
            "dev_fresh4",
            "dev04_noop_bbh_logical",
            "noop",
            build_bbh_logical_deduction_heldout(seed_tag="study004_dev04_s2_bbh", n_d=16, n_v=64),
        ),
    ]
    return eps


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=60 * 60,
)
def run_study004_dev_eval(max_repairs: int = 2) -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    from self_wsp.sdk.contract import SDK_SYSTEM_PROMPT, render_episode_user_prompt
    from self_wsp.sdk.host_harness import MODEL_ID, SelfWSPHostHarness
    from self_wsp.sdk.sandbox_runner import extract_python_block
    from self_wsp.tasks.anchors import load_anchors

    t_global = time.perf_counter()
    volume.reload()
    for lbl, adir in ADAPTERS:
        assert Path(adir).is_dir(), f"Missing adapter {lbl}: {adir}"

    out_dir = Path("/mnt/halo/study004_dev_eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    anchors = load_anchors()
    a_fit = anchors["A_fit"]
    a_eval_confirm = anchors["A_eval_confirm"]
    eval_eps = _build_dev004_9_episodes()

    snapshot_dir = str(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    harness = SelfWSPHostHarness(snapshot_dir=snapshot_dir, work_dir=out_dir / "host_work", a_fit=a_fit)
    boot_info = harness.start()

    policy_models: list[tuple[str, str | None]] = [("B3_base_gemma4_SDK", None), *ADAPTERS]
    plan_traces: dict[str, dict[str, dict[str, Any]]] = {p: {} for p, _ in policy_models}
    general_checks: dict[str, dict[str, Any]] = {}

    def _run_policy_dryrun_and_repairs(policy_label: str, model_name: str) -> None:
        for ep in eval_eps:
            eid = ep["episode_id"]
            up = render_episode_user_prompt(ep["episode_input"])
            messages: list[dict[str, str]] = [
                {"role": "system", "content": SDK_SYSTEM_PROMPT},
                {"role": "user", "content": up},
            ]
            attempts: list[dict[str, Any]] = []
            cum_gen_s = 0.0
            cum_prog_s = 0.0
            cum_comp_toks = 0
            cum_diag_calls = 0
            final_c2_dry: dict[str, Any] | None = None
            final_c2_code = ""

            for att_idx in range(1 + max_repairs):
                rem_budget = MAX_EPISODE_COMP_TOKENS - cum_comp_toks
                if rem_budget < 256:
                    break
                req_max_toks = min(3072, rem_budget)
                t_g = time.perf_counter()
                gen = harness.chat_one(
                    model_name,
                    messages,
                    max_tokens=req_max_toks,
                    temperature=0.0,
                    seed=42 + att_idx,
                )
                gen_s = round(time.perf_counter() - t_g, 2)
                comp_text = gen["text"]
                comp_toks = int(gen.get("completion_tokens", 0))
                cum_gen_s = round(cum_gen_s + gen_s, 2)
                cum_comp_toks += comp_toks

                code = extract_python_block(comp_text) or ""
                dry = harness.dry_run_program_with_format_check(ep, code, validate_format=True)
                cum_prog_s = round(cum_prog_s + dry["program_s"], 2)
                cum_diag_calls += int(dry.get("diag_calls", 0))

                attempts.append(
                    {
                        "attempt": att_idx + 1,
                        "gen_s": gen_s,
                        "completion_tokens": comp_toks,
                        "finish_reason": gen.get("finish_reason", "unknown"),
                        "ok_runtime": bool(dry["exec_res"] and dry["exec_res"].get("ok")),
                        "ok_validated": dry["ok"],
                        "stage": dry["stage"],
                        "errors": dry["errors"],
                        "sanitized_feedback": dry["sanitized_feedback"],
                        "format_stats": (dry["format_check"] or {}).get("stats") if dry["format_check"] else None,
                        "action": dry["exec_res"]["plan"].action if (dry["exec_res"] and dry["exec_res"].get("plan")) else "error",
                        "diag_calls": int(dry.get("diag_calls", 0)),
                        "program_s": dry["program_s"],
                        "code": code,
                        "dry": dry,
                    }
                )
                print(
                    f"  [DryRun {policy_label:18s} | {eid:24s} | att={att_idx+1}] "
                    f"stage={dry['stage']:7s} ok_rt={attempts[-1]['ok_runtime']} ok_val={dry['ok']} "
                    f"act={attempts[-1]['action']:14s} toks={comp_toks} fin={attempts[-1]['finish_reason']} gen={gen_s}s",
                    flush=True,
                )
                if dry["ok"]:
                    final_c2_dry = dry
                    final_c2_code = code
                    break

                if att_idx < max_repairs:
                    messages.append({"role": "assistant", "content": comp_text})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous `synthesize_adapter(env)` script failed host pre-execution verification:\n"
                                f"{dry['sanitized_feedback']}\n\n"
                                "Emit a complete, corrected, concise ```python ... ``` block defining `synthesize_adapter(env)` "
                                "that resolves this error and satisfies the exact support-set D format."
                            ),
                        }
                    )

            plan_traces[policy_label][eid] = {
                "attempts": attempts,
                "cum_gen_s": cum_gen_s,
                "cum_prog_s": cum_prog_s,
                "cum_comp_toks": cum_comp_toks,
                "cum_diag_calls": cum_diag_calls,
                "repairs_used": max(0, len(attempts) - 1),
                "final_c2_dry": final_c2_dry,
                "final_c2_code": final_c2_code,
            }

    try:
        # Phase 1: Base 0-shot, In-Context reference, Base General Check, Base+SDK dry-run
        print("=== Phase 1: Base 0-shot, In-Context Ref, General Check & Base+SDK Dry-Run ===", flush=True)
        base_a = harness.get_base_anchor_eval("A_eval_confirm", a_eval_confirm)
        general_checks["B3_base_gemma4_SDK"] = {"acc": base_a["content_acc"], "delta_pp": 0.0}
        m0_base_rows, m0_ic_rows = [], []
        for ep in eval_eps:
            bv = harness.get_base_v_eval(ep)
            ctx_sys = ep["spec_text"] if ep["spec_text"] else harness._cb_infer_strategy(ep, harness._cb_diagnose_support(ep))
            max_tok = 256 if ep["grader_type"] == "json_exact" else 768
            ic = harness.eval_items(
                ep["V"],
                "gemma4-base",
                grader_type=ep["grader_type"],
                system_prompt=ctx_sys,
                req_keys=ep.get("req_keys"),
                int_key=ep.get("int_key"),
                max_tokens=max_tok,
            )
            m0_base_rows.append(
                {
                    "episode_id": ep["episode_id"],
                    "split": ep["split"],
                    "regime": ep["hidden_regime"],
                    "acc": bv["content_acc"],
                    "vec": bv["vec"],
                }
            )
            m0_ic_rows.append(
                {
                    "episode_id": ep["episode_id"],
                    "split": ep["split"],
                    "regime": ep["hidden_regime"],
                    "acc": ic["content_acc"],
                    "vec": ic["vec"],
                }
            )
        _run_policy_dryrun_and_repairs("B3_base_gemma4_SDK", "gemma4-base")

        # Phase 2: Load each trained Surgeon adapter ONCE → General Check + Dry-Run/Repairs → UNLOAD
        for pol_lbl, adir in ADAPTERS:
            print(f"=== Phase 2: Loading {pol_lbl} ({adir}) for General Check + Dry-Run/Repairs ===", flush=True)
            lname = f"surgeon_{pol_lbl.lower()}"
            ok_ld, ms_ld, msg_ld = harness.load_lora(lname, adir)
            assert ok_ld, f"Failed to load {pol_lbl}: {msg_ld}"
            try:
                gc_eval = harness.eval_items(a_eval_confirm, lname, grader_type="anchor", is_anchor=True, max_tokens=512)
                general_checks[pol_lbl] = {
                    "acc": gc_eval["content_acc"],
                    "delta_pp": round((gc_eval["content_acc"] - base_a["content_acc"]) * 100.0, 2),
                    "load_ms": ms_ld,
                }
                print(
                    f"  [GeneralCheck {pol_lbl}] {gc_eval['content_acc']*100:.2f}% "
                    f"(delta={general_checks[pol_lbl]['delta_pp']:+.2f}pp)",
                    flush=True,
                )
                _run_policy_dryrun_and_repairs(pol_lbl, lname)
            finally:
                harness.unload_lora(lname)

        # Phase 3: Execute BOTH Strong Routers + ALL SDK arms on GPU (vLLM strictly base θ_0!)
        print("=== Phase 3: Executing Routers + Validated Plans on Frozen Base θ_0 ===", flush=True)
        arm_rows: dict[str, list[dict[str, Any]]] = {
            "B5_router_single": [],
            "B5_router_validated_3att": [],
            "B3_base_gemma4_SDK__C2": [],
            "SFT_v2b__C2": [],
            "SFT_v3__C0": [],
            "SFT_v3__C2": [],
        }
        sft_v3_programs: list[dict[str, Any]] = []

        for ep in eval_eps:
            eid = ep["episode_id"]
            reg = ep["hidden_regime"]
            spl = ep["split"]
            bv = harness.get_base_v_eval(ep)

            # 1) B5_router_single
            r_s = harness.run_strong_3regime_router_arm(
                ep,
                anchor_name="A_eval_confirm",
                anchor_items=a_eval_confirm,
                run_tag=f"d04_b5s_{eid}",
                validate_format=False,
                max_selfplay_attempts=1,
            )
            e2e_s = round(float(r_s.get("gen_s", 0.0)) + float(r_s.get("program_s", 0.0)) + float(r_s.get("total_adapt_s", 0.0)), 2)
            arm_rows["B5_router_single"].append(
                {
                    "episode_id": eid,
                    "split": spl,
                    "regime": reg,
                    "ok": r_s["ok"],
                    "stage": "ok" if r_s["ok"] else "error",
                    "action": r_s["action"],
                    "after_V_acc": r_s["after_V_acc"],
                    "delta_V_pp": r_s["delta_V_pp"],
                    "delta_A_pp": r_s["delta_A_pp"],
                    "reward": r_s["reward"],
                    "vec": r_s.get("after_V_vec", bv["vec"]),
                    "e2e_s": e2e_s,
                    "cum_comp_toks": int(r_s.get("synth_decode_tokens", 0)),
                    "diag_calls": int(r_s.get("diag_calls", 0)),
                    "build_info": {
                        k: r_s.get(k)
                        for k in (
                            "n_practice_requested",
                            "n_parseable_practice_prompts",
                            "n_pseudo_labeled",
                            "supervised_tokens_trained",
                            "n_v_canonical_overlap_posthoc",
                            "router_selfplay_attempts",
                            "router_selfplay_filtered_out",
                        )
                        if k in r_s
                    },
                }
            )
            print(
                f"  [B5_single   | {eid:24s}] act={r_s['action']:14s} V={r_s['after_V_acc']*100:5.1f}% "
                f"dA={r_s['delta_A_pp']:+5.2f}pp rew={r_s['reward']:+.3f} e2e={e2e_s}s",
                flush=True,
            )

            # 2) B5_router_validated_3att
            r_v = harness.run_strong_3regime_router_arm(
                ep,
                anchor_name="A_eval_confirm",
                anchor_items=a_eval_confirm,
                run_tag=f"d04_b5v_{eid}",
                validate_format=True,
                max_selfplay_attempts=3,
            )
            e2e_v = round(float(r_v.get("gen_s", 0.0)) + float(r_v.get("program_s", 0.0)) + float(r_v.get("total_adapt_s", 0.0)), 2)
            arm_rows["B5_router_validated_3att"].append(
                {
                    "episode_id": eid,
                    "split": spl,
                    "regime": reg,
                    "ok": r_v["ok"],
                    "stage": "ok" if r_v["ok"] else "error",
                    "action": r_v["action"],
                    "after_V_acc": r_v["after_V_acc"],
                    "delta_V_pp": r_v["delta_V_pp"],
                    "delta_A_pp": r_v["delta_A_pp"],
                    "reward": r_v["reward"],
                    "vec": r_v.get("after_V_vec", bv["vec"]),
                    "e2e_s": e2e_v,
                    "cum_comp_toks": int(r_v.get("synth_decode_tokens", 0)),
                    "diag_calls": int(r_v.get("diag_calls", 0)),
                    "build_info": {
                        k: r_v.get(k)
                        for k in (
                            "n_practice_requested",
                            "n_parseable_practice_prompts",
                            "n_pseudo_labeled",
                            "supervised_tokens_trained",
                            "n_v_canonical_overlap_posthoc",
                            "router_selfplay_attempts",
                            "router_selfplay_filtered_out",
                        )
                        if k in r_v
                    },
                }
            )
            print(
                f"  [B5_val3att  | {eid:24s}] act={r_v['action']:14s} V={r_v['after_V_acc']*100:5.1f}% "
                f"dA={r_v['delta_A_pp']:+5.2f}pp rew={r_v['reward']:+.3f} e2e={e2e_v}s",
                flush=True,
            )

            # 3) SDK arms: Base+SDK C2, SFT_v2b C2, SFT_v3 (C0 + C2)
            def _pack_fail(stage: str, errs: list[str], gen_s: float, prog_s: float, comp_toks: int, diag_calls: int, rep_used: int) -> dict[str, Any]:
                return {
                    "episode_id": eid,
                    "split": spl,
                    "regime": reg,
                    "ok": False,
                    "stage": stage,
                    "errors": errs,
                    "action": "error",
                    "after_V_acc": bv["content_acc"],
                    "delta_V_pp": 0.0,
                    "delta_A_pp": 0.0,
                    "reward": -0.5,
                    "vec": bv["vec"],
                    "e2e_s": round(gen_s + prog_s, 2),
                    "cum_gen_s": gen_s,
                    "cum_prog_s": prog_s,
                    "total_adapt_s": 0.0,
                    "cum_comp_toks": comp_toks,
                    "diag_calls": diag_calls,
                    "repairs_used": rep_used,
                }

            def _pack_res(res: dict[str, Any], gen_s: float, prog_s: float, comp_toks: int, rep_used: int) -> dict[str, Any]:
                tot_ad = float(res.get("total_adapt_s", 0.0))
                binfo = res.get("build_info") or {}
                return {
                    "episode_id": eid,
                    "split": spl,
                    "regime": reg,
                    "ok": bool(res["ok"]),
                    "stage": res.get("stage", "ok" if res["ok"] else "error"),
                    "errors": res.get("errors", []),
                    "action": res["action"],
                    "after_V_acc": res["after_V_acc"],
                    "delta_V_pp": res["delta_V_pp"],
                    "delta_A_pp": res["delta_A_pp"],
                    "reward": res["reward"],
                    "vec": res.get("after_V_vec", bv["vec"]),
                    "e2e_s": round(gen_s + prog_s + tot_ad, 2),
                    "cum_gen_s": gen_s,
                    "cum_prog_s": prog_s,
                    "total_adapt_s": tot_ad,
                    "cum_comp_toks": comp_toks,
                    "diag_calls": int(res.get("diag_calls", 0)),
                    "repairs_used": rep_used,
                    "build_info": {
                        k: binfo.get(k)
                        for k in (
                            "n_practice_requested",
                            "n_parseable_practice_prompts",
                            "n_pseudo_labeled",
                            "supervised_tokens_trained",
                            "n_v_canonical_overlap_posthoc",
                            "served_global_fro_norm",
                        )
                        if k in binfo
                    },
                }

            for pol_lbl, _ in policy_models:
                tr = plan_traces[pol_lbl][eid]
                att1 = tr["attempts"][0]
                att1_dry = att1["dry"]
                c2_dry = tr["final_c2_dry"]

                # Compute C2 outcome first
                c2_res_obj: dict[str, Any] | None = None
                if c2_dry is not None:
                    prior_diag = tr["cum_diag_calls"] - int(c2_dry.get("diag_calls", 0))
                    c2_res_obj = harness.execute_validated_plan(
                        ep_rec=ep,
                        exec_res=c2_dry["exec_res"],
                        run_tag=f"d04_{pol_lbl}_c2_{eid}",
                        anchor_name="A_eval_confirm",
                        anchor_items=a_eval_confirm,
                        gen_s=tr["cum_gen_s"],
                        prog_s=tr["cum_prog_s"],
                        extra_diag_calls=max(0, prior_diag),
                    )
                    c2_row = _pack_res(c2_res_obj, tr["cum_gen_s"], tr["cum_prog_s"], tr["cum_comp_toks"], tr["repairs_used"])
                else:
                    last_a = tr["attempts"][-1]
                    c2_row = _pack_fail(
                        last_a["stage"],
                        last_a["errors"],
                        tr["cum_gen_s"],
                        tr["cum_prog_s"],
                        tr["cum_comp_toks"],
                        tr["cum_diag_calls"],
                        tr["repairs_used"],
                    )
                arm_rows[f"{pol_lbl}__C2"].append(c2_row)
                print(
                    f"  [{pol_lbl:18s} C2 | {eid:24s}] stg={c2_row['stage']:7s} rep={c2_row['repairs_used']} "
                    f"act={c2_row['action']:14s} V={c2_row['after_V_acc']*100:5.1f}% dA={c2_row['delta_A_pp']:+5.2f}pp "
                    f"rew={c2_row['reward']:+.3f} toks={c2_row['cum_comp_toks']} e2e={c2_row['e2e_s']}s",
                    flush=True,
                )

                # For SFT_v3, also record C0 (zero extra GPU work if att1 already passed validation!)
                if pol_lbl == "SFT_v3":
                    if att1["ok_validated"] and c2_res_obj is not None:
                        c0_row = dict(c2_row)
                    elif att1["ok_runtime"]:
                        c0_res_obj = harness.execute_validated_plan(
                            ep_rec=ep,
                            exec_res=att1_dry["exec_res"],
                            run_tag=f"d04_{pol_lbl}_c0_{eid}",
                            anchor_name="A_eval_confirm",
                            anchor_items=a_eval_confirm,
                            gen_s=att1["gen_s"],
                            prog_s=att1["program_s"],
                            extra_diag_calls=0,
                        )
                        c0_row = _pack_res(c0_res_obj, att1["gen_s"], att1["program_s"], att1["completion_tokens"], 0)
                    else:
                        c0_row = _pack_fail(
                            att1["stage"],
                            att1["errors"],
                            att1["gen_s"],
                            att1["program_s"],
                            att1["completion_tokens"],
                            att1["diag_calls"],
                            0,
                        )
                    arm_rows["SFT_v3__C0"].append(c0_row)
                    sft_v3_programs.append(
                        {
                            "episode_id": eid,
                            "split": spl,
                            "regime": reg,
                            "ok": c2_row["ok"],
                            "action": c2_row["action"],
                            "repairs_used": tr["repairs_used"],
                            "code": tr["final_c2_code"] or att1["code"],
                        }
                    )

        # ---- Summarize subsets (reg5, fresh4, all9) ----
        def _summarize_arm(rows: list[dict[str, Any]], subset: str) -> dict[str, Any]:
            if subset == "reg5":
                sub = [r for r in rows if r["split"] == "dev_reg5"]
            elif subset == "fresh4":
                sub = [r for r in rows if r["split"] == "dev_fresh4"]
            else:
                sub = list(rows)
            p2 = [r for r in sub if r["regime"] == "spec_micro_lora"]
            p1 = [r for r in sub if r["regime"] != "spec_micro_lora"]
            p2_v = round(sum(r["after_V_acc"] for r in p2) / max(len(p2), 1) * 100.0, 2) if p2 else None
            p1_v = round(sum(r["after_V_acc"] for r in p1) / max(len(p1), 1) * 100.0, 2) if p1 else None
            all_v = round(sum(r["after_V_acc"] for r in sub) / max(len(sub), 1) * 100.0, 2)
            # Macro by regime (equal weight P1 vs P2 when both exist)
            macro_reg = round((p1_v + p2_v) / 2.0, 2) if (p1_v is not None and p2_v is not None) else all_v
            return {
                "n_eps": len(sub),
                "n_p2": len(p2),
                "n_p1": len(p1),
                "P1_acc_pct": p1_v,
                "P2_acc_pct": p2_v,
                "ALL_acc_pct": all_v,
                "macro_regime_pct": macro_reg,
                "valid_P2": f"{sum(1 for r in p2 if r['ok'])}/{len(p2)}",
                "valid_P2_rate": round(sum(1 for r in p2 if r["ok"]) / max(len(p2), 1), 4),
                "valid_ALL": f"{sum(1 for r in sub if r['ok'])}/{len(sub)}",
                "stages_P2": dict(Counter(r["stage"] for r in p2)),
                "mean_reward_P2": round(sum(r["reward"] for r in p2) / max(len(p2), 1), 4) if p2 else None,
                "mean_reward_ALL": round(sum(r["reward"] for r in sub) / max(len(sub), 1), 4),
                "min_delta_A_pp": round(min(r["delta_A_pp"] for r in sub), 2),
                "total_repairs": sum(int(r.get("repairs_used", 0)) for r in sub),
                "mean_e2e_s": round(sum(float(r.get("e2e_s", 0.0)) for r in sub) / max(len(sub), 1), 2),
                "mean_comp_toks": round(sum(int(r.get("cum_comp_toks", 0)) for r in sub) / max(len(sub), 1), 1),
                "max_v_canon_overlap": max(
                    (int((r.get("build_info") or {}).get("n_v_canonical_overlap_posthoc", 0)) for r in sub),
                    default=0,
                ),
            }

        summaries: dict[str, dict[str, Any]] = {}
        for subset in ("reg5", "fresh4", "all9"):
            summaries[subset] = {arm: _summarize_arm(rows, subset) for arm, rows in arm_rows.items()}

        def _vec(rows: list[dict[str, Any]], subset: str, p2_only: bool) -> list[int]:
            out: list[int] = []
            for r in rows:
                if subset == "reg5" and r["split"] != "dev_reg5":
                    continue
                if subset == "fresh4" and r["split"] != "dev_fresh4":
                    continue
                if p2_only and r["regime"] != "spec_micro_lora":
                    continue
                out.extend(r["vec"])
            return out

        paired_cis: dict[str, Any] = {}
        for subset in ("reg5", "fresh4", "all9"):
            paired_cis[subset] = {
                "SFT_v3_C2_vs_B5_single_P2": _paired_ci(_vec(arm_rows["B5_router_single"], subset, True), _vec(arm_rows["SFT_v3__C2"], subset, True)),
                "SFT_v3_C2_vs_B5_single_ALL": _paired_ci(_vec(arm_rows["B5_router_single"], subset, False), _vec(arm_rows["SFT_v3__C2"], subset, False)),
                "SFT_v3_C2_vs_B5_val3_P2": _paired_ci(_vec(arm_rows["B5_router_validated_3att"], subset, True), _vec(arm_rows["SFT_v3__C2"], subset, True)),
                "SFT_v3_C2_vs_SFT_v2b_C2_P2": _paired_ci(_vec(arm_rows["SFT_v2b__C2"], subset, True), _vec(arm_rows["SFT_v3__C2"], subset, True)),
                "SFT_v3_C2_vs_SFT_v2b_C2_ALL": _paired_ci(_vec(arm_rows["SFT_v2b__C2"], subset, False), _vec(arm_rows["SFT_v3__C2"], subset, False)),
                "SFT_v3_C2_vs_Base_C2_P2": _paired_ci(_vec(arm_rows["B3_base_gemma4_SDK__C2"], subset, True), _vec(arm_rows["SFT_v3__C2"], subset, True)),
                "SFT_v3_C2_vs_Base_C2_ALL": _paired_ci(_vec(arm_rows["B3_base_gemma4_SDK__C2"], subset, False), _vec(arm_rows["SFT_v3__C2"], subset, False)),
                "SFT_v3_C2_vs_SFT_v3_C0_P2": _paired_ci(_vec(arm_rows["SFT_v3__C0"], subset, True), _vec(arm_rows["SFT_v3__C2"], subset, True)),
            }

        # Strip per-item vecs from heavy trace dicts; keep compact episode summaries
        def _strip_vecs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [{k: v for k, v in r.items() if k != "vec"} for r in rows]

        clean_traces: dict[str, Any] = {}
        for pol, ep_map in plan_traces.items():
            clean_traces[pol] = {
                eid: {
                    "repairs_used": tr["repairs_used"],
                    "cum_gen_s": tr["cum_gen_s"],
                    "cum_prog_s": tr["cum_prog_s"],
                    "cum_comp_toks": tr["cum_comp_toks"],
                    "cum_diag_calls": tr["cum_diag_calls"],
                    "attempts": [{k: v for k, v in a.items() if k not in ("code", "dry")} for a in tr["attempts"]],
                }
                for eid, tr in ep_map.items()
            }

        report = {
            "wall_seconds": round(time.perf_counter() - t_global, 1),
            "boot_info": boot_info,
            "general_checks": general_checks,
            "m0_base_0shot": {
                "all9_P2_pct": round(sum(r["acc"] for r in m0_base_rows if r["regime"] == "spec_micro_lora") / 7 * 100.0, 2),
                "all9_ALL_pct": round(sum(r["acc"] for r in m0_base_rows) / len(m0_base_rows) * 100.0, 2),
                "per_episode": _strip_vecs(m0_base_rows),
            },
            "m0_in_context_ref": {
                "all9_P2_pct": round(sum(r["acc"] for r in m0_ic_rows if r["regime"] == "spec_micro_lora") / 7 * 100.0, 2),
                "all9_ALL_pct": round(sum(r["acc"] for r in m0_ic_rows) / len(m0_ic_rows) * 100.0, 2),
                "per_episode": _strip_vecs(m0_ic_rows),
            },
            "summaries": summaries,
            "paired_cis": paired_cis,
            "per_arm_episodes": {arm: _strip_vecs(rows) for arm, rows in arm_rows.items()},
            "dryrun_traces": clean_traces,
            "sft_v3_programs": sft_v3_programs,
        }
        (out_dir / "study004_dev_eval_report.json").write_text(json.dumps(report, indent=2))
        volume.commit()
        return report
    finally:
        harness.stop()


@app.local_entrypoint()
def main(max_repairs: int = 2) -> None:
    rep = run_study004_dev_eval.remote(max_repairs=max_repairs)
    out = REPO_ROOT / "self_wsp" / "study004_dev_eval_report.json"
    out.write_text(json.dumps(rep, indent=2))
    print(f"\n=== Study 004 dev_004 EVAL COMPLETE ({rep['wall_seconds']}s) -> {out} ===")
    print("General Checks:", json.dumps(rep["general_checks"], indent=2))
    for subset in ("reg5", "fresh4", "all9"):
        print(f"\n--- Subset: {subset} ---")
        for arm, st in rep["summaries"][subset].items():
            print(
                f"  {arm:26s} | P1={str(st['P1_acc_pct']):>6s} | P2={str(st['P2_acc_pct']):>6s} | "
                f"ALL={st['ALL_acc_pct']:5.1f}% | macro={st['macro_regime_pct']:5.1f}% | "
                f"valP2={st['valid_P2']:>4s} | rewP2={str(st['mean_reward_P2']):>7s} | "
                f"min_dA={st['min_delta_A_pp']:+5.2f} | rep={st['total_repairs']} | e2e={st['mean_e2e_s']}s"
            )
    print("\n--- Paired 95% CIs (all9) ---")
    print(json.dumps(rep["paired_cis"]["all9"], indent=2))
