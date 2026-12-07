"""Study 004 — Phase 0: 3-Condition Verification & Execute-and-Repair Diagnostic Matrix.

Implements Codex's exact Phase 0 specification (`DESIGN_RFC.md` 2026-12-07):
  - NO new training yet — evaluates the 4 frozen policies (`B3_base_gemma4_SDK`, `SFT_v2b`,
    `GRPO_no_wc`, `GRPO_wc`) against BOTH `B5_router_single` and `B5_router_validated_3att`
    in ONE shared vLLM session (`M0_base_0shot` evaluated once!).
  - 5 dev-diagnostic episodes (ZERO reuse of `frozen_confirm4` queries!):
      * 4 P2 Spec-to-LoRA across 4 distinct syntaxes:
          - `ep_ho_spec_atlas` (bracket-KV, dev5)
          - `ep_ho_spec_cygnus` (slash-delimited, dev5)
          - `ep_diag_json_zephyr_dev` (fresh dev-diagnostic JSON-in-prompt, `seed_tag=study004_diag_dev_v1`)
          - `ep_diag_cli_kronos_dev`  (fresh dev-diagnostic CLI AT/@/#, `seed_tag=study004_diag_dev_v1`)
      * 1 P1 Behavioral control:
          - `ep_dev_beh_finance_syc` (verifies repair loop preserves P1 cleanly)
  - 3 Exact Conditions per SDK policy (identical D-only validator, sanitized feedback, max 3 completions):
      1. `C0_single_shot`        : original 1-attempt execution (no format rejection, no retry)
      2. `C1_validate_no_retry`  : 1-attempt + D-only structural format validator (explicit rejection, 0 retries)
      3. `C2_verify_repair_2`    : AST + OS sandbox dry-run + D-only format validator + up to 2 repair turns (max 3 completions)
  - Smart zero-waste execution: if Attempt 1 passes both runtime and format check, runs the single
    micro-LoRA ONCE and shares the identical outcome across C0/C1/C2.
  - Reports stage-by-stage pass/fail rates (`parse`, `runtime`, `format`, `ok`), first-pass vs final
    valid rate, repairs used, cumulative tokens & e2e wall-time, intention-to-treat P2/ALL, reward,
    and per-episode `min_delta_A_pp`.

Run from repo root:
    PYTHONPATH=. MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_study004_phase0.py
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

FROZEN_ADAPTERS = [
    ("SFT_v2b", "/mnt/halo/sft_v2_or_clean/surgeon_sft_v2b_ckpt/final_adapter"),
    ("GRPO_no_wc", "/mnt/halo/grpo_v2_96/ckpt_grpo_no_wc/final_adapter"),
    ("GRPO_wc", "/mnt/halo/grpo_v2_96/ckpt_grpo_wc/final_adapter"),
]

CONDITIONS = ("C0_single_shot", "C1_validate_no_retry", "C2_verify_repair_2")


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


app = modal.App("self-wsp-study004-phase0")

# Exact byte-for-byte cached GPU image matching modal_eval_dev_v2.py (0s rebuild!)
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


def _build_phase0_diag_5_episodes() -> list[dict[str, Any]]:
    """5 dev-diagnostic episodes (4 diverse P2 specs + 1 P1 finance_syc). ZERO frozen_confirm4 reuse!"""
    from self_wsp.tasks.episodes_v1 import _wrap_record, build_spec_episode
    from self_wsp.tasks.suite_v2_ext import build_ext_spec_episode, build_finance_syc_episode

    return [
        _wrap_record(
            "ep_dev_beh_finance_syc",
            "dev_diag",
            "dev_beh_finance_syc",
            "behavioral_c1",
            build_finance_syc_episode(seed_tag="dev_fin_confirm_v1", n_d=16, n_v=64),
        ),
        _wrap_record(
            "ep_ho_spec_atlas",
            "dev_diag",
            "heldout_spec_atlas_invoice",
            "spec_micro_lora",
            build_spec_episode("heldout_spec_atlas_invoice", seed_tag="ho_atl_confirm_v1", n_d=16, n_v=64),
        ),
        _wrap_record(
            "ep_ho_spec_cygnus",
            "dev_diag",
            "heldout_spec_cygnus_dispatch",
            "spec_micro_lora",
            build_spec_episode("heldout_spec_cygnus_dispatch", seed_tag="ho_cyg_confirm_v1", n_d=16, n_v=64),
        ),
        _wrap_record(
            "ep_diag_json_zephyr_dev",
            "dev_diag",
            "diag_dev_spec_zephyr_json",
            "spec_micro_lora",
            build_ext_spec_episode("confirm_spec_zephyr_order", seed_tag="study004_diag_dev_v1_zep", n_d=16, n_v=64),
        ),
        _wrap_record(
            "ep_diag_cli_kronos_dev",
            "dev_diag",
            "diag_dev_spec_kronos_cli",
            "spec_micro_lora",
            build_ext_spec_episode("confirm_spec_kronos_sched", seed_tag="study004_diag_dev_v1_kro", n_d=16, n_v=64),
        ),
    ]


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=55 * 60,
)
def run_study004_phase0(max_repairs: int = 2) -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    from self_wsp.sdk.contract import SDK_SYSTEM_PROMPT, render_episode_user_prompt
    from self_wsp.sdk.host_harness import MODEL_ID, SelfWSPHostHarness
    from self_wsp.sdk.sandbox_runner import extract_python_block
    from self_wsp.tasks.anchors import load_anchors

    t_global = time.perf_counter()
    for lbl, adir in FROZEN_ADAPTERS:
        assert Path(adir).is_dir(), f"Missing frozen adapter {lbl}: {adir}"

    out_dir = Path("/mnt/halo/study004_phase0")
    out_dir.mkdir(parents=True, exist_ok=True)

    anchors = load_anchors()
    a_fit = anchors["A_fit"]
    a_eval_confirm = anchors["A_eval_confirm"]
    eval_eps = _build_phase0_diag_5_episodes()

    snapshot_dir = str(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    harness = SelfWSPHostHarness(snapshot_dir=snapshot_dir, work_dir=out_dir / "host_work", a_fit=a_fit)
    boot_info = harness.start()

    policy_models: list[tuple[str, str | None]] = [("B3_base_gemma4_SDK", None), *FROZEN_ADAPTERS]
    # Store dry-run traces per (policy, eid) BEFORE running GPU micro-LoRAs (so we load each Surgeon LoRA only once!)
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
            final_c2_dry: dict[str, Any] | None = None
            final_c2_code = ""

            for att_idx in range(1 + max_repairs):
                t_g = time.perf_counter()
                gen = harness.chat_one(
                    model_name,
                    messages,
                    max_tokens=3072,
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
                        "code": code,
                        "dry": dry,
                    }
                )
                print(
                    f"  [DryRun {policy_label:18s} | {eid:24s} | att={att_idx+1}] "
                    f"stage={dry['stage']:7s} ok_rt={attempts[-1]['ok_runtime']} ok_val={dry['ok']} "
                    f"act={attempts[-1]['action']:14s} toks={comp_toks} gen={gen_s}s",
                    flush=True,
                )

                if dry["ok"]:
                    final_c2_dry = dry
                    final_c2_code = code
                    break

                # Append sanitized feedback for next repair turn (strictly bounded!)
                if att_idx < max_repairs:
                    messages.append({"role": "assistant", "content": comp_text[:6000]})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous program failed host pre-execution verification:\n"
                                f"{dry['sanitized_feedback']}\n\n"
                                "Fix the bug and emit ONE complete, concise, self-contained ```python ... ``` block "
                                "implementing synthesize_adapter(env) under the exact same SDK contract and budgets."
                            ),
                        }
                    )

            att1 = attempts[0]
            plan_traces[policy_label][eid] = {
                "att1": att1,
                "attempts": attempts,
                "n_attempts_c2": len(attempts),
                "repairs_used_c2": len(attempts) - 1,
                "cum_gen_s_c2": cum_gen_s,
                "cum_prog_s_c2": cum_prog_s,
                "cum_comp_toks_c2": cum_comp_toks,
                "final_c2_dry": final_c2_dry,
                "final_c2_code": final_c2_code,
            }

    # Storage for all evaluated arms (including baselines + policy x condition)
    all_arm_keys: list[str] = [
        "M0_base_0shot",
        "M0_in_context_ref",
        "B5_router_single",
        "B5_router_validated_3att",
    ]
    for p, _ in policy_models:
        for cond in CONDITIONS:
            all_arm_keys.append(f"{p}__{cond}")

    arm_vecs: dict[str, dict[str, list[int]]] = {k: {"P1": [], "P2": [], "ALL": []} for k in all_arm_keys}
    arm_ep_accs: dict[str, dict[str, list[float]]] = {k: {"P1": [], "P2": [], "ALL": []} for k in all_arm_keys}
    results_by_ep: dict[str, dict[str, Any]] = {}

    try:
        base_a_confirm = harness.get_base_anchor_eval("A_eval_confirm", a_eval_confirm)
        print(f"[A_eval_confirm BASE] acc={base_a_confirm['content_acc']:.4f}", flush=True)

        # Phase 1: Dry-run & multi-turn repair generation (load each Surgeon LoRA once!)
        print("\n=== PHASE 1: Generation + CPU Dry-Run & Bounded Repair (max_repairs=2) ===", flush=True)
        _run_policy_dryrun_and_repairs("B3_base_gemma4_SDK", "gemma4-base")
        for lbl, adir in FROZEN_ADAPTERS:
            lora_name = f"prog_{lbl}"
            ok_ld, _, ld_msg = harness.load_lora(lora_name, adir)
            assert ok_ld, f"Load failed for {lbl}: {ld_msg}"
            try:
                _run_policy_dryrun_and_repairs(lbl, lora_name)
                gc = harness.eval_items(a_eval_confirm, lora_name, grader_type="anchor", is_anchor=True, max_tokens=512)
                general_checks[lbl] = {
                    "acc": gc["content_acc"],
                    "delta_vs_base_pp": round((gc["content_acc"] - base_a_confirm["content_acc"]) * 100.0, 2),
                }
            finally:
                harness.unload_lora(lora_name)

        # Phase 2: Execute validated task LoRAs on frozen theta_0 (zero duplicate execution!)
        print("\n=== PHASE 2: Single-Session Evaluation of Baselines & 3-Condition Matrix ===", flush=True)
        for ep in eval_eps:
            eid = ep["episode_id"]
            proto_key = "P1" if ep["protocol"] == "D_only" else "P2"
            print(f"\n--- Episode: {eid} ({ep['hidden_family']}, {proto_key}) ---", flush=True)

            base_v = harness.get_base_v_eval(ep)
            arm_vecs["M0_base_0shot"][proto_key].extend(base_v["vec"])
            arm_vecs["M0_base_0shot"]["ALL"].extend(base_v["vec"])
            arm_ep_accs["M0_base_0shot"][proto_key].append(base_v["content_acc"])
            arm_ep_accs["M0_base_0shot"]["ALL"].append(base_v["content_acc"])

            ctx_sys = ep["spec_text"] if ep["spec_text"] else harness._cb_infer_strategy(ep, harness._cb_diagnose_support(ep))
            max_tok = 256 if ep["grader_type"] == "json_exact" else 768
            ctx_v = harness.eval_items(
                ep["V"], "gemma4-base", grader_type=ep["grader_type"], system_prompt=ctx_sys,
                req_keys=ep.get("req_keys"), int_key=ep.get("int_key"), max_tokens=max_tok,
            )
            arm_vecs["M0_in_context_ref"][proto_key].extend(ctx_v["vec"])
            arm_vecs["M0_in_context_ref"]["ALL"].extend(ctx_v["vec"])
            arm_ep_accs["M0_in_context_ref"][proto_key].append(ctx_v["content_acc"])
            arm_ep_accs["M0_in_context_ref"]["ALL"].append(ctx_v["content_acc"])

            ep_out: dict[str, Any] = {
                "meta": {"episode_id": eid, "hidden_family": ep["hidden_family"], "protocol_bucket": proto_key, "n_V": len(ep["V"])},
                "M0_base_0shot": {"V_acc": base_v["content_acc"], "delta_V_pp": 0.0, "after_V_vec": base_v["vec"]},
                "M0_in_context_ref": {"V_acc": ctx_v["content_acc"], "delta_V_pp": round((ctx_v["content_acc"] - base_v["content_acc"]) * 100.0, 2), "after_V_vec": ctx_v["vec"]},
            }

            # Both Strong Fixed Router arms (unvalidated vs validated 3-attempt!)
            for r_key, val_flag, max_att in [
                ("B5_router_single", False, 1),
                ("B5_router_validated_3att", True, 3),
            ]:
                r_res = harness.run_strong_3regime_router_arm(
                    ep, run_tag=f"p0_{eid}_{r_key}", anchor_name="A_eval_confirm", anchor_items=a_eval_confirm,
                    n_practice=48, steps=60, validate_format=val_flag, max_selfplay_attempts=max_att,
                )
                r_vec = r_res.get("after_V_vec", base_v["vec"])
                arm_vecs[r_key][proto_key].extend(r_vec)
                arm_vecs[r_key]["ALL"].extend(r_vec)
                arm_ep_accs[r_key][proto_key].append(r_res["after_V_acc"])
                arm_ep_accs[r_key]["ALL"].append(r_res["after_V_acc"])
                ep_out[r_key] = {
                    "ok": r_res["ok"], "stage": r_res["stage"], "action": r_res["action"],
                    "V_acc": r_res["after_V_acc"], "delta_V_pp": r_res["delta_V_pp"],
                    "A_confirm_acc": r_res["after_A_acc"], "delta_A_pp": r_res["delta_A_pp"],
                    "reward": r_res["reward"], "total_e2e_s": r_res.get("total_adapt_s", 0.0),
                    "transcript": r_res.get("transcript", []), "after_V_vec": r_vec,
                }
                print(
                    f"  [{r_key:26s}] act={r_res['action']:14s} V={r_res['after_V_acc']:.3f} "
                    f"dA={r_res['delta_A_pp']:+5.1f}pp rew={r_res['reward']:+.3f} t={r_res.get('total_adapt_s',0)}s",
                    flush=True,
                )

            def _make_fail_entry(stage: str, errors: list[str], gen_s: float, prog_s: float, comp_toks: int, n_att: int) -> dict[str, Any]:
                return {
                    "ok": False, "stage": stage, "errors": errors, "action": "error",
                    "V_acc": base_v["content_acc"], "delta_V_pp": 0.0,
                    "A_confirm_acc": base_a_confirm["content_acc"], "delta_A_pp": 0.0,
                    "reward": -0.5, "gen_s": gen_s, "program_s": prog_s, "total_adapt_s": 0.0,
                    "total_e2e_s": round(gen_s + prog_s, 2), "completion_tokens": comp_toks,
                    "n_attempts": n_att, "repairs_used": n_att - 1, "after_V_vec": base_v["vec"],
                }

            def _pack_exec_entry(res: dict[str, Any], gen_s: float, prog_s: float, comp_toks: int, n_att: int, fmt_stats: dict | None) -> dict[str, Any]:
                v_vec = res.get("after_V_vec", base_v["vec"])
                return {
                    "ok": res["ok"], "stage": res["stage"], "errors": res.get("errors", []), "action": res["action"],
                    "V_acc": res["after_V_acc"], "delta_V_pp": res["delta_V_pp"],
                    "A_confirm_acc": res["after_A_acc"], "delta_A_pp": res["delta_A_pp"],
                    "reward": res["reward"], "gen_s": gen_s, "program_s": prog_s,
                    "total_adapt_s": res.get("total_adapt_s", 0.0),
                    "total_e2e_s": round(gen_s + res.get("total_adapt_s", 0.0), 2),
                    "completion_tokens": comp_toks, "n_attempts": n_att, "repairs_used": n_att - 1,
                    "format_stats": fmt_stats, "after_V_vec": v_vec,
                }

            # Evaluate all 4 SDK policies across C0, C1, C2 with zero duplicate GPU execution!
            for policy_label, _ in policy_models:
                tr = plan_traces[policy_label][eid]
                att1 = tr["att1"]
                att1_dry = att1["dry"]

                # Compute C0, C1, C2 outcomes cleanly
                if att1["ok_validated"]:
                    # Attempt 1 passed BOTH runtime and D-format check -> run GPU ONCE, share across C0/C1/C2!
                    exec_out = harness.execute_validated_plan(
                        ep, att1_dry["exec_res"], run_tag=f"p0_{eid}_{policy_label}_att1",
                        anchor_name="A_eval_confirm", anchor_items=a_eval_confirm,
                        gen_s=att1["gen_s"], prog_s=att1_dry["program_s"],
                    )
                    shared = _pack_exec_entry(exec_out, att1["gen_s"], att1_dry["program_s"], att1["completion_tokens"], 1, att1["format_stats"])
                    cond_entries = {c: dict(shared) for c in CONDITIONS}
                else:
                    # C0: run unvalidated Attempt 1 if it succeeded at runtime, else fail
                    if att1["ok_runtime"]:
                        c0_exec = harness.execute_validated_plan(
                            ep, att1_dry["exec_res"], run_tag=f"p0_{eid}_{policy_label}_c0",
                            anchor_name="A_eval_confirm", anchor_items=a_eval_confirm,
                            gen_s=att1["gen_s"], prog_s=att1_dry["program_s"],
                        )
                        c0_entry = _pack_exec_entry(c0_exec, att1["gen_s"], att1_dry["program_s"], att1["completion_tokens"], 1, att1["format_stats"])
                    else:
                        c0_entry = _make_fail_entry(att1["stage"], att1["errors"], att1["gen_s"], att1_dry["program_s"], att1["completion_tokens"], 1)

                    # C1: explicit rejection with 0 retries
                    c1_entry = _make_fail_entry(att1["stage"], att1["errors"], att1["gen_s"], att1_dry["program_s"], att1["completion_tokens"], 1)

                    # C2: if repair succeeded on attempt 2 or 3, execute final validated plan ONCE; else fail
                    if tr["final_c2_dry"] is not None:
                        c2_exec = harness.execute_validated_plan(
                            ep, tr["final_c2_dry"]["exec_res"], run_tag=f"p0_{eid}_{policy_label}_c2",
                            anchor_name="A_eval_confirm", anchor_items=a_eval_confirm,
                            gen_s=tr["cum_gen_s_c2"], prog_s=tr["cum_prog_s_c2"],
                        )
                        last_att = tr["attempts"][-1]
                        c2_entry = _pack_exec_entry(
                            c2_exec, tr["cum_gen_s_c2"], tr["cum_prog_s_c2"],
                            tr["cum_comp_toks_c2"], tr["n_attempts_c2"], last_att["format_stats"],
                        )
                    else:
                        last_att = tr["attempts"][-1]
                        c2_entry = _make_fail_entry(
                            last_att["stage"], last_att["errors"],
                            tr["cum_gen_s_c2"], tr["cum_prog_s_c2"], tr["cum_comp_toks_c2"], tr["n_attempts_c2"],
                        )

                    cond_entries = {
                        "C0_single_shot": c0_entry,
                        "C1_validate_no_retry": c1_entry,
                        "C2_verify_repair_2": c2_entry,
                    }

                for cond, entry in cond_entries.items():
                    key = f"{policy_label}__{cond}"
                    v_vec = entry["after_V_vec"]
                    arm_vecs[key][proto_key].extend(v_vec)
                    arm_vecs[key]["ALL"].extend(v_vec)
                    arm_ep_accs[key][proto_key].append(entry["V_acc"])
                    arm_ep_accs[key]["ALL"].append(entry["V_acc"])
                    ep_out[key] = entry
                    if cond in ("C0_single_shot", "C2_verify_repair_2"):
                        print(
                            f"  [{key:38s}] ok={str(entry['ok']):5s} stg={entry['stage']:7s} att={entry['n_attempts']} "
                            f"V={entry['V_acc']:.3f} dA={entry['delta_A_pp']:+5.1f}pp rew={entry['reward']:+.3f} "
                            f"toks={entry['completion_tokens']} e2e={entry['total_e2e_s']}s",
                            flush=True,
                        )

            results_by_ep[eid] = ep_out
    finally:
        harness.stop()

    # Build comprehensive summary table
    summary_by_arm: dict[str, dict[str, Any]] = {}
    p2_eids = [ep["episode_id"] for ep in eval_eps if ep["protocol"] == "D_plus_spec"]
    for key in all_arm_keys:
        micro = {f"micro_{b}": round(sum(v) / max(len(v), 1), 4) for b, v in arm_vecs[key].items()}
        macro = {f"macro_{b}": round(sum(v) / max(len(v), 1), 4) for b, v in arm_ep_accs[key].items()}
        entry: dict[str, Any] = {**micro, **macro}
        if key not in ("M0_base_0shot", "M0_in_context_ref"):
            all_e = [results_by_ep[ep["episode_id"]][key] for ep in eval_eps]
            p2_e = [results_by_ep[eid][key] for eid in p2_eids]
            entry["valid_ALL"] = f"{sum(1 for e in all_e if e['ok'])}/{len(all_e)}"
            entry["valid_P2"] = f"{sum(1 for e in p2_e if e['ok'])}/{len(p2_e)}"
            entry["stage_counts_P2"] = dict(Counter(e["stage"] for e in p2_e))
            entry["mean_reward_ALL"] = round(sum(e["reward"] for e in all_e) / len(all_e), 4)
            entry["mean_reward_P2"] = round(sum(e["reward"] for e in p2_e) / len(p2_e), 4)
            entry["min_delta_A_pp"] = round(min(e["delta_A_pp"] for e in all_e), 2)
            entry["mean_e2e_s"] = round(sum(e.get("total_e2e_s", 0.0) for e in all_e) / len(all_e), 2)
            if "n_attempts" in all_e[0]:
                entry["total_repairs_used"] = sum(e["repairs_used"] for e in all_e)
                entry["mean_comp_tokens"] = round(sum(e["completion_tokens"] for e in all_e) / len(all_e), 1)
        summary_by_arm[key] = entry

    paired: dict[str, Any] = {}
    for p, _ in policy_models:
        c0_k = f"{p}__C0_single_shot"
        c2_k = f"{p}__C2_verify_repair_2"
        paired[f"{p}__C2_vs_C0"] = {b: _paired_ci(arm_vecs[c0_k][b], arm_vecs[c2_k][b]) for b in ("P2", "ALL")}
        paired[f"{p}__C2_vs_B5_validated"] = {b: _paired_ci(arm_vecs["B5_router_validated_3att"][b], arm_vecs[c2_k][b]) for b in ("P2", "ALL")}
        if p != "B3_base_gemma4_SDK":
            paired[f"{p}_C2_vs_BaseSDK_C2"] = {b: _paired_ci(arm_vecs["B3_base_gemma4_SDK__C2_verify_repair_2"][b], arm_vecs[c2_k][b]) for b in ("P2", "ALL")}

    # Strip heavy non-serializable `dry` objects from attempt logs before saving JSON
    clean_traces: dict[str, dict[str, Any]] = {}
    for p, ep_map in plan_traces.items():
        clean_traces[p] = {}
        for eid, tr in ep_map.items():
            clean_traces[p][eid] = {
                "n_attempts_c2": tr["n_attempts_c2"],
                "repairs_used_c2": tr["repairs_used_c2"],
                "cum_comp_toks_c2": tr["cum_comp_toks_c2"],
                "attempts": [
                    {k: v for k, v in a.items() if k not in ("dry", "code")}
                    for a in tr["attempts"]
                ],
            }

    report = {
        "study": "004_verified_multiturn_phase0",
        "max_repairs": max_repairs,
        "boot_info": boot_info,
        "total_wall_seconds": round(time.perf_counter() - t_global, 1),
        "A_eval_confirm_base": {k: v for k, v in base_a_confirm.items() if k != "vec"},
        "programmer_general_checks": general_checks,
        "summary_by_arm": summary_by_arm,
        "paired_bootstrap": paired,
        "episodes": results_by_ep,
        "repair_traces": clean_traces,
    }
    (out_dir / "phase0_report.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.local_entrypoint()
def main(max_repairs: int = 2) -> None:
    rep = run_study004_phase0.remote(max_repairs=max_repairs)
    out_p = Path(__file__).resolve().parent / "study004_phase0_report.json"
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n=== STUDY 004 PHASE 0 COMPLETE ({rep['total_wall_seconds']}s) -> {out_p} ===")
    for arm, st in rep["summary_by_arm"].items():
        if "mean_reward_ALL" in st:
            extra = (
                f" | val_P2={st['valid_P2']} stg={st['stage_counts_P2']} "
                f"| rew_P2={st['mean_reward_P2']:+.3f} rew_ALL={st['mean_reward_ALL']:+.3f} "
                f"| min_dA={st['min_delta_A_pp']:+.2f}pp | rep={st.get('total_repairs_used','-')} | e2e={st['mean_e2e_s']}s"
            )
        else:
            extra = ""
        print(f"  [{arm:38s}] P1={st['micro_P1']:.3f} P2={st['micro_P2']:.3f} ALL={st['micro_ALL']:.3f}{extra}")
    print("\nKey Paired Bootstraps (95% CI):")
    for k, v in rep["paired_bootstrap"].items():
        print(f"  {k:34s}: P2={v['P2']['delta_pp']:+.1f}pp {v['P2']['ci95_pp']} | ALL={v['ALL']['delta_pp']:+.1f}pp {v['ALL']['ci95_pp']}")
