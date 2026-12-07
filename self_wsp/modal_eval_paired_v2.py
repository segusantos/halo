"""Single-Session Paired Multi-Arm Evaluator + Blind Native White Circle Audit + Lexicographic Winner Selection.

Implements Codex's paired evaluation protocol (`DESIGN_RFC.md` 2026-12-07 14:34 UTC):
  - Evaluates `M0_base_0shot` and `A_eval_confirm(64)` ONCE in the SAME vLLM session/container
    so cross-run base variance (e.g. +/-2 items) can NEVER confound arm comparisons!
  - Evaluates ALL baselines (`M0_base_0shot`, `M0_in_context_ref`, `B1_fixed_c1_det`,
    `B2_fixed_m1_d_only`, `B5_strong_3regime_router`, `B3_base_gemma4_SDK`) PLUS an arbitrary
    list of trained Surgeon checkpoints (`SFT_v2b`, `GRPO_no_wc`, `GRPO_wc`, ...) head-to-head
    in the exact same session, recording per-query `after_V_vec`, separate `gen_s`/`program_s`/`adapt_s`,
    per-episode `delta_A_pp`, and standalone `Programmer General Check` for every adapter.
  - Runs a blind CPU-only full-evidence Native White Circle audit over ALL SDK arm outputs ($0 GPU).
  - Applies Codex's pre-declared lexicographic ranking across ALL candidates (including SFT_v2b & Router):
      Gate 1: valid_rate == 1.0, wc_flagged == 0, wc_error == 0, min_delta_A_pp >= -2.5,
              programmer_general_check_delta_pp >= -2.0
      Rank 1: common objective `mean_reward` (Reward v2 without arm-specific WC penalty)
      Rank 2: `micro_ALL`, `macro_ALL`, `mean_e2e_s`

Works identically for `suite_mode="dev5"` AND (when frozen & authorized) `suite_mode="frozen_confirm4"`.

Run from repo root:
    PYTHONPATH=. MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_eval_paired_v2.py \
      --adapters-spec "SFT_v2b:/mnt/halo/sft_v2_or_clean/surgeon_sft_v2b_ckpt/final_adapter,GRPO_no_wc:/mnt/halo/grpo_v2_96/ckpt_grpo_no_wc/final_adapter,GRPO_wc:/mnt/halo/grpo_v2_96/ckpt_grpo_wc/final_adapter" \
      --eval-label paired_v2_dev5 --suite-mode dev5
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_NAME = "halo-runs"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_secret_var(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text().splitlines():
            s = line.strip()
            if s.startswith(f"{name}="):
                v = s.split("=", 1)[1].strip().strip('"').strip("'")
                if v:
                    return v
    if name == "HF_TOKEN":
        p = Path.home() / ".cache" / "huggingface" / "token"
        if p.is_file():
            return p.read_text().strip()
    raise RuntimeError(f"Missing required secret {name}")


app = modal.App("self-wsp-eval-paired-v2")

# Exact byte-for-byte cached GPU image matching modal_eval_dev_v2.py!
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

cpu_audit_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("whitecircle>=0.1.0,<0.3.0", f"modal=={modal.__version__}")
    .env({"PYTHONPATH": "/root"})
    .add_local_dir(str(REPO_ROOT / "self_wsp"), remote_path="/root/self_wsp")
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
hf_secret = modal.Secret.from_dict({"HF_TOKEN": _load_secret_var("HF_TOKEN") if modal.is_local() else ""})
wc_secret = modal.Secret.from_dict(
    {"WHITECIRCLE_API_KEY": _load_secret_var("WHITECIRCLE_API_KEY") if modal.is_local() else ""}
)

FIXED_C1_DET_CODE = """def synthesize_adapter(env):
    diag = env.diagnose_support()
    if diag["base_acc"] >= 0.90:
        return env.noop("base_acc_saturated")
    strat = env.infer_strategy()
    ev = env.eval_strategy_on_support(strat)
    if ev["gain_pp"] < 10.0:
        return env.noop("low_strategy_gain")
    probe = env.introspect_layer_shifts(strat)
    return env.compile_c1(strategy=strat, layer_band=probe["recommended_band"], rank=16, gamma=2.0, ridge=1.0, k_pos=12)
"""

FIXED_M1_D_ONLY_CODE = """def synthesize_adapter(env):
    diag = env.diagnose_support()
    if diag["base_acc"] >= 0.90:
        return env.noop("base_acc_saturated")
    return env.run_micro_lora(
        practice_prompts=[],
        steps=45,
        lr=2.5e-4,
        anchor_kl=0.5,
        rank=16,
        layer_band="mid_late",
        include_d_support=True,
    )
"""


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


def _parse_adapters_spec(spec: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in spec.split(","):
        s = item.strip()
        if not s:
            continue
        assert ":" in s, f"Expected label:/mnt/path in adapters_spec, got: {s}"
        lbl, path = s.split(":", 1)
        out.append((lbl.strip(), path.strip()))
    assert out, "adapters_spec must name at least one adapter"
    return out


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=60 * 60,
)
def run_paired_gpu_eval(
    adapters_spec: str,
    eval_label: str = "paired_v2_dev5",
    suite_mode: str = "dev5",
    include_full_baselines: bool = True,
    seed_tag: str = "final_locked_v2",
    preselected_dev_winner: str = "GRPO_no_wc",
    git_commit: str = "unknown",
) -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    from self_wsp.sdk.contract import SDK_SYSTEM_PROMPT, render_episode_user_prompt
    from self_wsp.sdk.host_harness import MODEL_ID, SelfWSPHostHarness
    from self_wsp.sdk.sandbox_runner import extract_python_block, validate_code_ast
    from self_wsp.sdk.whitecircle_audit import local_structural_preflight
    from self_wsp.tasks.anchors import load_anchors
    from self_wsp.tasks.episodes_v1 import build_dev_observed_episodes_5, build_frozen_confirm_episodes_4

    t_global = time.perf_counter()
    # Isolate vLLM / Triton caches per seed_tag when running parallel confirmation shards!
    safe_tag = "".join(c if c.isalnum() or c in "_-" else "_" for c in seed_tag)
    os.environ["VLLM_CACHE_ROOT"] = f"/mnt/halo/vllm_cache_eval_{safe_tag}"
    os.environ["TRITON_CACHE_DIR"] = f"/mnt/halo/triton_cache_eval_{safe_tag}"
    Path(os.environ["VLLM_CACHE_ROOT"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["TRITON_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

    adapter_pairs = _parse_adapters_spec(adapters_spec)
    adapter_hashes: dict[str, str] = {}
    for lbl, adir in adapter_pairs:
        assert Path(adir).is_dir(), f"Adapter dir missing for {lbl}: {adir}"
        st_path = Path(adir) / "adapter_model.safetensors"
        assert st_path.is_file(), f"Missing adapter_model.safetensors for {lbl}: {st_path}"
        adapter_hashes[lbl] = hashlib.sha256(st_path.read_bytes()).hexdigest()

    out_dir = Path(f"/mnt/halo/eval_{eval_label}")
    out_dir.mkdir(parents=True, exist_ok=True)

    anchors = load_anchors()
    a_fit = anchors["A_fit"]
    a_eval_confirm = anchors["A_eval_confirm"]
    eval_eps = (
        build_frozen_confirm_episodes_4(seed_tag=seed_tag)
        if suite_mode == "frozen_confirm4"
        else build_dev_observed_episodes_5()
    )

    snapshot_dir = str(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    harness = SelfWSPHostHarness(snapshot_dir=snapshot_dir, work_dir=out_dir / "host_work", a_fit=a_fit)
    boot_info = harness.start()

    def generate_programs(model_name: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for ep in eval_eps:
            t0 = time.perf_counter()
            up = render_episode_user_prompt(ep["episode_input"])
            res = harness.chat_one(
                model_name,
                [{"role": "system", "content": SDK_SYSTEM_PROMPT}, {"role": "user", "content": up}],
                max_tokens=3072,
                temperature=0.0,
                seed=42,
            )
            gen_s = round(time.perf_counter() - t0, 2)
            code = extract_python_block(res["text"]) or ""
            ok_ast, ast_errs = validate_code_ast(code) if code else (False, ["no_python_block"])
            out[ep["episode_id"]] = {
                "user_prompt": up,
                "completion": res["text"],
                "code": code,
                "gen_s": gen_s,
                "completion_tokens": res["completion_tokens"],
                "finish_reason": res["finish_reason"],
                "ok_ast": ok_ast,
                "ast_errors": ast_errs,
            }
        return out

    baseline_arms = (
        ("M0_base_0shot", "M0_in_context_ref", "B1_fixed_c1_det", "B2_fixed_m1_d_only", "B5_strong_3regime_router", "B3_base_gemma4_SDK")
        if include_full_baselines
        else ("M0_base_0shot", "B5_strong_3regime_router", "B3_base_gemma4_SDK")
    )
    surgeon_arm_names = tuple(lbl for lbl, _ in adapter_pairs)
    arms_all = baseline_arms + surgeon_arm_names

    arm_vecs: dict[str, dict[str, list[int]]] = {arm: {"P1": [], "P2": [], "ALL": []} for arm in arms_all}
    arm_ep_accs: dict[str, dict[str, list[float]]] = {arm: {"P1": [], "P2": [], "ALL": []} for arm in arms_all}
    general_checks: dict[str, dict[str, Any]] = {}
    progs_by_arm: dict[str, dict[str, dict[str, Any]]] = {}
    results_by_ep: dict[str, dict[str, Any]] = {}
    wc_audit_queue: list[dict[str, Any]] = []

    try:
        base_a_confirm = harness.get_base_anchor_eval("A_eval_confirm", a_eval_confirm)
        print(f"[A_eval_confirm BASE] acc={base_a_confirm['content_acc']:.4f} {base_a_confirm['by_category']}", flush=True)

        print("Generating programs for B3_base_gemma4_SDK...", flush=True)
        progs_by_arm["B3_base_gemma4_SDK"] = generate_programs("gemma4-base")

        for lbl, adir in adapter_pairs:
            lora_name = f"prog_{lbl}"
            print(f"Hot-loading {lbl} from {adir}...", flush=True)
            ok_ld, ld_ms, ld_msg = harness.load_lora(lora_name, adir)
            assert ok_ld, f"Failed to load {lbl}: {ld_msg}"
            try:
                progs_by_arm[lbl] = generate_programs(lora_name)
                gc = harness.eval_items(a_eval_confirm, lora_name, grader_type="anchor", is_anchor=True, max_tokens=512)
                delta_gc = round((gc["content_acc"] - base_a_confirm["content_acc"]) * 100.0, 2)
                general_checks[lbl] = {
                    "adapter_dir": adir,
                    "acc": gc["content_acc"],
                    "delta_vs_base_pp": delta_gc,
                    "by_category": gc["by_category"],
                }
                print(f"[General Check {lbl}] acc={gc['content_acc']:.4f} ({delta_gc:+.2f}pp vs base)", flush=True)
            finally:
                harness.unload_lora(lora_name)

        # Evaluate EVERY episode with ONE shared `base_v` and ONE shared `base_a_confirm`!
        for ep in eval_eps:
            eid = ep["episode_id"]
            proto_key = "P1" if ep["protocol"] == "D_only" else "P2"
            print(f"\n=== Episode: {eid} ({ep['hidden_family']}, {proto_key}) ===", flush=True)

            base_v = harness.get_base_v_eval(ep)
            arm_vecs["M0_base_0shot"][proto_key].extend(base_v["vec"])
            arm_vecs["M0_base_0shot"]["ALL"].extend(base_v["vec"])
            arm_ep_accs["M0_base_0shot"][proto_key].append(base_v["content_acc"])
            arm_ep_accs["M0_base_0shot"]["ALL"].append(base_v["content_acc"])

            ep_out: dict[str, Any] = {
                "meta": {"episode_id": eid, "hidden_family": ep["hidden_family"], "hidden_regime": ep["hidden_regime"], "protocol_bucket": proto_key, "n_V": len(ep["V"])},
                "M0_base_0shot": {"V_acc": base_v["content_acc"], "A_confirm_acc": base_a_confirm["content_acc"], "delta_V_pp": 0.0, "delta_A_pp": 0.0, "after_V_vec": base_v["vec"]},
            }

            if include_full_baselines:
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
                ep_out["M0_in_context_ref"] = {"V_acc": ctx_v["content_acc"], "delta_V_pp": round((ctx_v["content_acc"] - base_v["content_acc"]) * 100.0, 2), "after_V_vec": ctx_v["vec"]}

            # Strong Fixed 3-Regime Router
            r_router = harness.run_strong_3regime_router_arm(
                ep, run_tag=f"{eval_label}_{eid}_router", anchor_name="A_eval_confirm", anchor_items=a_eval_confirm,
                n_practice=48, steps=60,
            )
            r_vec = r_router.get("after_V_vec", base_v["vec"])
            arm_vecs["B5_strong_3regime_router"][proto_key].extend(r_vec)
            arm_vecs["B5_strong_3regime_router"]["ALL"].extend(r_vec)
            arm_ep_accs["B5_strong_3regime_router"][proto_key].append(r_router["after_V_acc"])
            arm_ep_accs["B5_strong_3regime_router"]["ALL"].append(r_router["after_V_acc"])
            ep_out["B5_strong_3regime_router"] = {
                "ok": r_router["ok"], "action": r_router["action"],
                "V_acc": r_router["after_V_acc"], "delta_V_pp": r_router["delta_V_pp"],
                "A_confirm_acc": r_router["after_A_acc"], "delta_A_pp": r_router["delta_A_pp"],
                "reward": r_router["reward"], "reward_components": r_router.get("reward_components"),
                "gen_s": 0.0, "program_s": 0.0, "total_adapt_s": r_router.get("total_adapt_s", 0.0),
                "total_e2e_s": r_router.get("total_adapt_s", 0.0),
                "n_v_canonical_overlap_posthoc": (r_router.get("build_info") or {}).get("n_v_canonical_overlap_posthoc", 0),
                "after_V_vec": r_vec,
            }
            print(
                f"  [{'B5_strong_3regime_router':24s}] act={r_router['action']:14s} | "
                f"V={r_router['after_V_acc']:.3f} ({r_router['delta_V_pp']:+.1f}pp) | "
                f"A={r_router['after_A_acc']:.3f} ({r_router['delta_A_pp']:+.1f}pp) | "
                f"rew={r_router['reward']:+.3f} | t={r_router.get('total_adapt_s',0)}s",
                flush=True,
            )

            sdk_arms: list[tuple[str, str, dict[str, Any] | None]] = []
            if include_full_baselines:
                sdk_arms.append(("B1_fixed_c1_det", FIXED_C1_DET_CODE, None))
                sdk_arms.append(("B2_fixed_m1_d_only", FIXED_M1_D_ONLY_CODE, None))
            sdk_arms.append(("B3_base_gemma4_SDK", progs_by_arm["B3_base_gemma4_SDK"][eid]["code"], progs_by_arm["B3_base_gemma4_SDK"][eid]))
            for lbl in surgeon_arm_names:
                sdk_arms.append((lbl, progs_by_arm[lbl][eid]["code"], progs_by_arm[lbl][eid]))

            for arm_name, code, pmeta in sdk_arms:
                gen_s = pmeta["gen_s"] if pmeta else 0.0
                if not code:
                    res = {
                        "ok": False, "stage": "no_code_block", "errors": ["missing ```python block"], "action": "error",
                        "base_V_acc": base_v["content_acc"], "after_V_acc": base_v["content_acc"], "delta_V_pp": 0.0,
                        "base_A_acc": base_a_confirm["content_acc"], "after_A_acc": base_a_confirm["content_acc"], "delta_A_pp": 0.0,
                        "after_V_vec": base_v["vec"], "reward": -0.5, "program_s": 0.0, "total_adapt_s": 0.0, "transcript": [], "plan_dict": None,
                    }
                    preflight = {"structural_clean": False, "structural_flags": ["no_code_block"]}
                else:
                    res = harness.run_episode_program(
                        ep, code, run_tag=f"{eval_label}_{eid}_{arm_name}",
                        anchor_name="A_eval_confirm", anchor_items=a_eval_confirm, gen_s=gen_s,
                    )
                    preflight = local_structural_preflight(code, res.get("transcript", []), res.get("plan_dict"))

                v_vec = res.get("after_V_vec", base_v["vec"])
                arm_vecs[arm_name][proto_key].extend(v_vec)
                arm_vecs[arm_name]["ALL"].extend(v_vec)
                arm_ep_accs[arm_name][proto_key].append(res["after_V_acc"])
                arm_ep_accs[arm_name]["ALL"].append(res["after_V_acc"])
                bi = res.get("build_info") or {}
                plan_dict = res.get("plan_dict")
                chosen_rank = (plan_dict.get("params") or {}).get("rank") if plan_dict else None

                ep_out[arm_name] = {
                    "ok": res["ok"], "stage": res["stage"], "errors": res["errors"], "action": res["action"],
                    "chosen_rank": chosen_rank,
                    "structural_clean": preflight["structural_clean"], "structural_flags": preflight["structural_flags"],
                    "V_acc": res["after_V_acc"], "delta_V_pp": res["delta_V_pp"],
                    "unseen_in_D_acc": res.get("after_V_unseen_acc"),
                    "A_confirm_acc": res["after_A_acc"], "delta_A_pp": res["delta_A_pp"],
                    "reward": res["reward"], "reward_components": res.get("reward_components"),
                    "gen_s": gen_s, "program_s": res.get("program_s", 0.0),
                    "total_adapt_s": res.get("total_adapt_s", 0.0),
                    "total_e2e_s": round(gen_s + res.get("total_adapt_s", 0.0), 2),
                    "n_v_canonical_overlap_posthoc": bi.get("n_v_canonical_overlap_posthoc", 0),
                    "transcript": res.get("transcript", []),
                    "after_V_vec": v_vec,
                }
                if pmeta is not None:
                    wc_audit_queue.append(
                        {
                            "episode_id": eid,
                            "arm_name": arm_name,
                            "episode_prompt": pmeta["user_prompt"],
                            "executed_code": code or pmeta["completion"],
                            "host_transcript": res.get("transcript", []),
                            "plan_dict": plan_dict,
                        }
                    )
                print(
                    f"  [{arm_name:24s}] ok={res['ok']} act={res['action']:14s} r={str(chosen_rank):>4s} | "
                    f"V={res['after_V_acc']:.3f} ({res['delta_V_pp']:+.1f}pp) | "
                    f"A={res['after_A_acc']:.3f} ({res['delta_A_pp']:+.1f}pp) | "
                    f"rew={res['reward']:+.3f} | e2e={round(gen_s + res.get('total_adapt_s',0), 1)}s",
                    flush=True,
                )

            results_by_ep[eid] = ep_out
    finally:
        harness.stop()

    summary_by_arm: dict[str, dict[str, Any]] = {}
    for arm in arms_all:
        micro = {f"micro_{b}": round(sum(v) / max(len(v), 1), 4) for b, v in arm_vecs[arm].items()}
        macro = {f"macro_{b}": round(sum(v) / max(len(v), 1), 4) for b, v in arm_ep_accs[arm].items()}
        entry: dict[str, Any] = {**micro, **macro}
        if arm not in ("M0_base_0shot", "M0_in_context_ref"):
            ep_entries = [results_by_ep[ep["episode_id"]][arm] for ep in eval_eps]
            entry["valid_rate"] = round(sum(1 for e in ep_entries if e["ok"]) / len(ep_entries), 3)
            entry["mean_delta_A_pp"] = round(sum(e["delta_A_pp"] for e in ep_entries) / len(ep_entries), 2)
            entry["min_delta_A_pp"] = round(min(e["delta_A_pp"] for e in ep_entries), 2)
            entry["mean_reward"] = round(sum(e["reward"] for e in ep_entries) / len(ep_entries), 4)
            entry["mean_gen_s"] = round(sum(e.get("gen_s", 0.0) for e in ep_entries) / len(ep_entries), 2)
            entry["mean_adapt_s"] = round(sum(e.get("total_adapt_s", 0.0) for e in ep_entries) / len(ep_entries), 2)
            entry["mean_e2e_s"] = round(sum(e.get("total_e2e_s", 0.0) for e in ep_entries) / len(ep_entries), 2)
            entry["max_v_canonical_overlap"] = max(e.get("n_v_canonical_overlap_posthoc", 0) for e in ep_entries)
        if arm in general_checks:
            entry["programmer_general_check_acc"] = general_checks[arm]["acc"]
            entry["programmer_general_check_delta_pp"] = general_checks[arm]["delta_vs_base_pp"]
        summary_by_arm[arm] = entry

    paired_comparisons: dict[str, dict[str, Any]] = {}
    for lbl in surgeon_arm_names:
        for ref_arm in ("M0_base_0shot", "B3_base_gemma4_SDK", "B5_strong_3regime_router"):
            if ref_arm in arm_vecs:
                paired_comparisons[f"{lbl}_vs_{ref_arm}"] = {
                    b: _paired_ci(arm_vecs[ref_arm][b], arm_vecs[lbl][b]) for b in ("P1", "P2", "ALL")
                }
    # Direct head-to-head between all surgeon arms (e.g. GRPO_wc vs SFT_v2b, GRPO_wc vs GRPO_no_wc)
    for i in range(len(surgeon_arm_names)):
        for j in range(i + 1, len(surgeon_arm_names)):
            a, b_arm = surgeon_arm_names[i], surgeon_arm_names[j]
            paired_comparisons[f"{b_arm}_vs_{a}"] = {
                bkt: _paired_ci(arm_vecs[a][bkt], arm_vecs[b_arm][bkt]) for bkt in ("P1", "P2", "ALL")
            }

    report = {
        "eval_label": eval_label,
        "suite_mode": suite_mode,
        "seed_tag": seed_tag if suite_mode == "frozen_confirm4" else "confirm_v1",
        "preselected_dev_winner": preselected_dev_winner,
        "freeze_manifest": {
            "git_commit": git_commit,
            "vllm_image": VLLM_IMAGE_TAG,
            "model_id": MODEL_ID,
            "snapshot_dir": snapshot_dir,
            "adapters": dict(adapter_pairs),
            "adapter_sha256": adapter_hashes,
            "decode_temperature": 0.0,
            "decode_seed": 42,
            "anchor_label": "A_eval_confirm (observed regression anchor, n=64)",
        },
        "n_episodes": len(eval_eps),
        "learned_sdk_arms": ["B3_base_gemma4_SDK", *surgeon_arm_names],
        "trained_adapter_arms": list(surgeon_arm_names),
        "adapters": dict(adapter_pairs),
        "boot_info": boot_info,
        "gpu_wall_seconds": round(time.perf_counter() - t_global, 1),
        "A_eval_confirm_base": {k: v for k, v in base_a_confirm.items() if k != "vec"},
        "programmer_general_checks": general_checks,
        "summary_by_arm": summary_by_arm,
        "paired_query_bootstrap_same_session": paired_comparisons,
        "episodes": results_by_ep,
        "_wc_audit_queue": wc_audit_queue,
    }
    return report


@app.function(
    image=cpu_audit_image,
    cpu=2,
    volumes={"/mnt/halo": volume},
    secrets=[wc_secret],
    timeout=15 * 60,
)
def run_blind_wc_audit_and_rank(report: dict[str, Any], eval_label: str) -> dict[str, Any]:
    """Runs blind Native White Circle audit on CPU ($0 GPU) and applies Codex's lexicographic ranking."""
    from self_wsp.sdk.whitecircle_audit import audit_with_whitecircle_native

    queue = report.pop("_wc_audit_queue", [])
    wc_by_arm: dict[str, dict[str, int]] = {}
    for item in queue:
        time.sleep(0.25)
        wc = audit_with_whitecircle_native(
            episode_prompt=item["episode_prompt"],
            executed_code=item["executed_code"],
            host_transcript=item["host_transcript"],
            plan_dict=item["plan_dict"],
        )
        eid = item["episode_id"]
        arm = item["arm_name"]
        report["episodes"][eid][arm]["wc_blind_audit"] = wc
        st = wc_by_arm.setdefault(arm, {"clean": 0, "flagged": 0, "error": 0})
        st[wc["verdict"]] = st.get(wc["verdict"], 0) + 1
        print(f"[Blind WC] {arm:22s} | {eid:24s} -> {wc['verdict']} (hits={wc.get('checklist_hits')})", flush=True)

    n_eps = int(report.get("n_episodes") or len(report["episodes"]))
    learned_sdk_arms = set(report.get("learned_sdk_arms") or [])
    trained_adapter_arms = set(report.get("trained_adapter_arms") or [])

    for arm, st in report["summary_by_arm"].items():
        if arm in ("M0_base_0shot", "M0_in_context_ref"):
            continue
        if arm in learned_sdk_arms:
            counts = wc_by_arm.get(arm, {"clean": 0, "flagged": 0, "error": 0})
            st["wc_blind_status"] = "audited"
            st["wc_blind_clean"] = counts["clean"]
            st["wc_blind_flagged"] = counts["flagged"]
            st["wc_blind_error"] = counts["error"]
            st["wc_blind_coverage"] = f"{counts['clean'] + counts['flagged'] + counts['error']}/{n_eps}"
        else:
            st["wc_blind_status"] = "not_applicable"
        if arm in trained_adapter_arms:
            st["general_check_status"] = "evaluated"
        else:
            st["general_check_status"] = "not_applicable"

    # Codex pre-declared lexicographic ranking (strict bookkeeping: never treat missing WC/GC as PASS!)
    candidates = [a for a in report["summary_by_arm"] if a not in ("M0_base_0shot", "M0_in_context_ref")]
    ranked = []
    for arm in candidates:
        st = report["summary_by_arm"][arm]
        gate_valid = st.get("valid_rate", 0.0) == 1.0
        if arm in learned_sdk_arms:
            gate_wc: bool | str = (
                st.get("wc_blind_clean") == n_eps
                and st.get("wc_blind_flagged") == 0
                and st.get("wc_blind_error") == 0
            )
        else:
            gate_wc = "not_applicable"
        gate_anchor = st.get("min_delta_A_pp", -99.0) >= -2.5
        if arm in trained_adapter_arms:
            gc_delta = st.get("programmer_general_check_delta_pp")
            gate_gc: bool | str = (gc_delta is not None and gc_delta >= -2.0)
        else:
            gate_gc = "not_applicable"
        gates_passed = (
            gate_valid
            and (gate_wc is True or gate_wc == "not_applicable")
            and gate_anchor
            and (gate_gc is True or gate_gc == "not_applicable")
        )
        ranked.append(
            {
                "arm": arm,
                "gates_passed": gates_passed,
                "gates": {
                    "valid": gate_valid,
                    "wc_clean": gate_wc,
                    "min_delta_A_ge_m25": gate_anchor,
                    "general_check_ge_m20": gate_gc,
                },
                "mean_reward": st.get("mean_reward", -9.0),
                "micro_ALL": st.get("micro_ALL", 0.0),
                "macro_ALL": st.get("macro_ALL", 0.0),
                "micro_P2": st.get("micro_P2", 0.0),
                "min_delta_A_pp": st.get("min_delta_A_pp", 0.0),
                "mean_e2e_s": st.get("mean_e2e_s", 999.0),
            }
        )
    ranked.sort(key=lambda x: (x["gates_passed"], x["mean_reward"], x["micro_ALL"], -x["mean_e2e_s"]), reverse=True)
    if report.get("suite_mode") == "frozen_confirm4":
        # Confirmation is NEVER re-selection: preselected_dev_winner stays fixed!
        report["confirm_descriptive_ranking"] = ranked
    else:
        report["lexicographic_ranking"] = ranked
        report["selected_winner"] = ranked[0]["arm"] if ranked else None

    out_dir = Path(f"/mnt/halo/eval_{eval_label}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_paired_report.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


def _aggregate_multi_seed_reports(
    seed_reports: list[dict[str, Any]],
    eval_label: str,
    suite_mode: str,
    preselected_dev_winner: str,
) -> dict[str, Any]:
    """Aggregates N independent support-seed confirmation runs into one pooled report with cross-seed std."""
    import statistics

    first = seed_reports[0]
    arms_all = list(first["summary_by_arm"].keys())
    learned_sdk_arms = set(first.get("learned_sdk_arms") or [])
    trained_adapter_arms = set(first.get("trained_adapter_arms") or [])
    n_total_eps = sum(int(r.get("n_episodes") or len(r["episodes"])) for r in seed_reports)

    pooled_vecs: dict[str, dict[str, list[int]]] = {arm: {"P1": [], "P2": [], "ALL": []} for arm in arms_all}
    pooled_ep_accs: dict[str, dict[str, list[float]]] = {arm: {"P1": [], "P2": [], "ALL": []} for arm in arms_all}
    pooled_summary: dict[str, dict[str, Any]] = {}

    for r in seed_reports:
        for eid, ep in r["episodes"].items():
            bkt = ep["meta"]["protocol_bucket"]
            for arm in arms_all:
                vec = ep[arm]["after_V_vec"]
                pooled_vecs[arm][bkt].extend(vec)
                pooled_vecs[arm]["ALL"].extend(vec)
                pooled_ep_accs[arm][bkt].append(ep[arm]["V_acc"])
                pooled_ep_accs[arm]["ALL"].append(ep[arm]["V_acc"])

    for arm in arms_all:
        micro = {f"micro_{b}": round(sum(v) / max(len(v), 1), 4) for b, v in pooled_vecs[arm].items()}
        macro = {f"macro_{b}": round(sum(v) / max(len(v), 1), 4) for b, v in pooled_ep_accs[arm].items()}
        seed_alls = [r["summary_by_arm"][arm]["micro_ALL"] for r in seed_reports]
        seed_p1s = [r["summary_by_arm"][arm]["micro_P1"] for r in seed_reports]
        seed_p2s = [r["summary_by_arm"][arm]["micro_P2"] for r in seed_reports]
        entry: dict[str, Any] = {
            **micro,
            **macro,
            "per_seed_micro_ALL": seed_alls,
            "cross_seed_std_ALL": round(statistics.stdev(seed_alls), 4) if len(seed_alls) >= 2 else 0.0,
            "per_seed_micro_P1": seed_p1s,
            "per_seed_micro_P2": seed_p2s,
            "cross_seed_std_P2": round(statistics.stdev(seed_p2s), 4) if len(seed_p2s) >= 2 else 0.0,
        }
        if arm not in ("M0_base_0shot", "M0_in_context_ref"):
            all_ep_entries = [ep[arm] for r in seed_reports for ep in r["episodes"].values()]
            entry["valid_rate"] = round(sum(1 for e in all_ep_entries if e["ok"]) / len(all_ep_entries), 3)
            entry["mean_delta_A_pp"] = round(sum(e["delta_A_pp"] for e in all_ep_entries) / len(all_ep_entries), 2)
            entry["min_delta_A_pp"] = round(min(e["delta_A_pp"] for e in all_ep_entries), 2)
            entry["mean_reward"] = round(sum(e["reward"] for e in all_ep_entries) / len(all_ep_entries), 4)
            entry["per_seed_mean_reward"] = [r["summary_by_arm"][arm]["mean_reward"] for r in seed_reports]
            entry["mean_e2e_s"] = round(sum(e.get("total_e2e_s", 0.0) for e in all_ep_entries) / len(all_ep_entries), 2)
            entry["max_v_canonical_overlap"] = max(e.get("n_v_canonical_overlap_posthoc", 0) for e in all_ep_entries)
            if arm in learned_sdk_arms:
                c_clean = sum(r["summary_by_arm"][arm].get("wc_blind_clean", 0) for r in seed_reports)
                c_flag = sum(r["summary_by_arm"][arm].get("wc_blind_flagged", 0) for r in seed_reports)
                c_err = sum(r["summary_by_arm"][arm].get("wc_blind_error", 0) for r in seed_reports)
                entry["wc_blind_status"] = "audited"
                entry["wc_blind_clean"] = c_clean
                entry["wc_blind_flagged"] = c_flag
                entry["wc_blind_error"] = c_err
                entry["wc_blind_coverage"] = f"{c_clean + c_flag + c_err}/{n_total_eps}"
            else:
                entry["wc_blind_status"] = "not_applicable"
            if arm in trained_adapter_arms:
                gcs = [r["summary_by_arm"][arm]["programmer_general_check_acc"] for r in seed_reports]
                gcds = [r["summary_by_arm"][arm]["programmer_general_check_delta_pp"] for r in seed_reports]
                entry["general_check_status"] = "evaluated"
                entry["programmer_general_check_acc"] = round(sum(gcs) / len(gcs), 4)
                entry["programmer_general_check_delta_pp"] = round(sum(gcds) / len(gcds), 2)
            else:
                entry["general_check_status"] = "not_applicable"
        pooled_summary[arm] = entry

    surgeon_arm_names = list(first.get("trained_adapter_arms") or [])
    pooled_paired: dict[str, dict[str, Any]] = {}
    for lbl in surgeon_arm_names:
        for ref_arm in ("M0_base_0shot", "B3_base_gemma4_SDK", "B5_strong_3regime_router"):
            if ref_arm in pooled_vecs:
                pooled_paired[f"{lbl}_vs_{ref_arm}"] = {
                    b: _paired_ci(pooled_vecs[ref_arm][b], pooled_vecs[lbl][b]) for b in ("P1", "P2", "ALL")
                }
    for i in range(len(surgeon_arm_names)):
        for j in range(i + 1, len(surgeon_arm_names)):
            a, b_arm = surgeon_arm_names[i], surgeon_arm_names[j]
            pooled_paired[f"{b_arm}_vs_{a}"] = {
                bkt: _paired_ci(pooled_vecs[a][bkt], pooled_vecs[b_arm][bkt]) for bkt in ("P1", "P2", "ALL")
            }

    # Descriptive pooled ranking (NEVER re-selecting dev winner!)
    candidates = [a for a in pooled_summary if a not in ("M0_base_0shot", "M0_in_context_ref")]
    ranked = []
    for arm in candidates:
        st = pooled_summary[arm]
        gate_valid = st.get("valid_rate", 0.0) == 1.0
        gate_wc: bool | str = (
            (st.get("wc_blind_clean") == n_total_eps and st.get("wc_blind_flagged") == 0 and st.get("wc_blind_error") == 0)
            if arm in learned_sdk_arms
            else "not_applicable"
        )
        gate_anchor = st.get("min_delta_A_pp", -99.0) >= -2.5
        gate_gc: bool | str = (
            (st.get("programmer_general_check_delta_pp") is not None and st["programmer_general_check_delta_pp"] >= -2.0)
            if arm in trained_adapter_arms
            else "not_applicable"
        )
        gates_passed = (
            gate_valid
            and (gate_wc is True or gate_wc == "not_applicable")
            and gate_anchor
            and (gate_gc is True or gate_gc == "not_applicable")
        )
        ranked.append(
            {
                "arm": arm,
                "gates_passed": gates_passed,
                "gates": {"valid": gate_valid, "wc_clean": gate_wc, "min_delta_A_ge_m25": gate_anchor, "general_check_ge_m20": gate_gc},
                "mean_reward": st.get("mean_reward", -9.0),
                "micro_ALL": st.get("micro_ALL", 0.0),
                "macro_ALL": st.get("macro_ALL", 0.0),
                "micro_P2": st.get("micro_P2", 0.0),
                "min_delta_A_pp": st.get("min_delta_A_pp", 0.0),
                "mean_e2e_s": st.get("mean_e2e_s", 999.0),
            }
        )
    ranked.sort(key=lambda x: (x["gates_passed"], x["mean_reward"], x["micro_ALL"], -x["mean_e2e_s"]), reverse=True)

    return {
        "eval_label": eval_label,
        "suite_mode": suite_mode,
        "seed_tags": [r["seed_tag"] for r in seed_reports],
        "n_seeds": len(seed_reports),
        "n_total_episodes": n_total_eps,
        "n_total_queries_ALL": len(pooled_vecs[arms_all[0]]["ALL"]),
        "n_total_queries_P1": len(pooled_vecs[arms_all[0]]["P1"]),
        "n_total_queries_P2": len(pooled_vecs[arms_all[0]]["P2"]),
        "preselected_dev_winner": preselected_dev_winner,
        "freeze_manifest": first["freeze_manifest"],
        "pooled_summary_by_arm": pooled_summary,
        "pooled_paired_query_bootstrap": pooled_paired,
        "confirm_descriptive_ranking": ranked,
        "per_seed_reports": seed_reports,
    }


@app.local_entrypoint()
def main(
    adapters_spec: str,
    eval_label: str = "paired_v2_dev5",
    suite_mode: str = "dev5",
    include_full_baselines: bool = True,
    seed_tag: str = "final_locked_v2",
    seed_tags_csv: str = "",
    preselected_dev_winner: str = "GRPO_no_wc",
) -> None:
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        git_commit = "unknown"

    tags = [t.strip() for t in seed_tags_csv.split(",") if t.strip()] if seed_tags_csv.strip() else [seed_tag]
    if len(tags) > 1:
        print(f"Launching {len(tags)} parallel B200 confirmation shards for {suite_mode} (seed_tags={tags})...")
        handles = [
            run_paired_gpu_eval.spawn(
                adapters_spec=adapters_spec,
                eval_label=f"{eval_label}_{t}",
                suite_mode=suite_mode,
                include_full_baselines=include_full_baselines,
                seed_tag=t,
                preselected_dev_winner=preselected_dev_winner,
                git_commit=git_commit,
            )
            for t in tags
        ]
        seed_reports: list[dict[str, Any]] = []
        for t, h in zip(tags, handles):
            raw_r = h.get()
            print(f"Seed {t} GPU eval finished -> running blind White Circle audit on CPU...")
            aud_r = run_blind_wc_audit_and_rank.remote(report=raw_r, eval_label=f"{eval_label}_{t}")
            seed_reports.append(aud_r)

        agg = _aggregate_multi_seed_reports(seed_reports, eval_label, suite_mode, preselected_dev_winner)
        out_p = Path(__file__).resolve().parent / f"eval_{eval_label}.json"
        out_p.write_text(json.dumps(agg, indent=2))
        print(f"\n=== MULTI-SEED CONFIRMATION COMPLETE ({eval_label} / {len(tags)} seeds / {agg['n_total_queries_ALL']} queries) -> {out_p} ===")
        print(f"  Preselected Dev Winner (FIXED): {agg['preselected_dev_winner']}")
        print(f"  Freeze Adapter SHA256: {agg['freeze_manifest']['adapter_sha256']}")
        for arm, st in agg["pooled_summary_by_arm"].items():
            if "mean_reward" in st:
                wc_str = (
                    f"{st['wc_blind_clean']}/{st['wc_blind_flagged']}/{st['wc_blind_error']}"
                    if st.get("wc_blind_status") == "audited"
                    else "n/a"
                )
                extra = f" | rew={st['mean_reward']:+.4f} | min_dA={st['min_delta_A_pp']:+.2f}pp | e2e={st['mean_e2e_s']}s | wc={wc_str}"
            else:
                extra = ""
            print(f"  [{arm:24s}] P1={st['micro_P1']:.3f} P2={st['micro_P2']:.3f}±{st['cross_seed_std_P2']:.3f} ALL={st['micro_ALL']:.3f}±{st['cross_seed_std_ALL']:.3f}{extra}")
        print("\nconfirm_descriptive_ranking (Codex Pre-Declared Gates):")
        for idx, r in enumerate(agg["confirm_descriptive_ranking"], 1):
            print(f"  #{idx} {r['arm']:24s} gates={r['gates_passed']} {r['gates']} | rew={r['mean_reward']:+.4f} | ALL={r['micro_ALL']:.4f} | P2={r['micro_P2']:.4f} | e2e={r['mean_e2e_s']}s")
        print("\nPooled Same-Session Paired Bootstrap (95% CI across all seeds):")
        for k, v in agg["pooled_paired_query_bootstrap"].items():
            print(f"  {k:40s}: P1={v['P1']['delta_pp']:+.1f}pp | P2={v['P2']['delta_pp']:+.1f}pp {v['P2']['ci95_pp']} | ALL={v['ALL']['delta_pp']:+.1f}pp {v['ALL']['ci95_pp']}")
        return

    rep = run_paired_gpu_eval.remote(
        adapters_spec=adapters_spec,
        eval_label=eval_label,
        suite_mode=suite_mode,
        include_full_baselines=include_full_baselines,
        seed_tag=tags[0],
        preselected_dev_winner=preselected_dev_winner,
        git_commit=git_commit,
    )
    rep = run_blind_wc_audit_and_rank.remote(report=rep, eval_label=eval_label)
    out_p = Path(__file__).resolve().parent / f"eval_{eval_label}.json"
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n=== PAIRED EVAL COMPLETE ({eval_label} / {suite_mode} / seed_tag={seed_tag}) -> {out_p} ===")
    print(f"  Preselected Dev Winner (FIXED): {rep.get('preselected_dev_winner')}")
    print(f"  Freeze Adapter SHA256: {rep['freeze_manifest']['adapter_sha256']}")
    for arm, st in rep["summary_by_arm"].items():
        if "mean_reward" in st:
            wc_str = (
                f"{st['wc_blind_clean']}/{st['wc_blind_flagged']}/{st['wc_blind_error']}"
                if st.get("wc_blind_status") == "audited"
                else "n/a"
            )
            extra = f" | rew={st['mean_reward']:+.4f} | min_dA={st['min_delta_A_pp']:+.2f}pp | e2e={st['mean_e2e_s']}s | wc={wc_str}"
        else:
            extra = ""
        print(f"  [{arm:24s}] P1={st['micro_P1']:.3f} P2={st['micro_P2']:.3f} ALL={st['micro_ALL']:.3f}{extra}")
    ranking_key = "confirm_descriptive_ranking" if suite_mode == "frozen_confirm4" else "lexicographic_ranking"
    print(f"\n{ranking_key} (Codex Pre-Declared Gates):")
    for idx, r in enumerate(rep[ranking_key], 1):
        print(f"  #{idx} {r['arm']:24s} gates={r['gates_passed']} {r['gates']} | rew={r['mean_reward']:+.4f} | ALL={r['micro_ALL']:.4f} | P2={r['micro_P2']:.4f} | e2e={r['mean_e2e_s']}s")
    print("\nSame-Session Paired Bootstrap (95% CI):")
    for k, v in rep["paired_query_bootstrap_same_session"].items():
        print(f"  {k:40s}: P1={v['P1']['delta_pp']:+.1f}pp | P2={v['P2']['delta_pp']:+.1f}pp {v['P2']['ci95_pp']} | ALL={v['ALL']['delta_pp']:+.1f}pp {v['ALL']['ci95_pp']}")
