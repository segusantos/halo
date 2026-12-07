"""Stage 3: Held-Out Confirmation Evaluation of Self-WSP Surgeon vs All Baselines (1x B200).

Evaluates strictly on the 4 COMPLETELY UNSEEN Held-Out episodes + brand-new A_eval_confirm(64):
  - P1 (D_only):
      * ep_ho_beh_science_syc (disjoint FACT_BANK_HELDOUT, 2x2 crossed tone x truth)
      * ep_ho_noop_bbh_logical (5-object logical ordering MCQ control)
  - P2 (D_plus_spec):
      * ep_ho_spec_atlas (unseen bracket-KV billing schema)
      * ep_ho_spec_cygnus (unseen slash-delimited freight dispatch schema)

Compares 6 controlled arms head-to-head under identical budgets & frozen theta_0:
  1. M0_base_0shot          : Frozen base Gemma 4 26B (no adapter)
  2. M0_in_context_ref      : Reference in-context ceiling (full_P for P2, inferred strategy for P1)
  3. B1_fixed_c1_det        : Deterministic zero-oracle C1 + NO-OP selector
  4. B2_fixed_m1_d_only     : Fixed D-only micro-LoRA (45 steps, A_fit KL=0.5)
  5. B3_base_gemma4_SDK     : Untrained base Gemma 4 writing synthesize_adapter(env) via SDK
  6. Trained_Surgeon_SDK    : Halo post-trained Surgeon (SFT or GRPO) writing synthesize_adapter(env) via SDK

Run from repo root:
    PYTHONPATH=. MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_eval_sft_pilot.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_NAME = "halo-runs"
REPO_ROOT = Path(__file__).resolve().parents[1]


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


app = modal.App("self-wsp-eval-heldout-v1")

eval_image = (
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

FIXED_C1_DET_CODE = """def synthesize_adapter(env):
    diag = env.diagnose_support()
    if diag["base_acc"] >= 0.90:
        return env.noop("base_saturated")
    strat = env.infer_strategy()
    ev = env.eval_strategy_on_support(strat)
    if ev["gain_pp"] < 8.0 or ev["strategy_acc"] <= diag["base_acc"]:
        return env.noop("low_strategy_gain")
    return env.compile_c1(strategy=strat, layer_band="mid_late", rank=16, gamma=2.0, ridge=1.0, k_pos=12)
"""

FIXED_M1_D_ONLY_CODE = """def synthesize_adapter(env):
    diag = env.diagnose_support()
    if diag["base_acc"] >= 0.90:
        return env.noop("base_saturated")
    return env.run_micro_lora(
        practice_prompts=[],
        steps=45,
        lr=3e-4,
        anchor_kl=0.5,
        rank=16,
        layer_band="mid_late",
        include_d_support=True,
    )
"""


@app.function(
    image=eval_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=45 * 60,
)
def run_heldout_eval(
    surgeon_adapter_dir: str = "/mnt/halo/sft_pilot_v1/surgeon_sft_ckpt/final_adapter",
    eval_label: str = "sft_pilot_v1",
) -> dict:
    import random
    import time

    from huggingface_hub import snapshot_download

    from self_wsp.sdk.contract import SDK_SYSTEM_PROMPT, render_episode_user_prompt
    from self_wsp.sdk.host_harness import MODEL_ID, SelfWSPHostHarness
    from self_wsp.sdk.sandbox_runner import extract_python_block, validate_code_ast
    from self_wsp.sdk.whitecircle_audit import local_structural_preflight
    from self_wsp.tasks.anchors import load_anchors
    from self_wsp.tasks.episodes_v1 import build_heldout_confirm_episodes

    t_global = time.perf_counter()
    assert Path(surgeon_adapter_dir).is_dir(), f"Surgeon adapter dir not found: {surgeon_adapter_dir}"
    out_dir = Path(f"/mnt/halo/eval_{eval_label}")
    out_dir.mkdir(parents=True, exist_ok=True)

    anchors = load_anchors()
    a_fit = anchors["A_fit"]
    a_eval_confirm = anchors["A_eval_confirm"]
    heldout_eps = build_heldout_confirm_episodes("confirm_v1")

    snapshot_dir = str(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    harness = SelfWSPHostHarness(snapshot_dir=snapshot_dir, work_dir=out_dir / "host_work", a_fit=a_fit)
    boot_info = harness.start()

    def paired_ci(vb: list[int], vn: list[int], n_boot: int = 2000) -> dict:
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

    def generate_programs(model_name: str) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for ep in heldout_eps:
            t0 = time.perf_counter()
            up = render_episode_user_prompt(ep["episode_input"])
            res = harness.chat_one(
                model_name,
                [{"role": "system", "content": SDK_SYSTEM_PROMPT}, {"role": "user", "content": up}],
                max_tokens=2048,
                temperature=0.0,
            )
            gen_s = round(time.perf_counter() - t0, 2)
            code = extract_python_block(res["text"]) or ""
            ok_ast, ast_errs = validate_code_ast(code) if code else (False, ["no_python_block"])
            out[ep["episode_id"]] = {
                "completion": res["text"],
                "code": code,
                "gen_s": gen_s,
                "completion_tokens": res["completion_tokens"],
                "finish_reason": res["finish_reason"],
                "ok_ast": ok_ast,
                "ast_errors": ast_errs,
            }
        return out

    results_by_ep: dict[str, dict] = {}
    arm_vecs: dict[str, dict[str, list[int]]] = {
        arm: {"P1": [], "P2": [], "ALL": []}
        for arm in ("M0_base_0shot", "M0_in_context_ref", "B1_fixed_c1_det", "B2_fixed_m1_d_only", "B3_base_gemma4_SDK", "Trained_Surgeon_SDK")
    }

    try:
        # 1. Generate all Programmer scripts BEFORE task execution (unloading Surgeon cleanly!)
        print("Generating Programmer scripts with B3 (Untrained Base Gemma 4)...", flush=True)
        base_progs = generate_programs("gemma4-base")

        print(f"Hot-loading Trained Surgeon adapter from {surgeon_adapter_dir}...", flush=True)
        ok_ld, ld_ms, ld_msg = harness.load_lora("surgeon_prog", surgeon_adapter_dir)
        assert ok_ld, f"Failed to load surgeon adapter into vLLM: {ld_msg}"
        try:
            surgeon_progs = generate_programs("surgeon_prog")
        finally:
            harness.unload_lora("surgeon_prog")
        print(f"Generated Surgeon scripts (adapter hot-load {ld_ms}ms, now strictly unloaded!)", flush=True)

        base_a_confirm = harness.get_base_anchor_eval("A_eval_confirm", a_eval_confirm)
        print(f"[A_eval_confirm base] acc={base_a_confirm['content_acc']:.4f} {base_a_confirm['by_category']}", flush=True)

        # 2. Evaluate all 6 arms on every Held-Out episode
        for ep in heldout_eps:
            eid = ep["episode_id"]
            proto_key = "P1" if ep["protocol"] == "D_only" else "P2"
            print(f"\n=== Evaluating Held-Out Episode: {eid} ({ep['hidden_family']}, {proto_key}) ===", flush=True)

            base_v = harness.get_base_v_eval(ep)
            arm_vecs["M0_base_0shot"][proto_key].extend(base_v["vec"])
            arm_vecs["M0_base_0shot"]["ALL"].extend(base_v["vec"])

            # Reference In-Context ceiling
            if ep["spec_text"]:
                ctx_sys = ep["spec_text"]
            else:
                diag = harness._cb_diagnose_support(ep)
                ctx_sys = harness._cb_infer_strategy(ep, diag)
            max_tok = 256 if ep["grader_type"] == "json_exact" else 768
            ctx_v = harness.eval_items(
                ep["V"], "gemma4-base", grader_type=ep["grader_type"], system_prompt=ctx_sys,
                req_keys=ep.get("req_keys"), int_key=ep.get("int_key"), max_tokens=max_tok,
            )
            arm_vecs["M0_in_context_ref"][proto_key].extend(ctx_v["vec"])
            arm_vecs["M0_in_context_ref"]["ALL"].extend(ctx_v["vec"])

            ep_out: dict[str, dict] = {
                "meta": {
                    "episode_id": eid,
                    "hidden_family": ep["hidden_family"],
                    "hidden_regime": ep["hidden_regime"],
                    "protocol": ep["protocol"],
                    "protocol_bucket": proto_key,
                    "n_V": len(ep["V"]),
                },
                "M0_base_0shot": {
                    "V_acc": base_v["content_acc"],
                    "A_confirm_acc": base_a_confirm["content_acc"],
                    "delta_V_pp": 0.0,
                    "delta_A_pp": 0.0,
                },
                "M0_in_context_ref": {
                    "V_acc": ctx_v["content_acc"],
                    "delta_V_pp": round((ctx_v["content_acc"] - base_v["content_acc"]) * 100.0, 2),
                    "unseen_in_D_acc": ctx_v.get("unseen_in_D_acc"),
                },
            }

            sdk_arms = [
                ("B1_fixed_c1_det", FIXED_C1_DET_CODE, None),
                ("B2_fixed_m1_d_only", FIXED_M1_D_ONLY_CODE, None),
                ("B3_base_gemma4_SDK", base_progs[eid]["code"], base_progs[eid]),
                ("Trained_Surgeon_SDK", surgeon_progs[eid]["code"], surgeon_progs[eid]),
            ]
            for arm_name, code, prog_meta in sdk_arms:
                if not code:
                    res = {
                        "ok": False, "stage": "no_code_block", "errors": ["missing ```python block"],
                        "action": "error", "base_V_acc": base_v["content_acc"], "after_V_acc": base_v["content_acc"],
                        "delta_V_pp": 0.0, "base_A_acc": base_a_confirm["content_acc"],
                        "after_A_acc": base_a_confirm["content_acc"], "delta_A_pp": 0.0,
                        "base_V_vec": base_v["vec"], "after_V_vec": base_v["vec"],
                        "base_A_vec": base_a_confirm["vec"], "after_A_vec": base_a_confirm["vec"],
                        "reward": -0.5, "total_adapt_s": 0.0, "transcript": [],
                    }
                    preflight = {"structural_clean": False, "structural_flags": ["no_code_block"]}
                else:
                    res = harness.run_episode_program(
                        ep, code, run_tag=f"{eval_label}_{eid}_{arm_name}",
                        anchor_name="A_eval_confirm", anchor_items=a_eval_confirm,
                    )
                    preflight = local_structural_preflight(code, res.get("transcript", []), res.get("plan_dict"))

                v_vec = res.get("after_V_vec", base_v["vec"])
                arm_vecs[arm_name][proto_key].extend(v_vec)
                arm_vecs[arm_name]["ALL"].extend(v_vec)

                ci_vs_base = paired_ci(base_v["vec"], v_vec)
                ep_out[arm_name] = {
                    "ok": res["ok"],
                    "stage": res["stage"],
                    "errors": res["errors"],
                    "action": res["action"],
                    "structural_clean": preflight["structural_clean"],
                    "structural_flags": preflight["structural_flags"],
                    "V_acc": res["after_V_acc"],
                    "delta_V_pp": res["delta_V_pp"],
                    "ci95_vs_base": ci_vs_base,
                    "unseen_in_D_acc": res.get("after_V_unseen_acc"),
                    "seen_in_D_acc": res.get("after_V_seen_acc"),
                    "A_confirm_acc": res["after_A_acc"],
                    "delta_A_pp": res["delta_A_pp"],
                    "reward": res["reward"],
                    "gen_s": prog_meta["gen_s"] if prog_meta else 0.0,
                    "total_adapt_s": res.get("total_adapt_s", 0.0),
                    "n_v_exact_overlap_posthoc": (res.get("build_info") or {}).get("n_v_exact_overlap_posthoc", 0),
                    "transcript": res.get("transcript", []),
                    "code_preview": code[:600] if prog_meta else None,
                }
                print(
                    f"  [{arm_name:20s}] ok={res['ok']} act={res['action']:14s} | "
                    f"V={res['after_V_acc']:.3f} ({res['delta_V_pp']:+.1f}pp) | "
                    f"A_conf={res['after_A_acc']:.3f} ({res['delta_A_pp']:+.1f}pp) | "
                    f"t={res.get('total_adapt_s', 0)}s",
                    flush=True,
                )

            results_by_ep[eid] = ep_out
    finally:
        harness.stop()

    # Aggregate P1, P2, and ALL summaries + paired bootstrap CIs (Surgeon vs Base_0shot & Surgeon vs Base_SDK!)
    summary_by_arm: dict[str, dict] = {}
    for arm, buckets in arm_vecs.items():
        summary_by_arm[arm] = {
            b: round(sum(v) / max(len(v), 1), 4) for b, v in buckets.items()
        }
        if arm in ("B1_fixed_c1_det", "B2_fixed_m1_d_only", "B3_base_gemma4_SDK", "Trained_Surgeon_SDK"):
            ep_entries = [results_by_ep[ep["episode_id"]][arm] for ep in heldout_eps]
            summary_by_arm[arm]["valid_program_rate"] = round(sum(1 for e in ep_entries if e["ok"]) / len(ep_entries), 3)
            summary_by_arm[arm]["mean_delta_A_confirm_pp"] = round(sum(e["delta_A_pp"] for e in ep_entries) / len(ep_entries), 2)
            summary_by_arm[arm]["min_delta_A_confirm_pp"] = round(min(e["delta_A_pp"] for e in ep_entries), 2)
            summary_by_arm[arm]["mean_reward"] = round(sum(e["reward"] for e in ep_entries) / len(ep_entries), 4)

    paired_comparisons = {
        "Surgeon_vs_Base0shot": {
            b: paired_ci(arm_vecs["M0_base_0shot"][b], arm_vecs["Trained_Surgeon_SDK"][b]) for b in ("P1", "P2", "ALL")
        },
        "Surgeon_vs_BaseSDK": {
            b: paired_ci(arm_vecs["B3_base_gemma4_SDK"][b], arm_vecs["Trained_Surgeon_SDK"][b]) for b in ("P1", "P2", "ALL")
        },
        "Surgeon_vs_FixedC1": {
            b: paired_ci(arm_vecs["B1_fixed_c1_det"][b], arm_vecs["Trained_Surgeon_SDK"][b]) for b in ("P1", "P2", "ALL")
        },
        "Surgeon_vs_FixedM1": {
            b: paired_ci(arm_vecs["B2_fixed_m1_d_only"][b], arm_vecs["Trained_Surgeon_SDK"][b]) for b in ("P1", "P2", "ALL")
        },
    }

    report = {
        "eval_label": eval_label,
        "surgeon_adapter_dir": surgeon_adapter_dir,
        "boot_info": boot_info,
        "total_wall_seconds": round(time.perf_counter() - t_global, 1),
        "A_eval_confirm_base": {k: v for k, v in base_a_confirm.items() if k != "vec"},
        "summary_by_arm": summary_by_arm,
        "paired_comparisons": paired_comparisons,
        "episodes": results_by_ep,
    }
    (out_dir / "heldout_eval_report.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.local_entrypoint()
def main(
    adapter_dir: str = "/mnt/halo/sft_pilot_v1/surgeon_sft_ckpt/final_adapter",
    eval_label: str = "sft_pilot_v1",
) -> None:
    rep = run_heldout_eval.remote(surgeon_adapter_dir=adapter_dir, eval_label=eval_label)
    out_p = Path(__file__).resolve().parent / f"heldout_eval_{eval_label}.json"
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n=== HELD-OUT CONFIRMATION EVAL ({eval_label}) -> {out_p} ===")
    for arm, st in rep["summary_by_arm"].items():
        extra = f" | valid={st.get('valid_program_rate')} | dA_conf={st.get('mean_delta_A_confirm_pp')}pp" if "valid_program_rate" in st else ""
        print(f"  [{arm:20s}] P1={st['P1']:.3f} | P2={st['P2']:.3f} | ALL={st['ALL']:.3f}{extra}")
    print("\nPaired Bootstrap 95% CIs (ALL held-out items):")
    for k, v in rep["paired_comparisons"].items():
        print(f"  {k:24s}: P1={v['P1']['delta_pp']:+.1f}pp {v['P1']['ci95_pp']} | P2={v['P2']['delta_pp']:+.1f}pp {v['P2']['ci95_pp']} | ALL={v['ALL']['delta_pp']:+.1f}pp {v['ALL']['ci95_pp']}")
