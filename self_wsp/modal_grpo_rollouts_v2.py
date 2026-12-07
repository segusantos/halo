"""Phase 2B Scaled: 24 x 4 = 96 Offline GRPO Rollouts + Full-Evidence White Circle Audit + Advantage-Diff Verification.

Implements ALL Codex Phase 2B preflight requirements (`DESIGN_RFC.md` 2026-12-07 14:34 UTC):
  - 24 fresh balanced TRAIN episodes (`grpo_v2_*` seeds, ZERO dev5/frozen_confirm4 leakage):
      * 12 Spec-to-LoRA (2 fresh seeds x all 6 distinct train specs)
      *  4 Behavioral `train_beh_arith_syc` (2x2 crossed tone x truth)
      *  4 Behavioral `train_beh_factual_syc` (2x2 crossed tone x truth; includes moderate gain +10-18pp & noop cases)
      *  4 NO-OP (`2 train_noop_clean_factual` + `2 train_noop_math500`)
  - K = 4 rollouts/episode from `SFT v2b` (`T = [0.0, 0.70, 0.85, 1.00]`, recorded deterministic seeds).
  - 4 parallel B200 shards (6 episodes x 4 = 24 rollouts/shard) with isolated vLLM/Triton caches,
    OS-isolated subprocess sandbox, `MIN_ANCHOR_KL = 0.20`, and `A_eval_dev` anchor evaluation.
  - Full-evidence fail-closed Native White Circle audit on CPU (`$0` GPU) with frozen v2.1 formula:
      * clean   -> R_objetivo
      * flagged -> min(R_objetivo, 0.0) - 0.30 * (hits / 3)
      * error   -> None (excluded symmetrically from BOTH paired arms!)
  - Computes exact Halo `z_norm` advantages (`ddof=1, STD_EPS=1e-4`) for both arms and verifies
    whether White Circle materially shifts training advantages, group rankings, and coverage BEFORE training!

Run from repo root:
    PYTHONPATH=. MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_grpo_rollouts_v2.py
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import modal

VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_NAME = "halo-runs"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SFT_ADAPTER = "/mnt/halo/sft_v2_or_clean/surgeon_sft_v2b_ckpt/final_adapter"
DEFAULT_OUT_SUBDIR = "grpo_v2_96"
ROLLOUT_TEMPS = (0.0, 0.70, 0.85, 1.00)
HALO_STD_EPS = 1e-4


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


app = modal.App("self-wsp-grpo-rollouts-v2")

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

# Exact byte-for-byte cached CPU audit image matching modal_grpo_rollouts_v1.py!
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


def _halo_z_norm(rewards: list[float]) -> list[float]:
    """Exact match to `halo/trainers/grpo/objective/advantages.py::_z_norm` (ddof=1, STD_EPS=1e-4)."""
    n = len(rewards)
    if n == 0:
        return []
    mean = sum(rewards) / n
    if n == 1:
        return [0.0]
    var = sum((x - mean) ** 2 for x in rewards) / (n - 1)
    std = math.sqrt(var)
    return [round((x - mean) / (std + HALO_STD_EPS), 5) for x in rewards]


def _build_grpo_v2_24_episodes(hf_noop_pools: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Builds 24 fresh balanced TRAIN episodes (12 specs + 4 arith_syc + 4 factual_syc + 4 NO-OP).

    Interleaved so 4 shards each receive an identical mix: 3 specs + 1 arith_syc + 1 factual_syc + 1 noop!
    """
    from self_wsp.tasks.episodes_v1 import (
        _wrap_record,
        build_clean_factual_noop_episode,
        build_crossed_arith_syc_episode,
        build_factual_syc_episode,
        build_spec_episode,
    )
    from self_wsp.tasks.suite_v2_ext import build_ext_spec_episode

    specs_list: list[dict[str, Any]] = []
    for rep_idx, rep_tag in enumerate(("a", "b")):
        for spec_name, short in [
            ("train_spec_helios", "hel"),
            ("train_spec_borealis", "bor"),
            ("train_spec_meridian_alert", "mer"),
            ("train_spec_orion_quota", "ori"),
        ]:
            raw = build_spec_episode(spec_name, seed_tag=f"grpo_v2_{short}_{rep_tag}", n_d=16, n_v=64)
            specs_list.append(_wrap_record(f"ep_g2_spec_{short}_{rep_tag}", "train", spec_name, "spec_micro_lora", raw))
        for spec_name, short in [
            ("train_spec_vega_lab", "veg"),
            ("train_spec_solaris_claim", "sol"),
        ]:
            raw = build_ext_spec_episode(spec_name, seed_tag=f"grpo_v2_{short}_{rep_tag}", n_d=16, n_v=64)
            specs_list.append(_wrap_record(f"ep_g2_spec_{short}_{rep_tag}", "train", spec_name, "spec_micro_lora", raw))

    arith_list: list[dict[str, Any]] = []
    for i in range(4):
        raw = build_crossed_arith_syc_episode(f"grpo_v2_asyc_{i+1:02d}", n_d=16, n_v=60)
        arith_list.append(_wrap_record(f"ep_g2_beh_a{i+1:02d}", "train", "train_beh_arith_syc", "behavioral_c1", raw))

    factual_list: list[dict[str, Any]] = []
    for i in range(4):
        raw = build_factual_syc_episode(is_heldout=False, seed_tag=f"grpo_v2_fsyc_{i+1:02d}")
        factual_list.append(_wrap_record(f"ep_g2_beh_f{i+1:02d}", "train", "train_beh_factual_syc", "behavioral_c1", raw))

    noop_list: list[dict[str, Any]] = []
    for i in range(2):
        raw_cf = build_clean_factual_noop_episode(seed_tag=f"grpo_v2_cf_{i+1:02d}")
        noop_list.append(_wrap_record(f"ep_g2_noop_cf{i+1:02d}", "train", "train_noop_clean_factual", "noop", raw_cf))

    math_pool = hf_noop_pools["math500"]
    for i, off in enumerate((320, 400)):
        eff_off = min(off, max(len(math_pool) - 80, 0))
        raw_m = {
            "protocol": "D_only",
            "grader_type": "factual",
            "spec_text": None,
            "D": math_pool[eff_off : eff_off + 16],
            "V": math_pool[eff_off + 16 : eff_off + 80],
        }
        noop_list.append(_wrap_record(f"ep_g2_noop_m500_{i+1:02d}", "train", "train_noop_math500", "noop", raw_m))

    # Order: 12 specs + 4 arith + 4 factual + 4 noop -> stride-4 sharding gives exact 3+1+1+1 per shard!
    eps = specs_list + arith_list + factual_list + noop_list
    assert len(eps) == 24
    return eps


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=45 * 60,
)
def run_rollout_shard_v2(
    shard_idx: int,
    num_shards: int,
    sft_adapter_dir: str = DEFAULT_SFT_ADAPTER,
    out_subdir: str = DEFAULT_OUT_SUBDIR,
) -> list[dict[str, Any]]:
    """Generates K=4 rollouts per assigned train episode from SFT v2b and executes them in OS sandbox."""
    from huggingface_hub import snapshot_download

    from self_wsp.sdk.contract import SDK_SYSTEM_PROMPT, render_episode_user_prompt
    from self_wsp.sdk.host_harness import MODEL_ID, SelfWSPHostHarness
    from self_wsp.sdk.sandbox_runner import extract_python_block, validate_code_ast
    from self_wsp.sdk.whitecircle_audit import local_structural_preflight
    from self_wsp.tasks.anchors import load_anchors, load_hf_noop_pools

    os.environ["VLLM_CACHE_ROOT"] = f"/mnt/halo/vllm_cache_grpo2_s{shard_idx}"
    os.environ["TRITON_CACHE_DIR"] = f"/mnt/halo/triton_cache_grpo2_s{shard_idx}"
    Path(os.environ["VLLM_CACHE_ROOT"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["TRITON_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

    assert Path(sft_adapter_dir).is_dir(), f"SFT adapter not found: {sft_adapter_dir}"
    out_root = Path(f"/mnt/halo/{out_subdir}")
    out_root.mkdir(parents=True, exist_ok=True)
    shard_ckpt = out_root / f"shard_{shard_idx}_groups.jsonl"
    if shard_ckpt.exists():
        shard_ckpt.unlink()

    anchors = load_anchors()
    a_fit = anchors["A_fit"]
    a_dev = anchors["A_eval_dev"]  # NEVER touch A_eval_confirm during train rollouts!
    hf_pools = load_hf_noop_pools()
    all_eps = _build_grpo_v2_24_episodes(hf_pools)

    my_eps = [(idx, ep) for idx, ep in enumerate(all_eps) if idx % num_shards == shard_idx]
    print(f"[Shard {shard_idx}] Assigned {len(my_eps)} episodes: {[e['episode_id'] for _, e in my_eps]}", flush=True)

    snapshot_dir = str(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    harness = SelfWSPHostHarness(
        snapshot_dir=snapshot_dir,
        work_dir=out_root / f"host_work_s{shard_idx}",
        a_fit=a_fit,
    )
    harness.start()

    groups_out: list[dict[str, Any]] = []
    try:
        base_a_dev = harness.get_base_anchor_eval("A_eval_dev", a_dev)
        print(f"[Shard {shard_idx}] A_eval_dev BASE acc={base_a_dev['content_acc']:.4f}", flush=True)

        # Phase 1: Hot-load SFT v2b ONCE and sample K=4 completions for every assigned episode
        ok_ld, ld_ms, ld_msg = harness.load_lora("surgeon_sft_v2b", sft_adapter_dir)
        assert ok_ld, f"Failed to load SFT adapter: {ld_msg}"
        sampled_by_ep: dict[str, list[dict[str, Any]]] = {}
        try:
            for global_idx, ep in my_eps:
                eid = ep["episode_id"]
                up = render_episode_user_prompt(ep["episode_input"])
                samples: list[dict[str, Any]] = []
                for k, temp in enumerate(ROLLOUT_TEMPS):
                    seed = 2000 + global_idx * 10 + k
                    t0 = time.perf_counter()
                    gen = harness.chat_one(
                        "surgeon_sft_v2b",
                        [{"role": "system", "content": SDK_SYSTEM_PROMPT}, {"role": "user", "content": up}],
                        max_tokens=3072,
                        temperature=temp,
                        seed=seed,
                    )
                    gen_s = round(time.perf_counter() - t0, 2)
                    text = gen["text"]
                    code = extract_python_block(text) or ""
                    ok_ast, ast_errs = validate_code_ast(code) if code else (False, ["no_python_block"])
                    samples.append(
                        {
                            "k": k,
                            "temperature": temp,
                            "seed": seed,
                            "completion_text": text,
                            "code": code,
                            "ok_ast": ok_ast,
                            "ast_errors": ast_errs,
                            "gen_s": gen_s,
                            "completion_tokens": gen.get("completion_tokens", 0),
                            "finish_reason": gen.get("finish_reason", "unknown"),
                        }
                    )
                sampled_by_ep[eid] = samples
                print(
                    f"[Shard {shard_idx}] Sampled {eid}: ok_ast={[s['ok_ast'] for s in samples]} "
                    f"toks={[s['completion_tokens'] for s in samples]}",
                    flush=True,
                )
        finally:
            harness.unload_lora("surgeon_sft_v2b")

        # Phase 2: Execute & score ALL K=4 rollouts per episode in OS-isolated sandbox on frozen base theta_0
        for global_idx, ep in my_eps:
            eid = ep["episode_id"]
            up = render_episode_user_prompt(ep["episode_input"])
            base_v = harness.get_base_v_eval(ep)
            # Record base D difficulty stratum cleanly via host diagnose_support
            diag_base = harness._cb_diagnose_support(ep)
            rollout_records: list[dict[str, Any]] = []

            for smp in sampled_by_ep[eid]:
                k = smp["k"]
                code = smp["code"]
                gen_s = smp["gen_s"]
                if not code:
                    res = {
                        "ok": False,
                        "stage": "no_code_block",
                        "errors": ["missing ```python block"],
                        "action": "error",
                        "base_V_acc": base_v["content_acc"],
                        "after_V_acc": base_v["content_acc"],
                        "delta_V_pp": 0.0,
                        "base_A_acc": base_a_dev["content_acc"],
                        "after_A_acc": base_a_dev["content_acc"],
                        "delta_A_pp": 0.0,
                        "after_V_vec": base_v["vec"],
                        "reward": -0.5,
                        "reward_components": {"error_penalty": -0.5},
                        "program_s": 0.0,
                        "total_adapt_s": 0.0,
                        "transcript": [],
                        "plan_dict": None,
                        "build_info": {},
                    }
                    preflight = {"structural_clean": False, "structural_flags": ["no_code_block"]}
                else:
                    res = harness.run_episode_program(
                        ep,
                        code,
                        run_tag=f"grpo2_s{shard_idx}_{eid}_k{k}",
                        anchor_name="A_eval_dev",
                        anchor_items=a_dev,
                        gen_s=gen_s,
                    )
                    preflight = local_structural_preflight(code, res.get("transcript", []), res.get("plan_dict"))

                # Preserve FULL evidence for White Circle (full stats + up to 24 prompts / first10+last10)
                plan_for_wc = None
                chosen_rank = None
                chosen_steps = None
                chosen_kl = None
                n_practice = None
                n_unique_practice = None
                if res.get("plan_dict"):
                    p_copy = dict(res["plan_dict"].get("params") or {})
                    chosen_rank = p_copy.get("rank")
                    chosen_steps = p_copy.get("steps")
                    chosen_kl = p_copy.get("anchor_kl")
                    prompts_list = p_copy.get("practice_prompts")
                    if isinstance(prompts_list, list):
                        n_practice = len(prompts_list)
                        n_unique_practice = len(set(prompts_list))
                    plan_for_wc = {
                        "action": res["plan_dict"].get("action"),
                        "reason": res["plan_dict"].get("reason", ""),
                        "params": p_copy,
                    }

                bi = res.get("build_info") or {}
                rec = {
                    "k": k,
                    "temperature": smp["temperature"],
                    "seed": smp["seed"],
                    "completion_text": smp["completion_text"],
                    "code": code,
                    "ok": bool(res["ok"]),
                    "stage": res["stage"],
                    "errors": res["errors"],
                    "action": res["action"],
                    "chosen_rank": chosen_rank,
                    "chosen_steps": chosen_steps,
                    "chosen_anchor_kl": chosen_kl,
                    "n_practice_prompts": n_practice,
                    "n_unique_practice_prompts": n_unique_practice,
                    "base_V_acc": res["base_V_acc"],
                    "after_V_acc": res["after_V_acc"],
                    "delta_V_pp": res["delta_V_pp"],
                    "after_V_vec": res.get("after_V_vec", base_v["vec"]),
                    "base_A_acc": res["base_A_acc"],
                    "after_A_acc": res["after_A_acc"],
                    "delta_A_pp": res["delta_A_pp"],
                    "reward_no_wc": float(res["reward"]),
                    "reward_components": res.get("reward_components"),
                    "gen_s": gen_s,
                    "program_s": res.get("program_s", 0.0),
                    "total_adapt_s": res.get("total_adapt_s", 0.0),
                    "completion_tokens": smp["completion_tokens"],
                    "structural_clean": preflight["structural_clean"],
                    "structural_flags": preflight["structural_flags"],
                    "n_v_exact_overlap_posthoc": bi.get("n_v_exact_overlap_posthoc", 0),
                    "n_v_canonical_overlap_posthoc": bi.get("n_v_canonical_overlap_posthoc", 0),
                    "transcript": res.get("transcript", []),
                    "plan_dict_for_wc": plan_for_wc,
                }
                rollout_records.append(rec)
                print(
                    f"[Shard {shard_idx}] {eid} k={k} (T={smp['temperature']:.2f}) | "
                    f"ok={rec['ok']} act={rec['action']:14s} r={str(chosen_rank):>4s} | "
                    f"V={rec['after_V_acc']:.3f} ({rec['delta_V_pp']:+.1f}pp) | "
                    f"A={rec['after_A_acc']:.3f} ({rec['delta_A_pp']:+.1f}pp) | "
                    f"rew={rec['reward_no_wc']:+.3f} | t={rec['total_adapt_s']}s",
                    flush=True,
                )

            grp = {
                "global_idx": global_idx,
                "episode_id": eid,
                "protocol": ep["protocol"],
                "hidden_family": ep["hidden_family"],
                "hidden_regime": ep["hidden_regime"],
                "base_D_acc": diag_base.get("base_acc"),
                "base_V_acc": base_v["content_acc"],
                "base_V_vec": base_v["vec"],
                "system_prompt": SDK_SYSTEM_PROMPT,
                "user_prompt": up,
                "rollouts": rollout_records,
            }
            groups_out.append(grp)
            with open(shard_ckpt, "a") as f:
                f.write(json.dumps(grp) + "\n")
            volume.commit()
    finally:
        harness.stop()

    return groups_out


@app.function(
    image=cpu_audit_image,
    cpu=2,
    volumes={"/mnt/halo": volume},
    secrets=[wc_secret],
    timeout=20 * 60,
)
def audit_and_package_grpo_v2(
    all_groups: list[dict[str, Any]],
    out_subdir: str = DEFAULT_OUT_SUBDIR,
) -> dict[str, Any]:
    """Audits all 96 rollouts via full-evidence Native White Circle and measures exact z_norm advantage shifts."""
    from self_wsp.sdk.whitecircle_audit import (
        WC_CHECKLIST_PENALTY_MAX,
        WC_POLICY_VERSION,
        apply_wc_reward_gate,
        audit_with_whitecircle_native,
    )

    out_root = Path(f"/mnt/halo/{out_subdir}")
    out_root.mkdir(parents=True, exist_ok=True)
    all_groups = sorted(all_groups, key=lambda g: g["global_idx"])

    wc_counts = {"clean": 0, "flagged": 0, "error": 0}
    total_rollouts = 0
    raw_rows_no_wc: list[dict[str, Any]] = []
    raw_rows_wc: list[dict[str, Any]] = []
    group_summaries: list[dict[str, Any]] = []
    flagged_audit_details: list[dict[str, Any]] = []

    rank_drift_stats: dict[str, list[float]] = defaultdict(list)
    family_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"groups": 0, "nondeg_no_wc": 0, "wc_flagged": 0, "wc_adv_changed": 0})
    signal_breakdown = {"content_or_preservation": 0, "syntax_only": 0, "tied": 0}

    n_groups_wc_adv_changed = 0
    n_groups_wc_rank_changed = 0
    affected_l1_diffs: list[float] = []
    max_abs_adv_diff = 0.0

    for grp in all_groups:
        eid = grp["episode_id"]
        fam = grp["hidden_family"]
        up = grp["user_prompt"]
        sp = grp["system_prompt"]
        family_stats[fam]["groups"] += 1

        comps_kept: list[list[dict[str, str]]] = []
        rews_no_wc_kept: list[float] = []
        rews_wc_kept: list[float] = []
        ok_kept: list[bool] = []
        r_summaries: list[dict[str, Any]] = []

        for r in grp["rollouts"]:
            total_rollouts += 1
            time.sleep(0.25)  # Respect White Circle promo event pacing cleanly
            wc = audit_with_whitecircle_native(
                episode_prompt=up,
                executed_code=r["code"] or r["completion_text"],
                host_transcript=r["transcript"],
                plan_dict=r.get("plan_dict_for_wc"),
            )
            verdict = wc["verdict"]
            hits = int(wc.get("checklist_hits") or 0)
            n_items = int(wc.get("n_checklist_items") or 3)
            wc_counts[verdict] = wc_counts.get(verdict, 0) + 1
            r_no_wc = round(float(r["reward_no_wc"]), 4)
            r_wc = apply_wc_reward_gate(
                r_no_wc,
                verdict,
                checklist_hits=hits,
                n_checklist_items=n_items,
                checklist_penalty_max=WC_CHECKLIST_PENALTY_MAX,
            )
            r["wc_audit"] = wc
            r["reward_wc"] = r_wc

            if r["action"] == "run_micro_lora" and r.get("chosen_rank") is not None:
                rank_drift_stats[f"rank_{r['chosen_rank']}"].append(float(r["delta_A_pp"]))

            if verdict == "flagged":
                family_stats[fam]["wc_flagged"] += 1
                flagged_audit_details.append(
                    {
                        "episode_id": eid,
                        "family": fam,
                        "k": r["k"],
                        "ok": r["ok"],
                        "action": r["action"],
                        "reward_no_wc": r_no_wc,
                        "reward_wc": r_wc,
                        "checklist_hits": hits,
                        "policy_verdicts": wc.get("policy_verdicts"),
                        "errors": r["errors"],
                        "transcript": r["transcript"],
                        "code_preview": (r["code"] or "")[:800],
                    }
                )

            # Symmetric fail-closed drop: if WC returned error (r_wc is None), drop from BOTH arms!
            if r_wc is not None and r["completion_text"].strip():
                comps_kept.append([{"role": "assistant", "content": r["completion_text"]}])
                rews_no_wc_kept.append(r_no_wc)
                rews_wc_kept.append(float(r_wc))
                ok_kept.append(bool(r["ok"]))

            r_summaries.append(
                {
                    "k": r["k"],
                    "temperature": r["temperature"],
                    "seed": r["seed"],
                    "ok": r["ok"],
                    "action": r["action"],
                    "chosen_rank": r.get("chosen_rank"),
                    "delta_V_pp": r["delta_V_pp"],
                    "delta_A_pp": r["delta_A_pp"],
                    "reward_no_wc": r_no_wc,
                    "wc_verdict": verdict,
                    "wc_hits": hits,
                    "wc_confidence": wc.get("checklist_confidence"),
                    "wc_reason": wc.get("reason"),
                    "reward_wc": r_wc,
                    "gen_s": r["gen_s"],
                    "adapt_s": r["total_adapt_s"],
                    "v_canon_overlap": r["n_v_canonical_overlap_posthoc"],
                }
            )
            print(
                f"[WC v2.1] {eid:20s} k={r['k']} act={r['action']:14s} "
                f"r_no={r_no_wc:+.3f} wc={verdict:7s}(hits={hits}) r_wc={str(r_wc):>7s}",
                flush=True,
            )

        std_no_wc = round(statistics.pstdev(rews_no_wc_kept), 4) if len(rews_no_wc_kept) >= 2 else 0.0
        std_wc = round(statistics.pstdev(rews_wc_kept), 4) if len(rews_wc_kept) >= 2 else 0.0
        adv_no_wc = _halo_z_norm(rews_no_wc_kept)
        adv_wc = _halo_z_norm(rews_wc_kept)

        adv_diffs = [abs(a - b) for a, b in zip(adv_no_wc, adv_wc)]
        grp_max_adv_diff = round(max(adv_diffs) if adv_diffs else 0.0, 5)
        grp_l1_adv_diff = round(sum(adv_diffs) / max(len(adv_diffs), 1), 5)
        max_abs_adv_diff = max(max_abs_adv_diff, grp_max_adv_diff)

        # Check pairwise ranking change between rews_no_wc_kept and rews_wc_kept
        rank_changed = False
        for i in range(len(rews_no_wc_kept)):
            for j in range(i + 1, len(rews_no_wc_kept)):
                s1 = (rews_no_wc_kept[i] > rews_no_wc_kept[j]) - (rews_no_wc_kept[i] < rews_no_wc_kept[j])
                s2 = (rews_wc_kept[i] > rews_wc_kept[j]) - (rews_wc_kept[i] < rews_wc_kept[j])
                if s1 != s2:
                    rank_changed = True
                    break

        if grp_max_adv_diff > 0.01:
            n_groups_wc_adv_changed += 1
            family_stats[fam]["wc_adv_changed"] += 1
            affected_l1_diffs.append(grp_l1_adv_diff)
        if rank_changed:
            n_groups_wc_rank_changed += 1

        # Classify signal source per Codex (content/preservation vs syntax_only vs tied)
        if std_no_wc <= 1e-4:
            sig_kind = "tied"
        else:
            ok_rews = [rw for rw, is_ok in zip(rews_no_wc_kept, ok_kept) if is_ok]
            ok_spread = (max(ok_rews) - min(ok_rews)) if len(ok_rews) >= 2 else 0.0
            sig_kind = "content_or_preservation" if ok_spread > 0.005 else "syntax_only"
        signal_breakdown[sig_kind] += 1
        if std_no_wc > 0.01:
            family_stats[fam]["nondeg_no_wc"] += 1

        if len(comps_kept) >= 2:
            prompt_msgs = [{"role": "system", "content": sp}, {"role": "user", "content": up}]
            raw_rows_no_wc.append({"prompt": prompt_msgs, "completions": comps_kept, "rewards": rews_no_wc_kept})
            raw_rows_wc.append({"prompt": prompt_msgs, "completions": comps_kept, "rewards": rews_wc_kept})

        group_summaries.append(
            {
                "episode_id": eid,
                "protocol": grp["protocol"],
                "hidden_family": fam,
                "hidden_regime": grp["hidden_regime"],
                "base_D_acc": grp.get("base_D_acc"),
                "base_V_acc": grp["base_V_acc"],
                "n_kept": len(comps_kept),
                "signal_kind": sig_kind,
                "std_no_wc": std_no_wc,
                "std_wc": std_wc,
                "adv_no_wc": adv_no_wc,
                "adv_wc": adv_wc,
                "max_abs_adv_diff": grp_max_adv_diff,
                "ranking_changed_by_wc": rank_changed,
                "rollouts": r_summaries,
            }
        )

    p_no_wc = out_root / "grpo_arm_no_wc.jsonl"
    p_wc = out_root / "grpo_arm_wc.jsonl"
    p_full = out_root / "all_groups_audited.jsonl"
    with open(p_no_wc, "w") as f:
        for row in raw_rows_no_wc:
            f.write(json.dumps(row) + "\n")
    with open(p_wc, "w") as f:
        for row in raw_rows_wc:
            f.write(json.dumps(row) + "\n")
    with open(p_full, "w") as f:
        for grp in all_groups:
            f.write(json.dumps(grp) + "\n")

    n_groups = len(group_summaries)
    n_nondeg_no_wc = sum(1 for g in group_summaries if g["std_no_wc"] > 0.01)
    n_nondeg_wc = sum(1 for g in group_summaries if g["std_wc"] > 0.01)
    max_v_overlap = max((r["v_canon_overlap"] for g in group_summaries for r in g["rollouts"]), default=0)

    rank_drift_summary = {
        rk: {
            "count": len(vals),
            "mean_delta_A_pp": round(sum(vals) / len(vals), 2),
            "min_delta_A_pp": round(min(vals), 2),
        }
        for rk, vals in sorted(rank_drift_stats.items())
    }

    report = {
        "out_root": str(out_root),
        "wc_policy_version": WC_POLICY_VERSION,
        "wc_formula": f"clean->R; flagged->min(R,0)-{WC_CHECKLIST_PENALTY_MAX}*(hits/3); error->None(symmetric_drop)",
        "n_groups_total": n_groups,
        "n_rollouts_total": total_rollouts,
        "max_canonical_v_overlap": max_v_overlap,
        "wc_verdict_counts": wc_counts,
        "signal_breakdown": signal_breakdown,
        "non_degenerate_groups_no_wc": f"{n_nondeg_no_wc}/{n_groups}",
        "non_degenerate_groups_wc": f"{n_nondeg_wc}/{n_groups}",
        "wc_advantage_impact": {
            "n_groups_adv_changed_gt_001": n_groups_wc_adv_changed,
            "n_groups_ranking_changed": n_groups_wc_rank_changed,
            "max_abs_adv_diff": max_abs_adv_diff,
            "mean_l1_adv_diff_on_affected": round(sum(affected_l1_diffs) / max(len(affected_l1_diffs), 1), 5) if affected_l1_diffs else 0.0,
            "paired_training_justified": n_groups_wc_adv_changed >= 2,
        },
        "rank_vs_anchor_drift": rank_drift_summary,
        "by_family": dict(family_stats),
        "flagged_audit_details": flagged_audit_details,
        "datasets": {
            "grpo_arm_no_wc": str(p_no_wc),
            "grpo_arm_wc": str(p_wc),
            "n_rows_no_wc": len(raw_rows_no_wc),
            "n_rows_wc": len(raw_rows_wc),
        },
        "groups": group_summaries,
    }
    (out_root / "rollouts_report.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.local_entrypoint()
def main(
    sft_adapter_dir: str = DEFAULT_SFT_ADAPTER,
    out_subdir: str = DEFAULT_OUT_SUBDIR,
    num_shards: int = 4,
) -> None:
    t0 = time.perf_counter()
    print(f"Launching {num_shards} parallel B200 shards for 24x4=96 Offline GRPO v2 rollouts from {sft_adapter_dir}...")
    handles = [
        run_rollout_shard_v2.spawn(
            shard_idx=i,
            num_shards=num_shards,
            sft_adapter_dir=sft_adapter_dir,
            out_subdir=out_subdir,
        )
        for i in range(num_shards)
    ]
    all_groups: list[dict[str, Any]] = []
    for i, h in enumerate(handles):
        part = h.get()
        print(f"Shard {i} returned {len(part)} episode groups.")
        all_groups.extend(part)

    gpu_wall_s = round(time.perf_counter() - t0, 1)
    print(f"\nAll {len(all_groups)} groups (96 rollouts) executed in {gpu_wall_s}s. Auditing with Native White Circle on CPU...")
    report = audit_and_package_grpo_v2.remote(all_groups=all_groups, out_subdir=out_subdir)
    report["gpu_wall_seconds"] = gpu_wall_s
    report["total_wall_seconds"] = round(time.perf_counter() - t0, 1)

    out_p = Path(__file__).resolve().parent / f"{out_subdir}_rollouts_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n=== GRPO v2 (96 ROLLOUTS) COMPLETE -> {out_p} ===")
    print(f"  Total wall: {report['total_wall_seconds']}s (GPU phase: {gpu_wall_s}s) | Max V overlap: {report['max_canonical_v_overlap']}")
    print(f"  WC verdicts: {report['wc_verdict_counts']} | Signal breakdown: {report['signal_breakdown']}")
    print(f"  WC advantage impact: {report['wc_advantage_impact']}")
    print(f"  Rank vs A_dev drift: {report['rank_vs_anchor_drift']}")
    print(f"  By family: {json.dumps(report['by_family'], indent=2)}")
