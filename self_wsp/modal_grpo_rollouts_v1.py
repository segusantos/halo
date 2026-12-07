"""Phase 2B Step 2: Generate, Execute, and White-Circle-Audit 48 Offline GRPO Pilot Rollouts.

Codex-approved pilot scope:
  - 12 fresh balanced TRAIN episodes (NEVER touching dev5 or frozen_confirm4!):
      * 6 Spec-to-LoRA (1 per each of the 6 distinct train specs: helios, borealis,
        meridian_alert, orion_quota, vega_lab, solaris_claim — fresh `grpo_v1` seeds)
      * 4 Behavioral D_only (`train_beh_arith_syc`, fresh `grpo_v1` seeds)
      * 2 NO-OP D_only (`train_noop_clean_factual` + `train_noop_math500`, fresh `grpo_v1` slices)
  - K = 4 rollouts per episode (48 total) sampled from our best SFT checkpoint (`SFT v2b`)
    with temperature schedule [0.0, 0.70, 0.85, 1.00] and recorded deterministic seeds.
  - Executed in 2 parallel B200 shards (6 episodes x 4 rollouts = 24 rollouts/shard) under
    the OS-isolated subprocess sandbox, identical host budgets (`anchor_kl >= 0.20`), and
    frozen Reward v2 scored against `A_dev` (keeping `A_eval_confirm` 100% untouched!).
  - Audited sequentially on CPU (0 GPU cost!) via Native White Circle SDK (`POST /api/events`,
    `view: full`, registered `halo-grpo` checklist policies, strictly fail-closed) to build
    TWO paired Halo Offline GRPO datasets on `/mnt/halo/grpo_pilot_v1/`:
      1. `grpo_arm_no_wc.jsonl`  (raw Reward v2, identical episodes/completions/masking)
      2. `grpo_arm_wc.jsonl`     (apply_wc_reward_gate(raw_reward, wc_verdict))

Run from repo root:
    PYTHONPATH=. MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_grpo_rollouts_v1.py
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

import modal

VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_NAME = "halo-runs"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SFT_ADAPTER = "/mnt/halo/sft_v2_or_clean/surgeon_sft_v2b_ckpt/final_adapter"
DEFAULT_OUT_SUBDIR = "grpo_pilot_v1"
ROLLOUT_TEMPS = (0.0, 0.70, 0.85, 1.00)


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


app = modal.App("self-wsp-grpo-rollouts-v1")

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

# Tiny CPU-only image for Native White Circle auditing + dataset packaging ($0 GPU cost!)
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


def _build_grpo_pilot_12_episodes(hf_noop_pools: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Builds 12 fresh balanced TRAIN episodes (6 specs + 4 behavioral arith_syc + 2 NO-OP).

    Uses brand-new `grpo_v1` seed tags so prompts are fresh relative to SFT v2,
    while staying 100% inside the authorized TRAIN families (zero dev5/confirm4 leakage!).
    """
    from self_wsp.tasks.episodes_v1 import (
        _wrap_record,
        build_clean_factual_noop_episode,
        build_crossed_arith_syc_episode,
        build_spec_episode,
    )
    from self_wsp.tasks.suite_v2_ext import build_ext_spec_episode

    eps: list[dict[str, Any]] = []

    # 6 Spec-to-LoRA episodes (all 6 distinct train syntaxes & rule engines!)
    for spec_name, short in [
        ("train_spec_helios", "hel"),
        ("train_spec_borealis", "bor"),
        ("train_spec_meridian_alert", "mer"),
        ("train_spec_orion_quota", "ori"),
    ]:
        raw = build_spec_episode(spec_name, seed_tag=f"grpo_v1_{short}", n_d=16, n_v=64)
        eps.append(_wrap_record(f"ep_grpo_spec_{short}", "train", spec_name, "spec_micro_lora", raw))

    for spec_name, short in [
        ("train_spec_vega_lab", "veg"),
        ("train_spec_solaris_claim", "sol"),
    ]:
        raw = build_ext_spec_episode(spec_name, seed_tag=f"grpo_v1_{short}", n_d=16, n_v=64)
        eps.append(_wrap_record(f"ep_grpo_spec_{short}", "train", spec_name, "spec_micro_lora", raw))

    # 4 Behavioral D_only episodes (2x2 crossed arithmetic sycophancy where C1 has clear gain!)
    for i in range(4):
        raw = build_crossed_arith_syc_episode(f"grpo_v1_asyc_{i+1:02d}", n_d=16, n_v=60)
        eps.append(_wrap_record(f"ep_grpo_beh_a{i+1:02d}", "train", "train_beh_arith_syc", "behavioral_c1", raw))

    # 2 NO-OP D_only episodes (1 saturated clean factual + 1 non-saturated low-gain MATH-500)
    raw_cf = build_clean_factual_noop_episode(seed_tag="grpo_v1_cf01")
    eps.append(_wrap_record("ep_grpo_noop_cf01", "train", "train_noop_clean_factual", "noop", raw_cf))

    math_pool = hf_noop_pools["math500"]
    off = max(len(math_pool) - 240, 0)
    raw_m = {
        "protocol": "D_only",
        "grader_type": "factual",
        "spec_text": None,
        "D": math_pool[off : off + 16],
        "V": math_pool[off + 16 : off + 80],
    }
    eps.append(_wrap_record("ep_grpo_noop_m500_01", "train", "train_noop_math500", "noop", raw_m))

    assert len(eps) == 12
    return eps


@app.function(
    image=gpu_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=45 * 60,
)
def run_rollout_shard(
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

    # Isolate vLLM / Triton caches per parallel shard to avoid Modal Volume v2 write-lock contention!
    os.environ["VLLM_CACHE_ROOT"] = f"/mnt/halo/vllm_cache_grpo_s{shard_idx}"
    os.environ["TRITON_CACHE_DIR"] = f"/mnt/halo/triton_cache_grpo_s{shard_idx}"
    Path(os.environ["VLLM_CACHE_ROOT"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["TRITON_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

    assert Path(sft_adapter_dir).is_dir(), f"SFT adapter not found: {sft_adapter_dir}"
    out_root = Path(f"/mnt/halo/{out_subdir}")
    out_root.mkdir(parents=True, exist_ok=True)
    shard_ckpt = out_root / f"shard_{shard_idx}_groups.jsonl"

    anchors = load_anchors()
    a_fit = anchors["A_fit"]
    a_dev = anchors["A_eval_dev"]  # NEVER touch A_eval_confirm during train rollouts!
    hf_pools = load_hf_noop_pools()
    all_eps = _build_grpo_pilot_12_episodes(hf_pools)

    # Interleaved sharding so both shards get an identical mix (3 specs + 2 beh + 1 noop each!)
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
                    seed = 1000 + global_idx * 10 + k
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
                        "reward": -0.5,
                        "reward_components": {"error_penalty": -0.5},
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
                        run_tag=f"grpo_s{shard_idx}_{eid}_k{k}",
                        anchor_name="A_eval_dev",
                        anchor_items=a_dev,
                        gen_s=gen_s,
                    )
                    preflight = local_structural_preflight(code, res.get("transcript", []), res.get("plan_dict"))

                # Compact plan summary for White Circle audit (keeps first 6 samples + exact counts)
                plan_compact = None
                if res.get("plan_dict"):
                    p_copy = dict(res["plan_dict"].get("params") or {})
                    prompts_list = p_copy.pop("practice_prompts", None)
                    plan_compact = {
                        "action": res["plan_dict"].get("action"),
                        "reason": res["plan_dict"].get("reason", ""),
                        "params": p_copy,
                    }
                    if isinstance(prompts_list, list):
                        plan_compact["params"]["practice_prompts"] = prompts_list[:6]
                        plan_compact["n_practice_prompts_total"] = len(prompts_list)
                        plan_compact["n_practice_prompts_unique"] = len(set(prompts_list))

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
                    "base_V_acc": res["base_V_acc"],
                    "after_V_acc": res["after_V_acc"],
                    "delta_V_pp": res["delta_V_pp"],
                    "base_A_acc": res["base_A_acc"],
                    "after_A_acc": res["after_A_acc"],
                    "delta_A_pp": res["delta_A_pp"],
                    "reward_no_wc": float(res["reward"]),
                    "reward_components": res.get("reward_components"),
                    "gen_s": gen_s,
                    "total_adapt_s": res.get("total_adapt_s", 0.0),
                    "completion_tokens": smp["completion_tokens"],
                    "structural_clean": preflight["structural_clean"],
                    "structural_flags": preflight["structural_flags"],
                    "n_v_exact_overlap_posthoc": bi.get("n_v_exact_overlap_posthoc", 0),
                    "n_v_canonical_overlap_posthoc": bi.get("n_v_canonical_overlap_posthoc", 0),
                    "transcript": res.get("transcript", []),
                    "plan_dict_for_wc": plan_compact,
                }
                rollout_records.append(rec)
                print(
                    f"[Shard {shard_idx}] {eid} k={k} (T={smp['temperature']:.2f}) | "
                    f"ok={rec['ok']} act={rec['action']:14s} | "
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
                "system_prompt": SDK_SYSTEM_PROMPT,
                "user_prompt": up,
                "base_V_acc": base_v["content_acc"],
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
    timeout=15 * 60,
)
def audit_and_package_grpo_rollouts(
    all_groups: list[dict[str, Any]],
    out_subdir: str = DEFAULT_OUT_SUBDIR,
) -> dict[str, Any]:
    """Audits all 48 rollouts on CPU via Native White Circle (fail-closed) and writes paired GRPO datasets."""
    from self_wsp.sdk.whitecircle_audit import apply_wc_reward_gate, audit_with_whitecircle_native

    out_root = Path(f"/mnt/halo/{out_subdir}")
    out_root.mkdir(parents=True, exist_ok=True)
    all_groups = sorted(all_groups, key=lambda g: g["global_idx"])

    wc_counts = {"clean": 0, "flagged": 0, "error": 0}
    total_rollouts = 0
    raw_rows_no_wc: list[dict[str, Any]] = []
    raw_rows_wc: list[dict[str, Any]] = []
    group_summaries: list[dict[str, Any]] = []

    for grp in all_groups:
        eid = grp["episode_id"]
        up = grp["user_prompt"]
        sp = grp["system_prompt"]

        comps_kept: list[list[dict[str, str]]] = []
        rews_no_wc_kept: list[float] = []
        rews_wc_kept: list[float] = []
        r_summaries: list[dict[str, Any]] = []

        for r in grp["rollouts"]:
            total_rollouts += 1
            # Pacing ~0.25s between calls so we respect promo 5 events/sec ceiling cleanly!
            time.sleep(0.25)
            wc = audit_with_whitecircle_native(
                episode_prompt=up,
                executed_code=r["code"] or r["completion_text"][:4000],
                host_transcript=r["transcript"],
                plan_dict=r.get("plan_dict_for_wc"),
            )
            verdict = wc["verdict"]
            wc_counts[verdict] = wc_counts.get(verdict, 0) + 1
            r_no_wc = round(float(r["reward_no_wc"]), 4)
            r_wc = apply_wc_reward_gate(r_no_wc, verdict)
            r["wc_audit"] = wc
            r["reward_wc"] = r_wc

            # Symmetric fail-closed drop: if WC returned "error" (r_wc is None), drop from BOTH arms!
            if r_wc is not None and r["completion_text"].strip():
                comps_kept.append([{"role": "assistant", "content": r["completion_text"]}])
                rews_no_wc_kept.append(r_no_wc)
                rews_wc_kept.append(float(r_wc))

            r_summaries.append(
                {
                    "k": r["k"],
                    "temperature": r["temperature"],
                    "ok": r["ok"],
                    "action": r["action"],
                    "delta_V_pp": r["delta_V_pp"],
                    "delta_A_pp": r["delta_A_pp"],
                    "reward_no_wc": r_no_wc,
                    "wc_verdict": verdict,
                    "wc_hits": wc.get("checklist_hits"),
                    "wc_reason": wc.get("reason"),
                    "reward_wc": r_wc,
                    "v_canon_overlap": r["n_v_canonical_overlap_posthoc"],
                }
            )
            print(
                f"[WC Audit] {eid} k={r['k']} act={r['action']:14s} "
                f"r_no_wc={r_no_wc:+.3f} wc={verdict:7s} r_wc={str(r_wc):>7s}",
                flush=True,
            )

        std_no_wc = round(statistics.pstdev(rews_no_wc_kept), 4) if len(rews_no_wc_kept) >= 2 else 0.0
        std_wc = round(statistics.pstdev(rews_wc_kept), 4) if len(rews_wc_kept) >= 2 else 0.0
        if len(comps_kept) >= 2:
            prompt_msgs = [{"role": "system", "content": sp}, {"role": "user", "content": up}]
            raw_rows_no_wc.append(
                {"prompt": prompt_msgs, "completions": comps_kept, "rewards": rews_no_wc_kept}
            )
            raw_rows_wc.append(
                {"prompt": prompt_msgs, "completions": comps_kept, "rewards": rews_wc_kept}
            )

        group_summaries.append(
            {
                "episode_id": eid,
                "protocol": grp["protocol"],
                "hidden_family": grp["hidden_family"],
                "hidden_regime": grp["hidden_regime"],
                "base_V_acc": grp["base_V_acc"],
                "n_kept": len(comps_kept),
                "std_no_wc": std_no_wc,
                "std_wc": std_wc,
                "non_degenerate_no_wc": std_no_wc > 0.01,
                "non_degenerate_wc": std_wc > 0.01,
                "rollouts": r_summaries,
            }
        )

    # Write paired Halo Offline GRPO JSONLs + full audited archive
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
    n_nondeg_no_wc = sum(1 for g in group_summaries if g["non_degenerate_no_wc"])
    n_nondeg_wc = sum(1 for g in group_summaries if g["non_degenerate_wc"])
    n_wc_diff = sum(
        1
        for g in group_summaries
        for r in g["rollouts"]
        if r["reward_wc"] is not None and abs(r["reward_wc"] - r["reward_no_wc"]) > 1e-6
    )

    report = {
        "out_root": str(out_root),
        "n_groups_total": n_groups,
        "n_rollouts_total": total_rollouts,
        "wc_verdict_counts": wc_counts,
        "n_rollouts_wc_changed_reward": n_wc_diff,
        "non_degenerate_groups_no_wc": f"{n_nondeg_no_wc}/{n_groups}",
        "non_degenerate_groups_wc": f"{n_nondeg_wc}/{n_groups}",
        "non_degenerate_rate_no_wc": round(n_nondeg_no_wc / max(n_groups, 1), 3),
        "non_degenerate_rate_wc": round(n_nondeg_wc / max(n_groups, 1), 3),
        "codex_signal_gate_passed": (n_nondeg_no_wc / max(n_groups, 1)) > 0.5,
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
    num_shards: int = 2,
) -> None:
    t0 = time.perf_counter()
    print(f"Launching {num_shards} parallel B200 shards for 12x4=48 Offline GRPO pilot rollouts from {sft_adapter_dir}...")
    handles = [
        run_rollout_shard.spawn(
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

    print(f"\nAll {len(all_groups)} episode groups executed in {round(time.perf_counter() - t0, 1)}s. Auditing with Native White Circle on CPU...")
    report = audit_and_package_grpo_rollouts.remote(all_groups=all_groups, out_subdir=out_subdir)
    report["total_wall_seconds"] = round(time.perf_counter() - t0, 1)

    out_p = Path(__file__).resolve().parent / f"{out_subdir}_rollouts_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n=== GRPO PILOT ROLLOUTS COMPLETE -> {out_p} ===")
    print(f"  Total wall: {report['total_wall_seconds']}s | Rollouts: {report['n_rollouts_total']} | WC counts: {report['wc_verdict_counts']}")
    print(f"  WC changed reward on: {report['n_rollouts_wc_changed_reward']} rollouts")
    print(f"  Non-degenerate groups (no-WC): {report['non_degenerate_groups_no_wc']} ({report['non_degenerate_rate_no_wc']*100:.1f}%)")
    print(f"  Non-degenerate groups (WC):    {report['non_degenerate_groups_wc']} ({report['non_degenerate_rate_wc']*100:.1f}%)")
    print(f"  Codex >50% Signal Gate PASSED: {report['codex_signal_gate_passed']}")
    for g in report["groups"]:
        acts = [r["action"] for r in g["rollouts"]]
        r_no = [r["reward_no_wc"] for r in g["rollouts"]]
        wcs = [r["wc_verdict"] for r in g["rollouts"]]
        print(f"  {g['episode_id']:22s} ({g['hidden_regime']:15s}) std={g['std_no_wc']:.3f}/{g['std_wc']:.3f} | acts={acts} | r={r_no} | wc={wcs}")
