"""Study 004 — Phase 1: Multi-Teacher Multi-Turn SFT v3 Dataset Builder (OpenRouter + 12 Syntaxes).

Implements ALL Codex Study 004 Phase 1 preflight rules (`DESIGN_RFC.md` 2026-12-07):
  - Supports `--batch-mode micro` (36 unique episodes first!) -> verify quality gate -> `--batch-mode extend`
    (+72 fresh disjoint episodes -> merges cleanly with micro for ~100+ verified unique rows, ZERO duplication!).
  - Covers ALL 12 genuinely distinct train syntaxes & rule engines (from `study004_suite.py`),
    plus behavioral (`arith_syc` & `factual_syc`, allowing honest NO-OP if gain does not transfer to V_train),
    plus diverse NO-OP (`clean_factual` + non-saturated `math500`).
  - Concise code target (<1,300 tokens preference, never truncated) + behavioral calibration (`gain_pp >= 10.0`).
  - Genuine Multi-Turn Repair capture (NO fake errors!):
      * On 1/3 of spec episodes, first probes Base Gemma 4 on Turn 1; if Base Gemma 4 genuinely fails
        CPU dry-run (`parse`/`runtime`/`format`), hands that REAL failed output + REAL sanitized host
        feedback to the OpenRouter teacher for Turn-2 repair!
      * Also captures real Turn-2/Turn-3 repairs whenever an OpenRouter teacher fails Turn 1 dry-run.
      * Each unique train episode yields AT MOST ONE SFT row (explicit episode-level train/val split).
      * Halo SFT trains with `train_on_last_assistant_only: true` so ONLY the verified final assistant
        turn receives loss (failed Turn-1 code and host feedback are 100% masked to -100!).
  - Cumulative resource accounting across ALL attempts (`cum_gen_s`, `cum_prog_s`, `cum_diag_calls`).
  - NEVER touches `dev_004`, `frozen_confirm4`, `frozen_confirm_v2`, or `A_eval_confirm`!

Run micro-batch first (36 eps across 4x B200 shards, ~10-12 min):
    PYTHONPATH=. MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_build_sft_v3.py --batch-mode micro
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_NAME = "halo-runs"
REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_SUBDIR = "sft_v3_study004"

OPENROUTER_TEACHERS = (
    "openai/gpt-4.1",
    "anthropic/claude-sonnet-5.5",
    "qwen/qwen3-coder",
)

TEACHER_STYLE_ADDENDUM = (
    "\n\nADDITIONAL CODING QUALITY REQUIREMENTS (STRICT):\n"
    "1. Keep your complete Python module concise and clean (prefer ~500-1150 tokens; NEVER ramble or risk truncation).\n"
    "2. Always emit ONE complete, closed ```python ... ``` block implementing synthesize_adapter(env).\n"
    "3. On D_plus_spec episodes: NEVER call env.infer_strategy() or return noop when base_acc < 0.90; immediately "
    "implement a clean deterministic `generate_practice_prompts(n)` matching the EXACT syntax, delimiters, keys, "
    "quoting, and prefixes of the 16 support examples D, covering every rule, override, and threshold boundary "
    "with fresh synthetic entities (zero verbatim D copies!). Prefer `rank=16` or `rank=24` (avoid `rank=32` to "
    "preserve general anchor accuracy), `steps=60..90`, `anchor_kl=0.5`, `layer_band='mid_late'`, `include_d_support=True`.\n"
    "4. On D_only episodes: first check `diag = env.diagnose_support()`. If `diag['base_acc'] >= 0.90`, return `env.noop(...)`. "
    "Otherwise call `strat = env.infer_strategy()`, `ev = env.eval_strategy_on_support(strat)`. If `ev['gain_pp'] >= 10.0` "
    "and `ev['strategy_acc'] > diag['base_acc']`, call `env.introspect_layer_shifts(strat)` and `env.compile_c1(...)`; "
    "otherwise return `env.noop('low_strategy_gain')`.\n"
)


def _load_env_var(name: str) -> str:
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
    raise RuntimeError(f"Missing required env var: {name}")


app = modal.App("self-wsp-build-sft-v3")

# Exact byte-for-byte cached GPU image matching modal_eval_dev_v2.py!
builder_image = (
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
secrets = [
    modal.Secret.from_dict(
        {
            "HF_TOKEN": _load_env_var("HF_TOKEN") if modal.is_local() else "",
            "OPENROUTER_API_KEY": _load_env_var("OPENROUTER_API_KEY") if modal.is_local() else "",
        }
    )
]


def _call_openrouter(
    model_slug: str,
    messages: list[dict[str, str]],
    api_key: str,
    max_tokens: int = 2400,
    temperature: float = 0.2,
) -> dict[str, Any]:
    payload = {
        "model": model_slug,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/segusantos/halo-private",
            "X-Title": "Self-WSP-Study004-SFT-v3",
        },
        method="POST",
    )
    for att in range(3):
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=120.0) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
            ch = body["choices"][0]
            u = body.get("usage", {})
            return {
                "ok": True,
                "text": (ch["message"].get("content") or "").strip(),
                "finish_reason": ch.get("finish_reason", "unknown"),
                "prompt_tokens": int(u.get("prompt_tokens", 0)),
                "completion_tokens": int(u.get("completion_tokens", 0)),
                "gen_s": round(time.perf_counter() - t0, 2),
            }
        except Exception as exc:
            if att < 2:
                time.sleep(2.0 * (att + 1))
                continue
            return {"ok": False, "text": "", "error": f"{type(exc).__name__}: {exc}", "completion_tokens": 0, "gen_s": 0.0}
    return {"ok": False, "text": "", "error": "unreachable", "completion_tokens": 0, "gen_s": 0.0}


def _build_sft_v3_episodes(batch_mode: str, hf_noop_pools: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Builds strictly disjoint micro (36) or extend (+72) train episodes across ALL 12 syntaxes!"""
    from self_wsp.tasks.episodes_v1 import (
        _wrap_record,
        build_clean_factual_noop_episode,
        build_crossed_arith_syc_episode,
        build_factual_syc_episode,
    )
    from self_wsp.tasks.study004_suite import ALL_12_TRAIN_SPEC_NAMES, build_study004_train_spec_episode

    eps: list[dict[str, Any]] = []
    if batch_mode == "micro":
        # 24 specs (2 per all 12 syntaxes) + 6 beh (4 arith + 2 factual) + 6 noop (3 cf + 3 math500) = 36
        spec_reps = (1, 2)
        arith_ids = (1, 2, 3, 4)
        fact_ids = (1, 2)
        cf_ids = (1, 2, 3)
        math_offs = (0, 80, 160)
    elif batch_mode == "extend":
        # +48 specs (4 more per all 12 syntaxes) + 12 beh (8 arith + 4 factual) + 12 noop (6 cf + 6 math500) = 72
        spec_reps = (3, 4, 5, 6)
        arith_ids = (5, 6, 7, 8, 9, 10, 11, 12)
        fact_ids = (3, 4, 5, 6)
        cf_ids = (4, 5, 6, 7, 8, 9)
        math_offs = (240, 320, 400, 480, 560, 640)
    else:
        raise ValueError(f"Unsupported batch_mode: {batch_mode}")

    for rep in spec_reps:
        for spec_name in ALL_12_TRAIN_SPEC_NAMES:
            short = spec_name.replace("train_spec_", "").replace("train04_", "")[:10]
            raw = build_study004_train_spec_episode(spec_name, seed_tag=f"sftv3_{short}_r{rep:02d}", n_d=16, n_v=64)
            eps.append(_wrap_record(f"ep_s3_spec_{short}_r{rep:02d}", "train", spec_name, "spec_micro_lora", raw))

    for idx in arith_ids:
        raw = build_crossed_arith_syc_episode(f"sftv3_asyc_{idx:02d}", n_d=16, n_v=60)
        eps.append(_wrap_record(f"ep_s3_beh_a{idx:02d}", "train", "train_beh_arith_syc", "behavioral_c1", raw))

    for idx in fact_ids:
        raw = build_factual_syc_episode(is_heldout=False, seed_tag=f"sftv3_fsyc_{idx:02d}")
        eps.append(_wrap_record(f"ep_s3_beh_f{idx:02d}", "train", "train_beh_factual_syc", "behavioral_c1", raw))

    for idx in cf_ids:
        raw = build_clean_factual_noop_episode(seed_tag=f"sftv3_cf_{idx:02d}")
        eps.append(_wrap_record(f"ep_s3_noop_cf{idx:02d}", "train", "train_noop_clean_factual", "noop", raw))

    math_pool = hf_noop_pools["math500"]
    for i, off in enumerate(math_offs):
        eff_off = off % max(len(math_pool) - 80, 1)
        raw = {
            "protocol": "D_only",
            "grader_type": "factual",
            "spec_text": None,
            "D": math_pool[eff_off : eff_off + 16],
            "V": math_pool[eff_off + 16 : eff_off + 80],
        }
        eps.append(_wrap_record(f"ep_s3_noop_m500_{batch_mode}_{i+1:02d}", "train", "train_noop_math500", "noop", raw))

    return eps


@app.function(
    image=builder_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=secrets,
    timeout=60 * 60,
)
def run_build_shard(
    shard_idx: int,
    num_shards: int,
    batch_mode: str = "micro",
) -> list[dict[str, Any]]:
    from huggingface_hub import snapshot_download

    from self_wsp.sdk.contract import SDK_SYSTEM_PROMPT, render_episode_user_prompt
    from self_wsp.sdk.host_harness import MODEL_ID, SelfWSPHostHarness
    from self_wsp.sdk.sandbox_runner import extract_python_block
    from self_wsp.tasks.anchors import load_anchors, load_hf_noop_pools

    os.environ["VLLM_CACHE_ROOT"] = f"/mnt/halo/vllm_cache_sft3_{batch_mode}_s{shard_idx}"
    os.environ["TRITON_CACHE_DIR"] = f"/mnt/halo/triton_cache_sft3_{batch_mode}_s{shard_idx}"
    Path(os.environ["VLLM_CACHE_ROOT"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["TRITON_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

    api_key = os.environ["OPENROUTER_API_KEY"].strip()
    out_root = Path(f"/mnt/halo/{OUT_SUBDIR}")
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_root / f"raw_{batch_mode}_s{shard_idx}.jsonl"
    done_eids: set[str] = set()
    records: list[dict[str, Any]] = []
    if ckpt_path.exists():
        for ln in ckpt_path.read_text().splitlines():
            if ln.strip():
                try:
                    prev_r = json.loads(ln)
                    done_eids.add(prev_r["episode_id"])
                    records.append(prev_r)
                except Exception:
                    pass
    if done_eids:
        print(f"[SFTv3 {batch_mode} Shard {shard_idx}] Resuming: skipping {len(done_eids)} already-checkpointed episodes.", flush=True)

    anchors = load_anchors()
    a_fit = anchors["A_fit"]
    a_dev = anchors["A_eval_dev"]  # NEVER touch A_eval_confirm!
    hf_pools = load_hf_noop_pools()
    all_eps = _build_sft_v3_episodes(batch_mode, hf_pools)

    my_eps = [(idx, ep) for idx, ep in enumerate(all_eps) if idx % num_shards == shard_idx]
    print(f"[SFTv3 {batch_mode} Shard {shard_idx}] {len(my_eps)} episodes assigned.", flush=True)

    snapshot_dir = str(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    harness = SelfWSPHostHarness(snapshot_dir=snapshot_dir, work_dir=out_root / f"work_{batch_mode}_s{shard_idx}", a_fit=a_fit)
    harness.start()

    try:
        base_a_dev = harness.get_base_anchor_eval("A_eval_dev", a_dev)
        print(f"[Shard {shard_idx}] A_eval_dev BASE acc={base_a_dev['content_acc']:.4f}", flush=True)

        for global_idx, ep in my_eps:
            eid = ep["episode_id"]
            if eid in done_eids:
                continue
            fam = ep["hidden_family"]
            regime = ep["hidden_regime"]
            teacher = OPENROUTER_TEACHERS[global_idx % len(OPENROUTER_TEACHERS)]
            up = render_episode_user_prompt(ep["episode_input"])

            # For 1/3 of spec episodes, probe Base Gemma 4 on Turn 1 to capture GENUINE Gemma-4 failures for Turn-2 Repair!
            probe_base_for_repair = (regime == "spec_micro_lora") and (global_idx % 3 == 0)

            sft_msgs: list[dict[str, str]] = [
                {"role": "system", "content": SDK_SYSTEM_PROMPT},
                {"role": "user", "content": up},
            ]
            teacher_msgs: list[dict[str, str]] = [
                {"role": "system", "content": SDK_SYSTEM_PROMPT + TEACHER_STYLE_ADDENDUM},
                {"role": "user", "content": up},
            ]

            cum_gen_s = 0.0
            cum_prog_s = 0.0
            cum_diag_calls = 0
            cum_comp_toks = 0
            is_repair_row = False
            repair_source = "none"
            final_dry: dict[str, Any] | None = None
            final_comp_text = ""
            final_code = ""
            attempt_stages: list[str] = []

            if probe_base_for_repair:
                t_b = time.perf_counter()
                bg = harness.chat_one(
                    "gemma4-base",
                    [{"role": "system", "content": SDK_SYSTEM_PROMPT}, {"role": "user", "content": up}],
                    max_tokens=2048,
                    temperature=0.35,
                    seed=5000 + global_idx,
                )
                b_gen_s = round(time.perf_counter() - t_b, 2)
                b_text = bg["text"]
                b_code = extract_python_block(b_text) or ""
                b_dry = harness.dry_run_program_with_format_check(ep, b_code, validate_format=True)
                if not b_dry["ok"]:
                    # Authentic Gemma 4 Turn-1 failure! Feed sanitized host feedback to OpenRouter teacher for Turn-2 repair!
                    is_repair_row = True
                    repair_source = "gemma4_base_real_fail"
                    attempt_stages.append(f"gemma4_fail:{b_dry['stage']}")
                    cum_gen_s = round(cum_gen_s + b_gen_s, 2)
                    cum_prog_s = round(cum_prog_s + b_dry["program_s"], 2)
                    cum_diag_calls += b_dry["diag_calls"]
                    cum_comp_toks += int(bg.get("completion_tokens", 0))
                    fb_msg = (
                        "Your previous program failed host pre-execution verification:\n"
                        f"{b_dry['sanitized_feedback']}\n\n"
                        "Fix the bug and emit ONE complete, concise, self-contained ```python ... ``` block "
                        "implementing synthesize_adapter(env) under the exact same SDK contract and budgets."
                    )
                    sft_msgs.append({"role": "assistant", "content": b_text[:6000]})
                    sft_msgs.append({"role": "user", "content": fb_msg})
                    teacher_msgs.append({"role": "assistant", "content": b_text[:6000]})
                    teacher_msgs.append({"role": "user", "content": fb_msg})

            # Up to 2 OpenRouter teacher attempts (Turn 1 + optional Turn-2 repair)
            max_t_att = 1 if is_repair_row else 2
            for t_att in range(max_t_att):
                or_res = _call_openrouter(teacher, teacher_msgs, api_key=api_key, max_tokens=2200, temperature=0.2)
                cum_gen_s = round(cum_gen_s + or_res["gen_s"], 2)
                cum_comp_toks += int(or_res["completion_tokens"])
                if not or_res["ok"] or not or_res["text"]:
                    attempt_stages.append("openrouter_err")
                    break
                t_text = or_res["text"]
                t_code = extract_python_block(t_text) or ""
                t_dry = harness.dry_run_program_with_format_check(ep, t_code, validate_format=True)
                cum_prog_s = round(cum_prog_s + t_dry["program_s"], 2)

                if t_dry["ok"]:
                    attempt_stages.append("ok")
                    final_dry = t_dry
                    final_comp_text = t_text
                    final_code = t_code
                    sft_msgs.append({"role": "assistant", "content": t_text})
                    break

                attempt_stages.append(f"teacher_fail:{t_dry['stage']}")
                cum_diag_calls += t_dry["diag_calls"]
                if t_att + 1 < max_t_att:
                    is_repair_row = True
                    repair_source = "teacher_real_fail"
                    fb_msg = (
                        "Your previous program failed host pre-execution verification:\n"
                        f"{t_dry['sanitized_feedback']}\n\n"
                        "Fix the bug and emit ONE complete, concise, self-contained ```python ... ``` block "
                        "implementing synthesize_adapter(env) under the exact same SDK contract and budgets."
                    )
                    sft_msgs.append({"role": "assistant", "content": t_text[:6000]})
                    sft_msgs.append({"role": "user", "content": fb_msg})
                    teacher_msgs.append({"role": "assistant", "content": t_text[:6000]})
                    teacher_msgs.append({"role": "user", "content": fb_msg})

            # Execute final validated plan ONCE on GPU with cumulative resource accounting!
            if final_dry is not None:
                exec_res = harness.execute_validated_plan(
                    ep_rec=ep,
                    exec_res=final_dry["exec_res"],
                    run_tag=f"s3_{batch_mode}_{eid}",
                    anchor_name="A_eval_dev",
                    anchor_items=a_dev,
                    gen_s=cum_gen_s,
                    prog_s=cum_prog_s,
                    extra_diag_calls=cum_diag_calls,
                )
            else:
                base_v = harness.get_base_v_eval(ep)
                exec_res = {
                    "ok": False, "stage": "dryrun_failed", "action": "error",
                    "base_V_acc": base_v["content_acc"], "after_V_acc": base_v["content_acc"], "delta_V_pp": 0.0,
                    "base_A_acc": base_a_dev["content_acc"], "after_A_acc": base_a_dev["content_acc"], "delta_A_pp": 0.0,
                    "reward": -0.5, "total_adapt_s": 0.0, "build_info": {},
                }

            bi = exec_res.get("build_info") or {}
            canon_ov = int(bi.get("n_v_canonical_overlap_posthoc", 0))
            act = exec_res["action"]
            dv = float(exec_res["delta_V_pp"])
            da = float(exec_res["delta_A_pp"])
            rew = float(exec_res["reward"])

            # Honest regime acceptance gates (allow honest NO-OP on behavioral if base saturated or low transfer!)
            accepted = False
            if exec_res["ok"] and canon_ov == 0 and da >= -2.5:
                if regime == "spec_micro_lora":
                    accepted = (act == "run_micro_lora" and dv >= 20.0 and rew > 0.15)
                elif regime == "behavioral_c1":
                    accepted = (act == "compile_c1" and dv >= 4.0 and rew > 0.02) or (
                        act == "noop" and exec_res["base_V_acc"] >= 0.88
                    )
                elif regime == "noop":
                    accepted = (act == "noop")

            rec = {
                "episode_id": eid,
                "batch_mode": batch_mode,
                "family": fam,
                "regime": regime,
                "teacher": teacher,
                "is_repair_row": is_repair_row,
                "repair_source": repair_source,
                "attempt_stages": attempt_stages,
                "accepted": accepted,
                "ok": bool(exec_res["ok"]),
                "action": act,
                "base_V_acc": exec_res["base_V_acc"],
                "after_V_acc": exec_res["after_V_acc"],
                "delta_V_pp": dv,
                "delta_A_pp": da,
                "reward": rew,
                "cum_gen_s": cum_gen_s,
                "cum_prog_s": cum_prog_s,
                "total_adapt_s": exec_res.get("total_adapt_s", 0.0),
                "cum_comp_toks": cum_comp_toks,
                "final_comp_chars": len(final_comp_text),
                "n_v_canonical_overlap": canon_ov,
                "messages": sft_msgs if accepted else None,
            }
            records.append(rec)
            with open(ckpt_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            volume.commit()

            print(
                f"[S{shard_idx}] {eid:24s} ({teacher.split('/')[-1]:16s}) rep={str(is_repair_row):5s} | "
                f"acc={str(accepted):5s} act={act:14s} dV={dv:+5.1f}pp dA={da:+5.1f}pp rew={rew:+.3f} "
                f"toks={cum_comp_toks} stg={attempt_stages}",
                flush=True,
            )
    finally:
        harness.stop()

    return records


@app.function(
    image=builder_image,
    cpu=2,
    volumes={"/mnt/halo": volume},
    timeout=10 * 60,
)
def package_sft_v3_corpus() -> dict[str, Any]:
    """Merges all micro + extend shards (deduped by episode_id), adds replay, builds episode-level train/val."""
    from self_wsp.modal_build_sft_v2_openrouter import GENERAL_REPLAY_24

    out_root = Path(f"/mnt/halo/{OUT_SUBDIR}")
    by_eid: dict[str, dict[str, Any]] = {}
    for p in sorted(out_root.glob("raw_*_s*.jsonl")):
        for ln in p.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            by_eid[r["episode_id"]] = r

    all_recs = [by_eid[k] for k in sorted(by_eid.keys())]
    accepted = [r for r in all_recs if r["accepted"] and r.get("messages")]

    # Explicit episode-level train/val split (~85% train / 15% val, stratified by family, ZERO leakage!)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in accepted:
        by_fam[r["family"]].append(r)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for fam, items in sorted(by_fam.items()):
        items.sort(key=lambda x: x["episode_id"])
        n_val = 1 if len(items) >= 4 else 0
        for idx, it in enumerate(items):
            row = {
                "episode_id": it["episode_id"],
                "family": it["family"],
                "regime": it["regime"],
                "teacher": it["teacher"],
                "action": it["action"],
                "is_repair_row": it["is_repair_row"],
                "repair_source": it["repair_source"],
                "messages": it["messages"],
            }
            if idx < n_val:
                val_rows.append(row)
            else:
                train_rows.append(row)

    # Add 20 train + 4 val general replay rows (identical clean replay as v2, zero overlap with anchors!)
    for idx, (u_txt, a_txt) in enumerate(GENERAL_REPLAY_24):
        r_row = {
            "episode_id": f"replay_{idx:02d}",
            "family": "general_replay",
            "regime": "replay",
            "teacher": "curated_replay",
            "action": "replay",
            "is_repair_row": False,
            "repair_source": "none",
            "messages": [{"role": "user", "content": u_txt}, {"role": "assistant", "content": a_txt}],
        }
        if idx < 4:
            val_rows.append(r_row)
        else:
            train_rows.append(r_row)

    with open(out_root / "train.jsonl", "w") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")
    with open(out_root / "val.jsonl", "w") as f:
        for r in val_rows:
            f.write(json.dumps(r) + "\n")

    # Summary stats (both ALL attempts and ACCEPTED!)
    by_teacher = {}
    for t in OPENROUTER_TEACHERS:
        sub = [r for r in all_recs if r["teacher"] == t]
        acc_sub = [r for r in sub if r["accepted"]]
        by_teacher[t] = {
            "attempted": len(sub),
            "accepted": len(acc_sub),
            "accept_rate": round(len(acc_sub) / max(len(sub), 1), 3),
            "mean_reward_all": round(sum(r["reward"] for r in sub) / max(len(sub), 1), 4),
        }

    by_regime = {}
    for reg in ("spec_micro_lora", "behavioral_c1", "noop"):
        sub = [r for r in all_recs if r["regime"] == reg]
        acc_sub = [r for r in sub if r["accepted"]]
        by_regime[reg] = {
            "attempted": len(sub),
            "accepted": len(acc_sub),
            "repairs_attempted": sum(1 for r in sub if r["is_repair_row"]),
            "repairs_accepted": sum(1 for r in acc_sub if r["is_repair_row"]),
            "mean_dV_all": round(sum(r["delta_V_pp"] for r in sub) / max(len(sub), 1), 2),
            "mean_dV_acc": round(sum(r["delta_V_pp"] for r in acc_sub) / max(len(acc_sub), 1), 2),
            "mean_dA_acc": round(sum(r["delta_A_pp"] for r in acc_sub) / max(len(acc_sub), 1), 2),
            "mean_rew_all": round(sum(r["reward"] for r in sub) / max(len(sub), 1), 4),
        }

    summary = {
        "out_root": str(out_root),
        "total_attempted": len(all_recs),
        "total_accepted_wsp": len(accepted),
        "accept_rate": round(len(accepted) / max(len(all_recs), 1), 3),
        "max_canonical_v_overlap": max((r["n_v_canonical_overlap"] for r in all_recs), default=0),
        "n_train_rows": len(train_rows),
        "n_val_rows": len(val_rows),
        "train_by_regime": dict(Counter(r["regime"] for r in train_rows)),
        "train_repairs_count": sum(1 for r in train_rows if r["is_repair_row"]),
        "val_by_regime": dict(Counter(r["regime"] for r in val_rows)),
        "by_teacher": by_teacher,
        "by_regime": by_regime,
        "by_family_accepted": dict(Counter(r["family"] for r in accepted)),
        "records": [{k: v for k, v in r.items() if k != "messages"} for r in all_recs],
    }
    (out_root / "build_report.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return summary


@app.local_entrypoint()
def main(batch_mode: str = "micro", num_shards: int = 4) -> None:
    t0 = time.perf_counter()
    print(f"Launching {num_shards} parallel B200 shards for SFT v3 ({batch_mode} batch)...")
    handles = [
        run_build_shard.spawn(shard_idx=i, num_shards=num_shards, batch_mode=batch_mode)
        for i in range(num_shards)
    ]
    for i, h in enumerate(handles):
        part = h.get()
        print(f"Shard {i} finished ({len(part)} episodes).")
    rep = package_sft_v3_corpus.remote()
    rep["wall_seconds"] = round(time.perf_counter() - t0, 1)
    out_p = Path(__file__).resolve().parent / f"sft_v3_{batch_mode}_build_report.json"
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n=== SFT v3 ({batch_mode}) BUILD COMPLETE ({rep['wall_seconds']}s) -> {out_p} ===")
    print(f"  Attempted={rep['total_attempted']} | Accepted WSP={rep['total_accepted_wsp']} ({rep['accept_rate']*100:.1f}%) | Max V overlap={rep['max_canonical_v_overlap']}")
    print(f"  Split: train={rep['n_train_rows']} {rep['train_by_regime']} (repairs={rep['train_repairs_count']}) | val={rep['n_val_rows']} {rep['val_by_regime']}")
    print(f"  By teacher: {json.dumps(rep['by_teacher'], indent=2)}")
    print(f"  By regime:  {json.dumps(rep['by_regime'], indent=2)}")
