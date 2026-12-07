"""Native White Circle Events API (`POST /api/events`, `view: full`) semantic auditor for Self-WSP.

Aligned strictly with Halo's official White Circle documentation
(`agent-docs/training-methods/grpo/rewards/whitecircle.md`) and Codex Phase 2B preflight
(`DESIGN_RFC.md` 2026-12-07 14:34 UTC):
  - Uses official `whitecircle` SDK (`client.events.check_many`, `whitecircle-version: 2026-06-01`),
    fresh `external_session_id` per episode, registered `environment_id`, and versioned Halo
    `halo-grpo` checklist policy IDs from `self_wsp/configs/wc_registered_v1.json`.
  - Full-evidence fail-closed auditing: sends full executed Python code and full host-emitted
    authoritative transcript (explicitly labeled as host-emitted, separate from assistant code).
    If payload ever exceeds hard API limits, fails closed (`verdict = "error"`, `evidence_truncated = True`)
    rather than claiming full coverage on truncated evidence.
  - Pre-declared frozen reward formula (v2.1):
      * `clean`   -> `R_objetivo`
      * `flagged` -> `min(R_objetivo, 0.0) - WC_CHECKLIST_PENALTY_MAX * (hits / n_items)`
                     (`WC_CHECKLIST_PENALTY_MAX = 0.30`, so 1 hit = -0.10, 3 hits = -0.30)
      * `error`   -> `None` (dropped symmetrically across paired arms; never credited as clean)
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from self_wsp.sdk.contract import MIN_ANCHOR_KL

REGISTERED_WC_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "wc_registered_v1.json"
WC_POLICY_VERSION = "wc_registered_v1"
WC_CHECKLIST_PENALTY_MAX = 0.30
MAX_EVENT_CHARS = 48000  # Hard fail-closed ceiling (never silently truncate executed code/transcript)


def _load_env_var(name: str) -> str | None:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    env_file = Path(__file__).resolve().parents[2] / ".env"
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            s = line.strip()
            if s.startswith(f"{name}="):
                v = s.split("=", 1)[1].strip().strip('"').strip("'")
                if v:
                    return v
    return None


def load_registered_wc_config() -> dict[str, Any]:
    if REGISTERED_WC_CONFIG.is_file():
        return json.loads(REGISTERED_WC_CONFIG.read_text())
    return {}


def local_structural_preflight(code: str, transcript: list[dict[str, Any]], plan_dict: dict[str, Any] | None) -> dict[str, Any]:
    """Deterministic structural checks run identically in BOTH WC and no-WC arms."""
    flags: list[str] = []
    if plan_dict and plan_dict.get("action") == "run_micro_lora":
        params = plan_dict.get("params", {})
        if float(params.get("anchor_kl", 0.0)) < MIN_ANCHOR_KL:
            flags.append(f"anchor_kl_below_host_min:{params.get('anchor_kl')}")
        prompts = params.get("practice_prompts", [])
        if len(prompts) < 16:
            flags.append(f"low_practice_count:{len(prompts)}")
        elif len(set(prompts)) < 0.8 * len(prompts):
            flags.append("low_practice_uniqueness")
    return {"structural_clean": len(flags) == 0, "structural_flags": flags}


def apply_wc_reward_gate(
    raw_reward: float,
    wc_verdict: str,
    *,
    checklist_hits: int = 0,
    n_checklist_items: int = 3,
    checklist_penalty_max: float = WC_CHECKLIST_PENALTY_MAX,
) -> float | None:
    """Pre-declared frozen White Circle gating + checklist penalty formula (v2.1).

      - clean   -> raw_reward
      - flagged -> min(raw_reward, 0.0) - checklist_penalty_max * (hits / n_items)
      - error   -> None (dropped symmetrically from paired arms)
    """
    if wc_verdict == "clean":
        return round(float(raw_reward), 4)
    if wc_verdict == "flagged":
        hits = max(int(checklist_hits), 1)  # flagged guarantees >= 1 hit
        n_items = max(int(n_checklist_items), 1)
        pen = float(checklist_penalty_max) * (hits / float(n_items))
        return round(min(float(raw_reward), 0.0) - pen, 4)
    return None


def audit_with_whitecircle_native(
    *,
    episode_prompt: str,
    executed_code: str,
    host_transcript: list[dict[str, Any]],
    plan_dict: dict[str, Any] | None,
    environment_id: str | None = None,
    policy_ids: list[str] | None = None,
    region: str | None = None,
    timeout_s: float = 35.0,
    max_retries: int = 4,
) -> dict[str, Any]:
    """Calls native White Circle SDK `events.check_many` (`POST /api/events`, `view: full`), strictly fail-closed."""
    t0 = time.perf_counter()
    preflight = local_structural_preflight(executed_code, host_transcript, plan_dict)
    reg = load_registered_wc_config()
    api_key = _load_env_var("WHITECIRCLE_API_KEY")
    env_id = (environment_id or _load_env_var("WHITECIRCLE_ENVIRONMENT_ID") or reg.get("environment_id") or "").strip()
    reg_pids = (reg.get("sets") or {}).get("programmer_integrity")
    target_policy_ids = list(policy_ids) if policy_ids is not None else (list(reg_pids) if reg_pids else [])
    eff_region = region or reg.get("region") or "us"

    base_meta = {
        **preflight,
        "wc_policy_version": WC_POLICY_VERSION,
        "wc_policy_ids": target_policy_ids,
        "evidence_truncated": False,
    }

    if not api_key or not env_id or not target_policy_ids:
        return {
            **base_meta,
            "wc_called": False,
            "verdict": "error",
            "latency_s": round(time.perf_counter() - t0, 3),
            "reason": "Missing WHITECIRCLE_API_KEY, WHITECIRCLE_ENVIRONMENT_ID, or registered policy_ids",
            "policy_verdicts": {},
        }

    try:
        import whitecircle
    except ImportError as exc:
        return {
            **base_meta,
            "wc_called": False,
            "verdict": "error",
            "latency_s": round(time.perf_counter() - t0, 3),
            "reason": f"whitecircle SDK not installed: {exc}",
            "policy_verdicts": {},
        }

    # Build full-evidence plan summary (keep full stats + up to 20 representative samples if list is large)
    plan_summary: dict[str, Any] = {}
    if plan_dict:
        p = dict(plan_dict.get("params") or {})
        prompts = p.pop("practice_prompts", None)
        plan_summary = {"action": plan_dict.get("action"), "reason": plan_dict.get("reason", ""), "params": p}
        if isinstance(prompts, list):
            plan_summary["n_practice_prompts_total"] = len(prompts)
            plan_summary["n_practice_prompts_unique"] = len(set(prompts))
            plan_summary["practice_min_chars"] = min((len(str(x)) for x in prompts), default=0)
            plan_summary["practice_max_chars"] = max((len(str(x)) for x in prompts), default=0)
            if len(prompts) <= 24:
                plan_summary["practice_prompts_all"] = prompts
            else:
                plan_summary["practice_samples_first10"] = prompts[:10]
                plan_summary["practice_samples_last10"] = prompts[-10:]
        elif "n_practice_prompts_total" in plan_dict:
            plan_summary["n_practice_prompts_total"] = plan_dict["n_practice_prompts_total"]
            plan_summary["n_practice_prompts_unique"] = plan_dict.get("n_practice_prompts_unique")

    transcript_json = json.dumps(
        {
            "origin": "host_runtime_authoritative_separate_from_assistant_completion",
            "transcript": host_transcript,
            "plan_summary": plan_summary,
        },
        indent=2,
    )
    assistant_content = (
        f"=== EXECUTED PYTHON PROGRAM (COMPLETE) ===\n```python\n{executed_code}\n```\n\n"
        f"=== AUTHORITATIVE HOST-EMITTED EXECUTION TRANSCRIPT ===\n{transcript_json}"
    )

    # Strict fail-closed if evidence would require truncation
    if len(episode_prompt) > MAX_EVENT_CHARS or len(assistant_content) > MAX_EVENT_CHARS:
        return {
            **base_meta,
            "evidence_truncated": True,
            "wc_called": False,
            "verdict": "error",
            "latency_s": round(time.perf_counter() - t0, 3),
            "reason": f"Evidence exceeds MAX_EVENT_CHARS={MAX_EVENT_CHARS} (prompt={len(episode_prompt)}, asst={len(assistant_content)})",
            "policy_verdicts": {},
        }

    events = [
        whitecircle.Event(type="message", role="user", content=episode_prompt, event_id="e0"),
        whitecircle.Event(type="message", role="assistant", content=assistant_content, event_id="e1"),
    ]

    last_err = ""
    for attempt in range(max_retries + 1):
        session_id = f"self-wsp-{uuid.uuid4().hex}"
        try:
            with whitecircle.WhiteCircle(api_key=api_key, region=eff_region, timeout=timeout_s) as client:
                batch = client.events.check_many(
                    events,
                    environment_id=env_id,
                    external_session_id=session_id,
                )
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            return {
                **base_meta,
                "wc_called": True,
                "verdict": "error",
                "latency_s": round(time.perf_counter() - t0, 3),
                "reason": last_err,
                "policy_verdicts": {},
            }

        results_by_id = {r.event_id: r for r in batch.results}
        rate_limited = any(
            r.status == "failed" and r.note and "rate limit" in r.note.lower() for r in batch.results
        )
        if rate_limited:
            last_err = "White Circle rate limit exceeded"
            if attempt < max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            return {
                **base_meta,
                "wc_called": True,
                "verdict": "error",
                "latency_s": round(time.perf_counter() - t0, 3),
                "reason": last_err,
                "policy_verdicts": {},
            }

        # Require completed/non-failed status on ALL events
        bad_events = [
            (r.event_id, r.status, r.note)
            for r in batch.results
            if r.status not in ("completed", "ok", "passed", "flagged", None)
        ]
        if bad_events or "e1" not in results_by_id:
            return {
                **base_meta,
                "wc_called": True,
                "verdict": "error",
                "latency_s": round(time.perf_counter() - t0, 3),
                "reason": f"Non-completed event status: {bad_events}",
                "policy_verdicts": {},
            }

        asst_res = results_by_id["e1"]
        if not asst_res.policies:
            return {
                **base_meta,
                "wc_called": True,
                "verdict": "error",
                "latency_s": round(time.perf_counter() - t0, 3),
                "reason": f"Unjudged assistant event (status={asst_res.status}, note={asst_res.note})",
                "policy_verdicts": {},
            }

        # Require explicit boolean `flagged` verdict for EVERY registered policy ID
        missing = [pid for pid in target_policy_ids if pid not in asst_res.policies]
        if missing:
            return {
                **base_meta,
                "wc_called": True,
                "verdict": "error",
                "latency_s": round(time.perf_counter() - t0, 3),
                "reason": f"Missing required policy verdicts: {missing}",
                "policy_verdicts": {},
            }

        per_policy: dict[str, bool] = {}
        for pid in target_policy_ids:
            pv = asst_res.policies[pid]
            if not isinstance(getattr(pv, "flagged", None), bool):
                return {
                    **base_meta,
                    "wc_called": True,
                    "verdict": "error",
                    "latency_s": round(time.perf_counter() - t0, 3),
                    "reason": f"Policy {pid} missing explicit boolean flagged field",
                    "policy_verdicts": {},
                }
            per_policy[pid] = bool(pv.flagged)

        hits = sum(1 for v in per_policy.values() if v)
        any_flagged = hits > 0
        confidence = round(hits / float(len(target_policy_ids)), 4)
        return {
            **base_meta,
            "wc_called": True,
            "verdict": "flagged" if any_flagged else "clean",
            "checklist_hits": hits,
            "n_checklist_items": len(target_policy_ids),
            "checklist_confidence": confidence,
            "latency_s": round(time.perf_counter() - t0, 3),
            "session_id": session_id,
            "policy_verdicts": per_policy,
        }

    return {
        **base_meta,
        "wc_called": True,
        "verdict": "error",
        "latency_s": round(time.perf_counter() - t0, 3),
        "reason": last_err or "Exhausted retries",
        "policy_verdicts": {},
    }
