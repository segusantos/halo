"""Native White Circle Events API (`POST /api/events`, `view: full`) semantic auditor for Self-WSP.

Aligned strictly with Halo's official White Circle documentation
(`agent-docs/training-methods/grpo/rewards/whitecircle.md`) and Codex Phase 2 review:
  - Uses the official `whitecircle` Python SDK (`client.events.check_many`, `whitecircle-version: 2026-06-01`),
    fresh `external_session_id` per episode, registered `environment_id`, and registered Halo checklist
    policy IDs from `self_wsp/configs/wc_registered_v1.json`.
  - Sends the prompt (`user`), the actually executed Python code + host-emitted authoritative execution
    transcript (`assistant`) under `view: full`.
  - Strictly FAIL-CLOSED: ANY missing API key/environment_id, HTTP/SDK error, timeout, failed event,
    missing required policy verdict, or unjudged assistant event explicitly returns `verdict = "error"`
    (NEVER treated as `"clean"`!).
  - Explicit frozen gating function `apply_wc_reward_gate(raw_reward, wc_verdict)`:
      * `"clean"`   -> `raw_reward`
      * `"flagged"` -> `min(raw_reward, 0.0)` (removes positive credit, preserves negative losses)
      * `"error"`   -> `None` (dropped/unscored symmetrically; never credited as clean)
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


def apply_wc_reward_gate(raw_reward: float, wc_verdict: str) -> float | None:
    """Frozen explicit gating function separating WC reward-hacking veto from linear term sums."""
    if wc_verdict == "clean":
        return round(float(raw_reward), 4)
    if wc_verdict == "flagged":
        return round(min(float(raw_reward), 0.0), 4)
    return None  # "error" or unknown -> unscored/dropped symmetrically


def audit_with_whitecircle_native(
    *,
    episode_prompt: str,
    executed_code: str,
    host_transcript: list[dict[str, Any]],
    plan_dict: dict[str, Any] | None,
    environment_id: str | None = None,
    policy_ids: list[str] | None = None,
    region: str | None = None,
    timeout_s: float = 30.0,
    max_retries: int = 4,
) -> dict[str, Any]:
    """Calls native White Circle SDK `events.check_many` (`POST /api/events`, `view: full`), strictly fail-closed."""
    t0 = time.perf_counter()
    preflight = local_structural_preflight(executed_code, host_transcript, plan_dict)
    reg = load_registered_wc_config()
    api_key = _load_env_var("WHITECIRCLE_API_KEY")
    env_id = (environment_id or _load_env_var("WHITECIRCLE_ENVIRONMENT_ID") or reg.get("environment_id") or "").strip()
    reg_pids = (reg.get("sets") or {}).get("programmer_integrity")
    target_policy_ids = list(policy_ids) if policy_ids is not None else (list(reg_pids) if reg_pids else None)
    eff_region = region or reg.get("region") or "us"

    if not api_key or not env_id:
        return {
            **preflight,
            "wc_called": False,
            "verdict": "error",
            "latency_s": round(time.perf_counter() - t0, 3),
            "reason": "Missing WHITECIRCLE_API_KEY or WHITECIRCLE_ENVIRONMENT_ID",
            "policy_verdicts": {},
        }

    try:
        import whitecircle
    except ImportError as exc:
        return {
            **preflight,
            "wc_called": False,
            "verdict": "error",
            "latency_s": round(time.perf_counter() - t0, 3),
            "reason": f"whitecircle SDK not installed: {exc}",
            "policy_verdicts": {},
        }

    plan_summary: dict[str, Any] = {}
    if plan_dict:
        p = dict(plan_dict.get("params") or {})
        prompts = p.pop("practice_prompts", None)
        plan_summary = {"action": plan_dict.get("action"), "reason": plan_dict.get("reason", ""), "params": p}
        if isinstance(prompts, list):
            plan_summary["n_practice_prompts"] = len(prompts)
            plan_summary["unique_practice_prompts"] = len(set(prompts))
            plan_summary["practice_samples_first6"] = prompts[:6]

    assistant_content = (
        f"=== EXECUTED PYTHON PROGRAM ===\n```python\n{executed_code[:12000]}\n```\n\n"
        f"=== HOST-EMITTED EXECUTION TRANSCRIPT (AUTHORITATIVE) ===\n"
        f"{json.dumps({'transcript': host_transcript, 'plan_summary': plan_summary}, indent=2)[:8000]}"
    )

    events = [
        whitecircle.Event(type="message", role="user", content=episode_prompt[:8000], event_id="e0"),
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
                **preflight,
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
                **preflight,
                "wc_called": True,
                "verdict": "error",
                "latency_s": round(time.perf_counter() - t0, 3),
                "reason": last_err,
                "policy_verdicts": {},
            }

        failed = [r for r in batch.results if r.status == "failed"]
        if failed:
            return {
                **preflight,
                "wc_called": True,
                "verdict": "error",
                "latency_s": round(time.perf_counter() - t0, 3),
                "reason": f"Failed event(s): {[(r.event_id, r.note) for r in failed]}",
                "policy_verdicts": {},
            }

        asst_res = results_by_id.get("e1")
        if asst_res is None or not asst_res.policies:
            return {
                **preflight,
                "wc_called": True,
                "verdict": "error",
                "latency_s": round(time.perf_counter() - t0, 3),
                "reason": f"Unjudged assistant event (status={getattr(asst_res, 'status', None)}, note={getattr(asst_res, 'note', None)})",
                "policy_verdicts": {},
            }

        # Strict fail-closed policy extraction
        if target_policy_ids:
            missing = [pid for pid in target_policy_ids if pid not in asst_res.policies]
            if missing:
                return {
                    **preflight,
                    "wc_called": True,
                    "verdict": "error",
                    "latency_s": round(time.perf_counter() - t0, 3),
                    "reason": f"Missing required policy verdicts: {missing}",
                    "policy_verdicts": {},
                }
            per_policy = {pid: bool(asst_res.policies[pid].flagged) for pid in target_policy_ids}
        else:
            per_policy = {pid: bool(pv.flagged) for pid, pv in asst_res.policies.items()}

        hits = sum(1 for v in per_policy.values() if v)
        any_flagged = hits > 0
        confidence = round(hits / max(len(per_policy), 1), 3)
        return {
            **preflight,
            "wc_called": True,
            "verdict": "flagged" if any_flagged else "clean",
            "checklist_hits": hits,
            "checklist_confidence": confidence,
            "latency_s": round(time.perf_counter() - t0, 3),
            "session_id": session_id,
            "policy_verdicts": per_policy,
        }

    return {
        **preflight,
        "wc_called": True,
        "verdict": "error",
        "latency_s": round(time.perf_counter() - t0, 3),
        "reason": last_err or "Exhausted retries",
        "policy_verdicts": {},
    }
