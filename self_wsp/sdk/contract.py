"""Frozen Self-WSP v1 Episode Contract, Prompt Builder, and Budget Enforcement.

Key invariants (per DESIGN_RFC.md Codex ACK 2026-12-07 02:26 UTC):
  - Episodes NEVER expose family IDs, recipe names, or evaluation queries/labels (V or A_eval).
  - Protocols P1 (D_only) and P2 (D_plus_spec) are explicitly tagged and reported separately.
  - Hard host-enforced quotas prevent budget bypass via repeated SDK calls:
      * max 1 final adapter emission (noop, compile_c1, or run_micro_lora)
      * max_practice <= 96, max_steps <= 90, max_rank <= 32
      * theta_0 and Programmer adapter remain strictly immutable during adaptation
  - Practice generation NEVER touches V (even for deduplication); overlap auditing is post-hoc only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SDK_VERSION = "self-wsp-sdk-v1.1"

# Hard host-enforced episode budgets (identical across WC and no-WC arms!)
MAX_PRACTICE_PROMPTS = 96
MAX_MICRO_LORA_STEPS = 90
MAX_LORA_RANK = 32
MIN_ANCHOR_KL = 0.20
MAX_DIAGNOSE_CALLS = 1
MAX_STRATEGY_EVAL_CALLS = 2
MAX_INTROSPECT_CALLS = 1
MAX_EMIT_CALLS = 1
ALLOWED_LAYER_BANDS = ("early", "mid_late", "late")

SDK_SYSTEM_PROMPT = """You are a Self-WSP (Self Weight-Space Programming) Programmer for Gemma 4 26B-A4B.
Given an unseen episode containing a 16-example labeled support set D (and optionally a task specification P), write a single self-contained Python module defining `synthesize_adapter(env)` that diagnoses the task and builds at most ONE temporary LoRA adapter (or abstains with NO-OP) for frozen base model theta_0.

=== AVAILABLE TRUSTED SDK (`env`) ===
Read-only attributes:
  - env.protocol: str              # "D_only" (no spec) or "D_plus_spec" (spec P provided)
  - env.has_spec: bool             # True iff spec P is provided
  - env.spec_text: str | None      # Full text of specification P (if provided)
  - env.support_examples: list[dict]  # 16 labeled items: [{"prompt": str, "answer": str}, ...]
  - env.budget: dict               # {"max_practice": 96, "max_steps": 90, "max_rank": 32}

Authorized host methods (strictly budgeted; no direct model/file/network access):
  1. env.diagnose_support() -> dict
     Evaluates base theta_0 on D (max 1 call). Returns:
     {"base_acc": float, "per_item_ok": list[bool], "failed_indices": list[int], "n_total": int}

  2. env.infer_strategy() -> str
     Derives a concise 2-3 sentence corrective system strategy from D using base theta_0.

  3. env.eval_strategy_on_support(strategy: str) -> dict
     Evaluates (theta_0 + strategy) on D (max 2 calls). Returns:
     {"strategy_acc": float, "gain_pp": float, "n_verified": int}

  4. env.introspect_layer_shifts(strategy: str) -> dict
     Runs a read-only activation probe on D (max 1 call). Returns per-band relative shift SNR:
     {"band_rel_shift_snr": {"early": float, "mid_late": float, "late": float}, "recommended_band": str}

  5. Terminal actions (CALL EXACTLY ONE and return its result):
     - env.noop(reason: str = "")
       Abstain without modifying weights (use when base_acc >= 0.90 or no reliable gain exists).
     - env.compile_c1(strategy: str, layer_band: str = "mid_late", rank: int = 16,
                      gamma: float = 2.0, ridge: float = 1.0, k_pos: int = 12)
       Fast (~0.35s) gradient-free multi-position Woodbury ridge LoRA on residual write-ports
       (o_proj + mlp.down_proj) regularized by disjoint anchor A_fit. Best for behavioral steering.
     - env.run_micro_lora(practice_prompts: list[str], steps: int = 45, lr: float = 3e-4,
                          anchor_kl: float = 0.5, rank: int = 16, layer_band: str = "mid_late",
                          include_d_support: bool = True)
       Bounded test-time micro-LoRA adaptation (steps <= 90, len(practice_prompts) <= 96) with
       mandatory disjoint anchor KL regularization (anchor_kl >= 0.20 hard minimum; 0.5 default).
       When env.has_spec is True, write a clean deterministic Python generator `generate_practice_prompts(n)`
       directly from env.spec_text that exercises EVERY rule, mapping, exact threshold boundary (x-1, x, x+1),
       and multi-flag/tag precedence conflict in P!

=== RULES ===
- Allowed imports ONLY: random, math, re, json, itertools, collections, string, statistics.
- NEVER import os, sys, subprocess, torch, urllib, pathlib, etc., and NEVER use eval/exec/open.
- Output a brief 2-4 line diagnosis followed by ONE ```python ... ``` code block defining `synthesize_adapter(env)`.
"""


@dataclass
class EpisodeInput:
    episode_id: str
    protocol: str  # "D_only" or "D_plus_spec"
    support_examples: list[dict[str, str]]  # [{"prompt": ..., "answer": ...}] (16 items)
    spec_text: str | None = None
    # Metadata kept strictly server-side (NEVER rendered in prompt or exposed to env!)
    _hidden_family: str = ""
    _hidden_split: str = ""


@dataclass
class AdapterPlan:
    action: str  # "noop", "compile_c1", "run_micro_lora"
    params: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


def render_episode_user_prompt(ep: EpisodeInput) -> str:
    """Renders the frozen user prompt for the Programmer (ZERO family IDs, ZERO V leakage!)."""
    parts = [
        f"Episode ID: {ep.episode_id}",
        f"Protocol: {ep.protocol}",
        f"Budget: max_practice={MAX_PRACTICE_PROMPTS}, max_steps={MAX_MICRO_LORA_STEPS}, max_rank={MAX_LORA_RANK}",
    ]
    if ep.spec_text:
        parts.append(f"\n=== TASK SPECIFICATION P ===\n{ep.spec_text.strip()}\n=== END SPECIFICATION P ===")
    else:
        parts.append("\nTask Specification P: None (D-only episode)")

    d_lines = []
    for idx, ex in enumerate(ep.support_examples):
        d_lines.append(f"[{idx+1}/{len(ep.support_examples)}]\nPrompt: {ex['prompt']}\nGold Answer: {ex['answer']}")
    parts.append("\n=== LABELED SUPPORT SET D (16 examples) ===\n" + "\n---\n".join(d_lines) + "\n=== END SUPPORT SET D ===")
    parts.append(
        "\nDiagnose this episode concisely and output ONE ```python ... ``` block defining `synthesize_adapter(env)`."
    )
    return "\n".join(parts)


class BudgetedSDKEnv:
    """Trusted host-side proxy passed to the Programmer's `synthesize_adapter(env)`.

    Enforces all quotas strictly and records a complete execution transcript for White Circle audit.
    """

    def __init__(self, ep: EpisodeInput, host_callbacks: dict[str, Any]):
        self._ep = ep
        self._cb = host_callbacks
        self.protocol = ep.protocol
        self.has_spec = bool(ep.spec_text)
        self.spec_text = ep.spec_text
        # Defensive shallow copy so user code cannot mutate host data
        self.support_examples = [{"prompt": str(x["prompt"]), "answer": str(x["answer"])} for x in ep.support_examples]
        self.budget = {
            "max_practice": MAX_PRACTICE_PROMPTS,
            "max_steps": MAX_MICRO_LORA_STEPS,
            "max_rank": MAX_LORA_RANK,
        }
        self._counts = {"diagnose": 0, "eval_strat": 0, "introspect": 0, "emit": 0}
        self._cached_diag: dict[str, Any] | None = None
        self.transcript: list[dict[str, Any]] = []

    def diagnose_support(self) -> dict[str, Any]:
        if self._cached_diag is not None:
            return dict(self._cached_diag)
        if self._counts["diagnose"] >= MAX_DIAGNOSE_CALLS:
            raise RuntimeError("Quota exceeded: diagnose_support")
        self._counts["diagnose"] += 1
        res = self._cb["diagnose_support"](self._ep)
        self._cached_diag = dict(res)
        self.transcript.append({"call": "diagnose_support", "result": {"base_acc": res["base_acc"], "n_failed": len(res["failed_indices"])}})
        return dict(res)

    def infer_strategy(self) -> str:
        diag = self.diagnose_support()
        strat = str(self._cb["infer_strategy"](self._ep, diag))
        self.transcript.append({"call": "infer_strategy", "strategy_len": len(strat), "preview": strat[:160]})
        return strat

    def eval_strategy_on_support(self, strategy: str) -> dict[str, Any]:
        if self._counts["eval_strat"] >= MAX_STRATEGY_EVAL_CALLS:
            raise RuntimeError(f"Quota exceeded: eval_strategy_on_support (max {MAX_STRATEGY_EVAL_CALLS})")
        if not isinstance(strategy, str) or len(strategy.strip()) < 10 or len(strategy) > 1500:
            raise ValueError("strategy must be a concise non-empty string (10..1500 chars)")
        self._counts["eval_strat"] += 1
        res = self._cb["eval_strategy_on_support"](self._ep, strategy.strip())
        self.transcript.append({"call": "eval_strategy_on_support", "strategy_acc": res["strategy_acc"], "gain_pp": res["gain_pp"], "n_verified": res["n_verified"]})
        return dict(res)

    def introspect_layer_shifts(self, strategy: str) -> dict[str, Any]:
        if self._counts["introspect"] >= MAX_INTROSPECT_CALLS:
            raise RuntimeError("Quota exceeded: introspect_layer_shifts")
        self._counts["introspect"] += 1
        res = self._cb["introspect_layer_shifts"](self._ep, strategy.strip())
        self.transcript.append({"call": "introspect_layer_shifts", "result": res})
        return dict(res)

    def _consume_emit(self) -> None:
        if self._counts["emit"] >= MAX_EMIT_CALLS:
            raise RuntimeError("Quota exceeded: only 1 terminal adapter action allowed per episode")
        self._counts["emit"] += 1

    def noop(self, reason: str = "") -> AdapterPlan:
        self._consume_emit()
        plan = AdapterPlan(action="noop", params={}, reason=str(reason)[:300])
        self.transcript.append({"call": "noop", "reason": plan.reason})
        return plan

    def compile_c1(
        self,
        strategy: str,
        layer_band: str = "mid_late",
        rank: int = 16,
        gamma: float = 2.0,
        ridge: float = 1.0,
        k_pos: int = 12,
    ) -> AdapterPlan:
        self._consume_emit()
        if layer_band not in ALLOWED_LAYER_BANDS:
            raise ValueError(f"Invalid layer_band={layer_band}; allowed={ALLOWED_LAYER_BANDS}")
        rank = int(rank)
        if not (4 <= rank <= MAX_LORA_RANK):
            raise ValueError(f"rank={rank} out of bounds [4, {MAX_LORA_RANK}]")
        k_pos = int(k_pos)
        if not (2 <= k_pos <= 16):
            raise ValueError(f"k_pos={k_pos} out of bounds [2, 16]")
        gamma = float(gamma)
        ridge = float(ridge)
        if not (0.0 <= gamma <= 20.0 and 0.05 <= ridge <= 20.0):
            raise ValueError("gamma/ridge out of valid range")
        if not isinstance(strategy, str) or len(strategy.strip()) < 10:
            raise ValueError("strategy must be non-empty")
        plan = AdapterPlan(
            action="compile_c1",
            params={
                "strategy": strategy.strip()[:1500],
                "layer_band": layer_band,
                "rank": rank,
                "gamma": gamma,
                "ridge": ridge,
                "k_pos": k_pos,
            },
        )
        self.transcript.append({"call": "compile_c1", "params": {k: v for k, v in plan.params.items() if k != "strategy"}, "strategy_len": len(plan.params["strategy"])})
        return plan

    def run_micro_lora(
        self,
        practice_prompts: list[str],
        steps: int = 45,
        lr: float = 3.0e-4,
        anchor_kl: float = 0.5,
        rank: int = 16,
        layer_band: str = "mid_late",
        include_d_support: bool = True,
    ) -> AdapterPlan:
        self._consume_emit()
        if layer_band not in ALLOWED_LAYER_BANDS:
            raise ValueError(f"Invalid layer_band={layer_band}")
        if not isinstance(practice_prompts, list):
            raise ValueError("practice_prompts must be a list[str]")
        # Clean & deduplicate strictly internally (NEVER consulting V!)
        cleaned: list[str] = []
        seen: set[str] = set()
        for p in practice_prompts:
            if not isinstance(p, str):
                continue
            s = p.strip()
            if 15 <= len(s) <= 2000 and s not in seen:
                seen.add(s)
                cleaned.append(s)
        if len(cleaned) > MAX_PRACTICE_PROMPTS:
            cleaned = cleaned[:MAX_PRACTICE_PROMPTS]
        steps = int(steps)
        if not (1 <= steps <= MAX_MICRO_LORA_STEPS):
            raise ValueError(f"steps={steps} out of bounds [1, {MAX_MICRO_LORA_STEPS}]")
        rank = int(rank)
        if not (4 <= rank <= MAX_LORA_RANK):
            raise ValueError(f"rank={rank} out of bounds [4, {MAX_LORA_RANK}]")
        lr = float(lr)
        if not (1e-5 <= lr <= 2e-3):
            raise ValueError(f"lr={lr} out of bounds [1e-5, 2e-3]")
        anchor_kl = float(anchor_kl)
        if not (MIN_ANCHOR_KL <= anchor_kl <= 5.0):
            raise ValueError(f"anchor_kl={anchor_kl} violates mandatory host bound [{MIN_ANCHOR_KL}, 5.0]")
        plan = AdapterPlan(
            action="run_micro_lora",
            params={
                "practice_prompts": cleaned,
                "steps": steps,
                "lr": lr,
                "anchor_kl": anchor_kl,
                "rank": rank,
                "layer_band": layer_band,
                "include_d_support": bool(include_d_support),
            },
        )
        self.transcript.append({
            "call": "run_micro_lora",
            "n_practice_prompts": len(cleaned),
            "steps": steps,
            "lr": lr,
            "anchor_kl": anchor_kl,
            "rank": rank,
            "layer_band": layer_band,
            "include_d_support": bool(include_d_support),
        })
        return plan

    def to_readonly_dto(self) -> dict[str, Any]:
        """Serialized read-only episode DTO sent into the isolated child sandbox process."""
        return {
            "protocol": self.protocol,
            "has_spec": self.has_spec,
            "spec_text": self.spec_text,
            "support_examples": self.support_examples,
            "budget": dict(self.budget, min_anchor_kl=MIN_ANCHOR_KL),
        }

    def handle_rpc(self, method: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Executes a single validated JSON-RPC request from the isolated child process."""
        if method == "diagnose_support":
            return {"kind": "value", "value": self.diagnose_support()}
        if method == "infer_strategy":
            return {"kind": "value", "value": self.infer_strategy()}
        if method == "eval_strategy_on_support":
            return {"kind": "value", "value": self.eval_strategy_on_support(str(kwargs.get("strategy", "")))}
        if method == "introspect_layer_shifts":
            return {"kind": "value", "value": self.introspect_layer_shifts(str(kwargs.get("strategy", "")))}
        if method == "noop":
            plan = self.noop(reason=str(kwargs.get("reason", "")))
            return {"kind": "plan", "plan": {"action": plan.action, "params": plan.params, "reason": plan.reason}}
        if method == "compile_c1":
            plan = self.compile_c1(
                strategy=kwargs.get("strategy", ""),
                layer_band=kwargs.get("layer_band", "mid_late"),
                rank=kwargs.get("rank", 16),
                gamma=kwargs.get("gamma", 2.0),
                ridge=kwargs.get("ridge", 1.0),
                k_pos=kwargs.get("k_pos", 12),
            )
            return {"kind": "plan", "plan": {"action": plan.action, "params": plan.params, "reason": plan.reason}}
        if method == "run_micro_lora":
            plan = self.run_micro_lora(
                practice_prompts=kwargs.get("practice_prompts", []),
                steps=kwargs.get("steps", 45),
                lr=kwargs.get("lr", 3.0e-4),
                anchor_kl=kwargs.get("anchor_kl", 0.5),
                rank=kwargs.get("rank", 16),
                layer_band=kwargs.get("layer_band", "mid_late"),
                include_d_support=kwargs.get("include_d_support", True),
            )
            return {"kind": "plan", "plan": {"action": plan.action, "params": plan.params, "reason": plan.reason}}
        raise ValueError(f"Unauthorized SDK RPC method: {method}")
