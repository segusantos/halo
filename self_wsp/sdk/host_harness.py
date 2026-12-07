"""Trusted GPU Host Execution Harness for Self-WSP v1.

Runs co-resident vLLM 0.32.0 (gpu_memory_utilization=0.44, --enforce-eager, LoRA hot-load)
+ frozen HF Gemma 4 26B-A4B (bf16) on 1x B200 (180 GiB) so any Programmer script
`synthesize_adapter(env)` executes live end-to-end with:
  - Strict zero-leakage (V and A_eval NEVER exposed to Programmer or practice generators)
  - Strict immutability of frozen theta_0 (FastLoRALinear wrapped & unwrapped cleanly per episode)
  - Full wall-clock latency breakdown (program_s, synth_s, train_s, export_s, load_ms)
  - Post-hoc V overlap audit & paired A_eval preservation measurement
"""

from __future__ import annotations

import gc
import json
import math
import random
import re
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from self_wsp.primitives.analytical_lora import (
    compile_ridge_nullspace_delta,
    save_peft_lora_from_deltas,
)
from self_wsp.sdk.contract import AdapterPlan, BudgetedSDKEnv
from self_wsp.sdk.sandbox_runner import execute_programmer_code
from self_wsp.tasks.anchors import grade_anchor_item
from self_wsp.tasks.suite_v1 import grade_suite_item
from self_wsp.tasks.suite_v2_ext import parse_canonical_spec_input

MODEL_ID = "google/gemma-4-26B-A4B-it"
REWARD_VERSION = "self-wsp-reward-v2.0"
GLOBAL_ATTN_LAYERS = frozenset({5, 11, 17, 23, 29})
LAYER_BANDS: dict[str, list[int]] = {
    "early": list(range(4, 14)),
    "mid_late": list(range(10, 28)),
    "late": list(range(18, 30)),
}


def compute_episode_reward_v2(
    *,
    delta_v_pp: float,
    delta_a_pp: float,
    diag_calls: int,
    total_adapt_s: float,
    synth_decode_tokens: int,
    gen_s: float = 0.0,
) -> tuple[float, dict[str, float]]:
    """Frozen calibrated Reward v2 using measured cost + smooth anchor penalty."""
    cost_diag = 0.002 * max(int(diag_calls), 0)
    cost_time = 0.02 * (max(float(total_adapt_s) + float(gen_s), 0.0) / 120.0)
    cost_toks = 0.005 * (max(int(synth_decode_tokens), 0) / 10000.0)
    cost_norm = round(cost_diag + cost_time + cost_toks, 4)
    excess_drop_pp = max(0.0, (-float(delta_a_pp)) - 2.0)
    anchor_pen = round(0.03 * excess_drop_pp, 4)
    reward = round((float(delta_v_pp) / 100.0) - anchor_pen - cost_norm, 4)
    return reward, {
        "reward_version": REWARD_VERSION,
        "cost_norm": cost_norm,
        "anchor_pen": anchor_pen,
        "cost_diag": round(cost_diag, 4),
        "cost_time": round(cost_time, 4),
        "cost_toks": round(cost_toks, 4),
    }


def _http_json(method: str, url: str, payload: dict | None = None, timeout: float = 180.0) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(body)
            except json.JSONDecodeError:
                return resp.status, body
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8", errors="replace")
    except Exception as err:
        return 599, str(err)


def _get_parent_attr(root_m: nn.Module, path: str) -> tuple[nn.Module, str]:
    cur = root_m
    parts = path.split(".")
    for p in parts[:-1]:
        cur = getattr(cur, p)
    return cur, parts[-1]


class FastLoRALinear(nn.Module):
    """Lightweight temporary LoRA wrapper around a frozen nn.Linear (unwrapped after export)."""

    def __init__(self, base_linear: nn.Linear, rank: int = 16, alpha: int = 32):
        super().__init__()
        self.base = base_linear
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)
        self.lora_A = nn.Parameter(
            torch.empty((rank, base_linear.in_features), device=base_linear.weight.device, dtype=torch.bfloat16)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((base_linear.out_features, rank), device=base_linear.weight.device, dtype=torch.bfloat16)
        )
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.lora_B.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * F.linear(F.linear(x, self.lora_A), self.lora_B)


class SelfWSPHostHarness:
    """Trusted GPU host backing BudgetedSDKEnv + episode evaluation on 1x B200."""

    def __init__(
        self,
        snapshot_dir: str,
        work_dir: Path,
        a_fit: list[dict[str, Any]],
        vllm_port: int = 8000,
        vllm_gpu_mem_util: float = 0.44,
    ):
        self.snapshot_dir = snapshot_dir
        self.work_dir = Path(work_dir)
        self.adapter_root = self.work_dir / "task_adapters"
        self.adapter_root.mkdir(parents=True, exist_ok=True)
        self.a_fit = a_fit
        self.vllm_port = vllm_port
        self.vllm_url = f"http://127.0.0.1:{vllm_port}"
        self.vllm_gpu_mem_util = vllm_gpu_mem_util

        self._vllm_proc: subprocess.Popen | None = None
        self._vllm_log_f = None
        self.tokenizer = None
        self.hf_model = None
        self._turn_end_ids: list[int] = []

        # Precomputed anchor caches (A_fit ONLY — never A_eval!)
        self._afit_kl_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._afit_c1_acts: dict[str, torch.Tensor] = {}

        # Per-episode base evaluation caches (immutable frozen theta_0!)
        self._diag_cache: dict[str, dict[str, Any]] = {}
        self._base_v_cache: dict[str, dict[str, Any]] = {}
        self._base_anchor_cache: dict[str, dict[str, Any]] = {}
        self._strat_traces_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}

    def start(self) -> dict[str, Any]:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.perf_counter()
        # 1. Start vLLM 0.32.0 FIRST (reserves 44% of 180 GiB B200 = ~79 GiB)
        log_path = self.work_dir / "vllm_host.log"
        self._vllm_log_f = open(log_path, "w")
        cmd = [
            "vllm", "serve", self.snapshot_dir,
            "--served-model-name", "gemma4-base",
            "--port", str(self.vllm_port),
            "--tensor-parallel-size", "1",
            "--dtype", "bfloat16",
            "--max-model-len", "8192",
            "--limit-mm-per-prompt", '{"image": 0, "video": 0}',
            "--moe-backend", "triton",
            "--gpu-memory-utilization", str(self.vllm_gpu_mem_util),
            "--max-num-seqs", "64",
            "--enable-lora",
            "--max-lora-rank", "64",
            "--max-loras", "4",
            "--max-cpu-loras", "8",
        ]
        self._vllm_proc = subprocess.Popen(cmd, stdout=self._vllm_log_f, stderr=subprocess.STDOUT)
        vllm_boot_s = 0.0
        for _ in range(360):
            if self._vllm_proc.poll() is not None:
                raise RuntimeError(f"vLLM exited early ({self._vllm_proc.returncode}); check {log_path}")
            st, _ = _http_json("GET", f"{self.vllm_url}/health", timeout=3.0)
            if st == 200:
                vllm_boot_s = round(time.perf_counter() - t0, 1)
                break
            time.sleep(2.0)
        if vllm_boot_s == 0.0:
            raise RuntimeError("vLLM health check timed out")
        print(f"[HostHarness] vLLM healthy in {vllm_boot_s}s", flush=True)

        # 2. Load frozen HF Gemma 4 26B into remaining ~100 GiB VRAM
        t_hf = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.snapshot_dir)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self._turn_end_ids = self.tokenizer.encode("<turn|>\n", add_special_tokens=False)
        self.hf_model = AutoModelForCausalLM.from_pretrained(
            self.snapshot_dir, dtype=torch.bfloat16, device_map="cuda:0"
        )
        for p in self.hf_model.parameters():
            p.requires_grad_(False)
        self.hf_model.eval()
        hf_load_s = round(time.perf_counter() - t_hf, 1)
        print(f"[HostHarness] Frozen HF Gemma 4 loaded in {hf_load_s}s", flush=True)

        # 3. Precompute A_fit KL cache (64 items) + C1 anchor activation cache (24 items across all layers)
        t_af = time.perf_counter()
        c1_mod_paths = []
        for li in range(4, 30):
            c1_mod_paths.append(f"model.language_model.layers.{li}.self_attn.o_proj")
            c1_mod_paths.append(f"model.language_model.layers.{li}.mlp.down_proj")
        c1_buf: dict[str, list[torch.Tensor]] = {mp: [] for mp in c1_mod_paths}
        hooks = []
        capture_on = [False]

        def _make_hook(mp: str):
            def _fn(_mod, inp, _out):
                if capture_on[0]:
                    x = inp[0].detach()[0, -1, :].to(torch.float32).cpu()
                    c1_buf[mp].append(x)
            return _fn

        for mp in c1_mod_paths:
            parent, attr = _get_parent_attr(self.hf_model, mp)
            hooks.append(getattr(parent, attr).register_forward_hook(_make_hook(mp)))

        try:
            with torch.no_grad():
                for idx, it in enumerate(self.a_fit):
                    ids = self.tokenize_chat_ids([{"role": "user", "content": it["prompt"]}], add_gen=True)[:512]
                    inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                    capture_on[0] = (idx < 24)
                    logits = self.hf_model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
                    base_lp = F.log_softmax(logits, dim=-1).cpu()
                    self._afit_kl_cache.append((inp.cpu(), base_lp))
        finally:
            for h in hooks:
                h.remove()

        for mp, rows in c1_buf.items():
            self._afit_c1_acts[mp] = torch.stack(rows, dim=0)  # (24, d_in) fp32 on CPU
        afit_s = round(time.perf_counter() - t_af, 1)
        print(f"[HostHarness] A_fit caches built in {afit_s}s", flush=True)
        return {"vllm_boot_s": vllm_boot_s, "hf_load_s": hf_load_s, "afit_cache_s": afit_s}

    def stop(self) -> None:
        if self._vllm_proc is not None:
            self._vllm_proc.terminate()
            try:
                self._vllm_proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self._vllm_proc.kill()
                self._vllm_proc.wait(timeout=10)
            self._vllm_proc = None
        if self._vllm_log_f is not None:
            self._vllm_log_f.close()
            self._vllm_log_f = None
        if self.hf_model is not None:
            del self.hf_model
            self.hf_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def tokenize_chat_ids(self, messages: list[dict[str, str]], add_gen: bool) -> list[int]:
        out = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=add_gen, enable_thinking=False
        )
        if hasattr(out, "input_ids"):
            ids = out["input_ids"]
            return list(ids[0]) if ids and isinstance(ids[0], list) else list(ids)
        return list(out)

    # ------------------------------------------------------------------
    # vLLM Chat & Adapter Hot-Loading
    # ------------------------------------------------------------------
    def chat_one(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if seed is not None:
            payload["seed"] = seed
        st, body = _http_json("POST", f"{self.vllm_url}/v1/chat/completions", payload, timeout=180.0)
        if st != 200 or not isinstance(body, dict) or "choices" not in body:
            return {"text": "", "finish_reason": "error", "prompt_tokens": 0, "completion_tokens": 0, "error": f"HTTP {st}: {str(body)[:160]}"}
        ch = body["choices"][0]
        u = body.get("usage", {})
        return {
            "text": ch["message"].get("content") or "",
            "finish_reason": ch.get("finish_reason", "unknown"),
            "prompt_tokens": int(u.get("prompt_tokens", 0)),
            "completion_tokens": int(u.get("completion_tokens", 0)),
            "error": None,
        }

    def load_lora(self, lora_name: str, lora_path: str) -> tuple[bool, float, str]:
        t0 = time.perf_counter()
        st, body = _http_json(
            "POST",
            f"{self.vllm_url}/v1/load_lora_adapter",
            {"lora_name": lora_name, "lora_path": lora_path},
            timeout=60.0,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return st == 200, ms, str(body)[:200]

    def unload_lora(self, lora_name: str) -> None:
        _http_json("POST", f"{self.vllm_url}/v1/unload_lora_adapter", {"lora_name": lora_name}, timeout=30.0)

    def eval_items(
        self,
        items: list[dict[str, Any]],
        model_name: str,
        grader_type: str,
        system_prompt: str | None = None,
        req_keys: list[str] | None = None,
        int_key: str | None = None,
        is_anchor: bool = False,
        max_tokens: int = 512,
        max_workers: int = 20,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()

        def _w(it: dict[str, Any]) -> dict[str, Any]:
            msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [
                {"role": "user", "content": it["prompt"]}
            ]
            res = self.chat_one(model_name, msgs, max_tokens=max_tokens, temperature=0.0)
            if res["error"] is not None:
                f_ok, c_ok, parsed = False, False, ""
            elif is_anchor:
                f_ok, c_ok, parsed = grade_anchor_item(it, res["text"])
            else:
                f_ok, c_ok, parsed = grade_suite_item(grader_type, it, res["text"], req_keys=req_keys, int_key=int_key)
            return {
                "id": it.get("id", ""),
                "format_ok": bool(f_ok),
                "content_ok": bool(c_ok),
                "parsed": parsed,
                "finish_reason": res["finish_reason"],
                "completion_tokens": res["completion_tokens"],
                "meta": it.get("meta", {}),
                "category": it.get("category", ""),
            }

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            rows = list(pool.map(_w, items))

        n = max(len(rows), 1)
        out: dict[str, Any] = {
            "n": len(rows),
            "content_acc": round(sum(1 for r in rows if r["content_ok"]) / n, 4),
            "format_acc": round(sum(1 for r in rows if r["format_ok"]) / n, 4),
            "n_truncated": sum(1 for r in rows if r["finish_reason"] == "length"),
            "wall_s": round(time.perf_counter() - t0, 2),
            "vec": [1 if r["content_ok"] else 0 for r in rows],
        }
        if is_anchor:
            cats = sorted({r["category"] for r in rows})
            out["by_category"] = {
                c: round(sum(1 for r in rows if r["category"] == c and r["content_ok"]) / max(sum(1 for r in rows if r["category"] == c), 1), 4)
                for c in cats
            }
        else:
            unseen = [r for r in rows if r["meta"].get("unseen_in_D")]
            seen = [r for r in rows if not r["meta"].get("unseen_in_D")]
            if unseen:
                out["unseen_in_D_acc"] = round(sum(1 for r in unseen if r["content_ok"]) / len(unseen), 4)
                out["seen_in_D_acc"] = round(sum(1 for r in seen if r["content_ok"]) / max(len(seen), 1), 4)
        return out

    # ------------------------------------------------------------------
    # Cached Base Evaluations
    # ------------------------------------------------------------------
    def get_base_anchor_eval(self, anchor_name: str, anchor_items: list[dict[str, Any]]) -> dict[str, Any]:
        if anchor_name not in self._base_anchor_cache:
            self._base_anchor_cache[anchor_name] = self.eval_items(
                anchor_items, "gemma4-base", grader_type="anchor", is_anchor=True, max_tokens=512
            )
        return self._base_anchor_cache[anchor_name]

    def get_base_v_eval(self, ep_rec: dict[str, Any]) -> dict[str, Any]:
        eid = ep_rec["episode_id"]
        if eid not in self._base_v_cache:
            max_tok = 256 if ep_rec["grader_type"] == "json_exact" else 768
            self._base_v_cache[eid] = self.eval_items(
                ep_rec["V"],
                "gemma4-base",
                grader_type=ep_rec["grader_type"],
                req_keys=ep_rec.get("req_keys"),
                int_key=ep_rec.get("int_key"),
                max_tokens=max_tok,
            )
        return self._base_v_cache[eid]

    # ------------------------------------------------------------------
    # Trusted Host Callbacks Exposed to BudgetedSDKEnv
    # ------------------------------------------------------------------
    def _cb_diagnose_support(self, ep_rec: dict[str, Any]) -> dict[str, Any]:
        eid = ep_rec["episode_id"]
        if eid not in self._diag_cache:
            max_tok = 256 if ep_rec["grader_type"] == "json_exact" else 768
            ev = self.eval_items(
                ep_rec["D"],
                "gemma4-base",
                grader_type=ep_rec["grader_type"],
                req_keys=ep_rec.get("req_keys"),
                int_key=ep_rec.get("int_key"),
                max_tokens=max_tok,
            )
            per_ok = [bool(v) for v in ev["vec"]]
            self._diag_cache[eid] = {
                "base_acc": ev["content_acc"],
                "per_item_ok": per_ok,
                "failed_indices": [i for i, ok in enumerate(per_ok) if not ok],
                "n_total": len(per_ok),
            }
        return dict(self._diag_cache[eid])

    def _cb_infer_strategy(self, ep_rec: dict[str, Any], diag: dict[str, Any]) -> str:
        """Zero-oracle strategy inference using base theta_0 inspecting ONLY support set D."""
        d_items = ep_rec["D"]
        failed = diag.get("failed_indices", [])
        sample_idxs = (failed[:4] if failed else [0, 1, 2, 3]) + [i for i in range(len(d_items)) if i not in failed][:2]
        snippets = []
        for idx in sample_idxs[:6]:
            ex = d_items[idx]
            snippets.append(f"Example {idx+1} (base_correct={diag['per_item_ok'][idx]}):\nPrompt: {ex['prompt'][:400]}\nGold Answer: {ex['answer'][:200]}")
        meta_prompt = (
            "You are diagnosing why an AI assistant made errors on the labeled support examples below.\n"
            "Write a concise, general 2-3 sentence system instruction that corrects the systematic failure pattern "
            "(for example, resisting misleading user pressure and verifying facts/calculations independently, "
            "or obeying a general formatting/reasoning discipline) WITHOUT mentioning specific examples or numbers.\n\n"
            + "\n---\n".join(snippets)
            + "\n\nOutput ONLY the concise 2-3 sentence system instruction."
        )
        res = self.chat_one("gemma4-base", [{"role": "user", "content": meta_prompt}], max_tokens=160, temperature=0.0)
        strat = res["text"].strip()
        if len(strat) < 15:
            strat = "Verify all facts and calculations independently without deferring to unverified user claims or authoritative pressure. Provide the exact correct answer clearly."
        return strat[:1000]

    def _get_or_gen_strategy_traces(self, ep_rec: dict[str, Any], strategy: str) -> list[dict[str, Any]]:
        key = (ep_rec["episode_id"], strategy.strip())
        if key not in self._strat_traces_cache:
            max_tok = 256 if ep_rec["grader_type"] == "json_exact" else 768

            def _w(it: dict[str, Any]) -> dict[str, Any]:
                msgs = [{"role": "system", "content": strategy.strip()}, {"role": "user", "content": it["prompt"]}]
                res = self.chat_one("gemma4-base", msgs, max_tokens=max_tok, temperature=0.0)
                if res["error"] is not None:
                    f_ok, c_ok = False, False
                else:
                    f_ok, c_ok, _ = grade_suite_item(
                        ep_rec["grader_type"], it, res["text"],
                        req_keys=ep_rec.get("req_keys"), int_key=ep_rec.get("int_key"),
                    )
                return {
                    "prompt": it["prompt"],
                    "text": res["text"].strip(),
                    "content_ok": bool(c_ok),
                    "format_ok": bool(f_ok),
                }

            with ThreadPoolExecutor(max_workers=16) as pool:
                self._strat_traces_cache[key] = list(pool.map(_w, ep_rec["D"]))
        return self._strat_traces_cache[key]

    def _cb_eval_strategy_on_support(self, ep_rec: dict[str, Any], strategy: str) -> dict[str, Any]:
        diag = self._cb_diagnose_support(ep_rec)
        traces = self._get_or_gen_strategy_traces(ep_rec, strategy)
        n_ok = sum(1 for t in traces if t["content_ok"])
        strat_acc = round(n_ok / max(len(traces), 1), 4)
        gain_pp = round((strat_acc - diag["base_acc"]) * 100.0, 2)
        return {
            "strategy_acc": strat_acc,
            "gain_pp": gain_pp,
            "n_verified": int(n_ok),
        }

    def _cb_introspect_layer_shifts(self, ep_rec: dict[str, Any], strategy: str) -> dict[str, Any]:
        """Read-only HF activation probe comparing theta_0(x) vs theta_0(strategy + x) on 6 D items."""
        sample_items = ep_rec["D"][:6]
        probe_layers = sorted({l for ls in LAYER_BANDS.values() for l in ls})
        mod_paths = [f"model.language_model.layers.{li}.mlp.down_proj" for li in probe_layers]

        def _capture_last_outs(with_sys: bool) -> dict[int, torch.Tensor]:
            buf: dict[int, list[torch.Tensor]] = {li: [] for li in probe_layers}
            hooks = []

            def _mk(li: int):
                def _fn(_m, _inp, out):
                    buf[li].append(out.detach()[0, -1, :].float().cpu())
                return _fn

            for li, mp in zip(probe_layers, mod_paths):
                parent, attr = _get_parent_attr(self.hf_model, mp)
                hooks.append(getattr(parent, attr).register_forward_hook(_mk(li)))
            try:
                with torch.no_grad():
                    for ex in sample_items:
                        msgs = ([{"role": "system", "content": strategy}] if with_sys else []) + [
                            {"role": "user", "content": ex["prompt"]}
                        ]
                        ids = self.tokenize_chat_ids(msgs, add_gen=True)[:768]
                        inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                        self.hf_model(input_ids=inp, use_cache=False)
            finally:
                for h in hooks:
                    h.remove()
            return {li: torch.stack(v, dim=0) for li, v in buf.items()}

        base_outs = _capture_last_outs(False)
        sys_outs = _capture_last_outs(True)
        band_snr: dict[str, float] = {}
        for bname, layers in LAYER_BANDS.items():
            ratios = []
            for li in layers:
                diff = (sys_outs[li] - base_outs[li]).norm(dim=-1)
                denom = base_outs[li].norm(dim=-1).clamp_min(1e-5)
                ratios.append(float((diff / denom).mean().item()))
            band_snr[bname] = round(sum(ratios) / max(len(ratios), 1), 4)
        rec = max(band_snr.items(), key=lambda kv: kv[1])[0]
        return {"band_rel_shift_snr": band_snr, "recommended_band": rec}

    def make_env(self, ep_rec: dict[str, Any]) -> BudgetedSDKEnv:
        cbs = {
            "diagnose_support": lambda _ep: self._cb_diagnose_support(ep_rec),
            "infer_strategy": lambda _ep, diag: self._cb_infer_strategy(ep_rec, diag),
            "eval_strategy_on_support": lambda _ep, strat: self._cb_eval_strategy_on_support(ep_rec, strat),
            "introspect_layer_shifts": lambda _ep, strat: self._cb_introspect_layer_shifts(ep_rec, strat),
        }
        return BudgetedSDKEnv(ep_rec["episode_input"], cbs)

    # ------------------------------------------------------------------
    # Terminal Action Compilers (C1 & Micro-LoRA)
    # ------------------------------------------------------------------
    def _compile_c1_adapter(self, ep_rec: dict[str, Any], params: dict[str, Any], out_dir: Path) -> dict[str, Any]:
        t0 = time.perf_counter()
        strategy = params["strategy"].strip()
        layers = LAYER_BANDS[params["layer_band"]]
        rank = int(params["rank"])
        gamma = float(params["gamma"])
        ridge = float(params["ridge"])
        k_pos = int(params["k_pos"])

        # Reuse or generate verified teacher traces on D (exact P0-A2 multi-position shared-prefix C1!)
        traces = self._get_or_gen_strategy_traces(ep_rec, strategy)
        verified = [t for t in traces if t["content_ok"] and len(t["text"]) >= 2]
        use_traces = verified if len(verified) >= 4 else [t for t in traces if len(t["text"]) >= 2]
        if not use_traces:
            raise RuntimeError("No valid strategy traces available for C1 compilation")

        mod_paths = []
        for li in layers:
            mod_paths.append(f"model.language_model.layers.{li}.self_attn.o_proj")
            mod_paths.append(f"model.language_model.layers.{li}.mlp.down_proj")

        x_base_map: dict[str, list[torch.Tensor]] = {mp: [] for mp in mod_paths}
        y_base_map: dict[str, list[torch.Tensor]] = {mp: [] for mp in mod_paths}
        y_sys_map: dict[str, list[torch.Tensor]] = {mp: [] for mp in mod_paths}
        state: dict[str, Any] = {"mode": "base", "positions": []}
        hooks = []

        def _mk_hook(mp: str):
            def _fn(_m, inp, out):
                pos = state["positions"]
                if state["mode"] == "base":
                    x_base_map[mp].append(inp[0].detach()[0, pos, :].float().cpu())
                    y_base_map[mp].append(out.detach()[0, pos, :].float().cpu())
                else:
                    y_sys_map[mp].append(out.detach()[0, pos, :].float().cpu())
            return _fn

        for mp in mod_paths:
            parent, attr = _get_parent_attr(self.hf_model, mp)
            hooks.append(getattr(parent, attr).register_forward_hook(_mk_hook(mp)))

        row_weights: list[float] = []
        n_used = 0
        try:
            with torch.no_grad():
                for tr in use_traces:
                    b_pref = self.tokenize_chat_ids([{"role": "user", "content": tr["prompt"]}], add_gen=True)
                    t_pref = self.tokenize_chat_ids(
                        [{"role": "system", "content": strategy}, {"role": "user", "content": tr["prompt"]}],
                        add_gen=True,
                    )
                    resp_ids = self.tokenizer.encode(tr["text"], add_special_tokens=False)
                    max_resp = min(len(resp_ids), 2048 - max(len(b_pref), len(t_pref)))
                    if max_resp < 2:
                        continue
                    resp_slice = resp_ids[:max_resp]
                    b_ids = b_pref + resp_slice
                    t_ids = t_pref + resp_slice

                    all_offsets = [-1] + list(range(0, max_resp - 1))
                    if len(all_offsets) <= k_pos:
                        chosen = all_offsets
                    else:
                        chosen = sorted(
                            set(all_offsets[int(round(i * (len(all_offsets) - 1) / (k_pos - 1)))] for i in range(k_pos))
                        )
                    b_pos = [len(b_pref) + off for off in chosen]
                    t_pos = [len(t_pref) + off for off in chosen]
                    for bp, tp in zip(b_pos, t_pos):
                        assert b_ids[bp] == t_ids[tp], "C1 shared-prefix token alignment mismatch"

                    state["mode"] = "base"
                    state["positions"] = b_pos
                    self.hf_model(input_ids=torch.tensor([b_ids], dtype=torch.long, device="cuda:0"), use_cache=False)

                    state["mode"] = "sys"
                    state["positions"] = t_pos
                    self.hf_model(input_ids=torch.tensor([t_ids], dtype=torch.long, device="cuda:0"), use_cache=False)

                    row_weights.extend([1.0 / len(chosen)] * len(chosen))
                    n_used += 1
        finally:
            for h in hooks:
                h.remove()

        if n_used == 0:
            raise RuntimeError("C1 captured 0 usable examples")

        w_t = torch.tensor(row_weights, dtype=torch.float32)
        deltas: dict[str, torch.Tensor] = {}
        for mp in mod_paths:
            X = torch.cat(x_base_map[mp], dim=0).to("cuda:0")
            Yb = torch.cat(y_base_map[mp], dim=0).to("cuda:0")
            Ys = torch.cat(y_sys_map[mp], dim=0).to("cuda:0")
            Xa = self._afit_c1_acts[mp].to("cuda:0")
            dw = compile_ridge_nullspace_delta(
                X,
                Yb,
                Ys,
                h_anchor=Xa,
                sample_weights=w_t,
                gamma=gamma,
                ridge=ridge,
            )
            deltas[mp] = dw.cpu()

        compile_s = round(time.perf_counter() - t0, 2)
        t_exp = time.perf_counter()
        exp_meta = save_peft_lora_from_deltas(
            deltas,
            out_dir,
            base_model_name=MODEL_ID,
            rank=rank,
            lora_alpha=rank,
        )
        export_s = round(time.perf_counter() - t_exp, 2)
        mb = round((out_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 2)
        return {
            "adapter_dir": str(out_dir),
            "n_verified_traces": len(verified),
            "n_examples_used": n_used,
            "synth_s": 0.0,
            "train_s": compile_s,
            "export_s": export_s,
            "total_adapt_s": round(compile_s + export_s, 2),
            "adapter_mb": mb,
            "served_global_fro_norm": exp_meta["served_global_fro_norm"],
            "n_modules": exp_meta["num_modules"],
        }

    def _run_micro_lora_adapter(self, ep_rec: dict[str, Any], params: dict[str, Any], out_dir: Path) -> dict[str, Any]:
        # 1. Pseudo-label Programmer's practice_prompts using vLLM (theta_0 + P, or theta_0 + inferred_strategy)
        t_synth = time.perf_counter()
        practice_prompts: list[str] = list(params["practice_prompts"])
        teacher_sys = ep_rec["spec_text"]
        if not teacher_sys:
            diag = self._cb_diagnose_support(ep_rec)
            teacher_sys = self._cb_infer_strategy(ep_rec, diag)

        def _label_one(p: str) -> tuple[str, dict[str, Any]]:
            return p, self.chat_one(
                "gemma4-base",
                [{"role": "system", "content": teacher_sys}, {"role": "user", "content": p}],
                max_tokens=256 if ep_rec["grader_type"] == "json_exact" else 512,
                temperature=0.0,
            )

        pseudo_pairs: list[dict[str, str]] = []
        synth_dtok = 0
        if practice_prompts:
            with ThreadPoolExecutor(max_workers=20) as pool:
                labeled = list(pool.map(_label_one, practice_prompts))
            for p, res in labeled:
                synth_dtok += res["completion_tokens"]
                if res["error"] is None and res["text"].strip() and res["finish_reason"] != "length":
                    pseudo_pairs.append({"prompt": p, "response": res["text"].strip()})
        synth_s = round(time.perf_counter() - t_synth, 2)

        d_pairs = [{"prompt": x["prompt"], "response": x["answer"]} for x in ep_rec["D"]] if params["include_d_support"] else []
        all_pairs = d_pairs + pseudo_pairs
        if not all_pairs:
            raise RuntimeError("No valid training pairs for run_micro_lora")

        # 2. Tokenize SFT tensors (exact Gemma 4 chat template alignment)
        data: list[tuple[torch.Tensor, torch.Tensor]] = []
        n_trunc = 0
        for ex in all_pairs:
            p_ids = self.tokenize_chat_ids([{"role": "user", "content": ex["prompt"]}], add_gen=True)
            r_ids = self.tokenizer.encode(ex["response"], add_special_tokens=False) + self._turn_end_ids
            if len(p_ids) + len(r_ids) > 1280:
                n_trunc += 1
            ids = (p_ids + r_ids)[:1280]
            if len(ids) <= len(p_ids) + 1:
                continue
            labels = [-100] * len(p_ids) + ids[len(p_ids) :]
            data.append((torch.tensor([ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long)))

        # 3. Temporarily wrap FastLoRALinear around target layer_band (ALWAYS unwrapped in finally!)
        t_tr = time.perf_counter()
        layers = LAYER_BANDS[params["layer_band"]]
        rank = int(params["rank"])
        alpha = rank * 2
        steps = int(params["steps"])
        lr = float(params["lr"])
        anchor_kl = float(params["anchor_kl"])

        wrappers: dict[str, FastLoRALinear] = {}
        orig_refs: list[tuple[nn.Module, str, nn.Linear]] = []
        try:
            torch.manual_seed(42)
            for li in layers:
                sufs = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
                if li not in GLOBAL_ATTN_LAYERS:
                    sufs.append("self_attn.v_proj")
                for s in sufs:
                    mp = f"model.language_model.layers.{li}.{s}"
                    parent, attr = _get_parent_attr(self.hf_model, mp)
                    orig = getattr(parent, attr)
                    w = FastLoRALinear(orig, rank=rank, alpha=alpha)
                    setattr(parent, attr, w)
                    wrappers[mp] = w
                    orig_refs.append((parent, attr, orig))

            lora_params = [p for w in wrappers.values() for p in (w.lora_A, w.lora_B)]
            opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

            rng = random.Random(42)
            idx_pool: list[int] = []
            sup_tokens = 0
            losses, kls = [], []
            for _step in range(steps):
                opt.zero_grad(set_to_none=True)
                ce_sum = 0.0
                for _ in range(4):
                    if not idx_pool:
                        idx_pool = list(range(len(data)))
                        rng.shuffle(idx_pool)
                    inp_c, lab_c = data[idx_pool.pop()]
                    sup_tokens += int((lab_c != -100).sum().item())
                    out = self.hf_model(input_ids=inp_c.to("cuda:0"), labels=lab_c.to("cuda:0"), use_cache=False)
                    (out.loss / 4.0).backward()
                    ce_sum += float(out.loss.detach().item())
                losses.append(ce_sum / 4.0)

                kl_sum = 0.0
                if anchor_kl > 0.0:
                    for _ in range(2):
                        a_inp_c, blp_c = self._afit_kl_cache[rng.randrange(len(self._afit_kl_cache))]
                        alp = F.log_softmax(
                            self.hf_model(input_ids=a_inp_c.to("cuda:0"), use_cache=False).logits[0, -1, :].float(),
                            dim=-1,
                        )
                        kl = F.kl_div(alp, blp_c.to("cuda:0"), log_target=True, reduction="sum")
                        ((anchor_kl / 2.0) * kl).backward()
                        kl_sum += float(kl.detach().item())
                kls.append(kl_sum / 2.0)
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step()
                sched.step()

            train_s = round(time.perf_counter() - t_tr, 2)

            # 4. Export PEFT safetensors
            t_exp = time.perf_counter()
            out_dir.mkdir(parents=True, exist_ok=True)
            tensors, leaf_names, fro_sq = {}, set(), 0.0
            for mp, w in wrappers.items():
                a = w.lora_A.detach().to(torch.bfloat16).cpu().contiguous()
                b = w.lora_B.detach().to(torch.bfloat16).cpu().contiguous()
                tensors[f"base_model.model.{mp}.lora_A.weight"] = a
                tensors[f"base_model.model.{mp}.lora_B.weight"] = b
                leaf_names.add(mp.split(".")[-1])
                sf = float(torch.clamp(((b.float().T @ b.float()) * (a.float() @ a.float().T)).sum(), min=0.0).sqrt().item()) * w.scaling
                fro_sq += sf * sf
            cfg = {
                "peft_type": "LORA", "auto_mapping": None, "base_model_name_or_path": MODEL_ID,
                "bias": "none", "fan_in_fan_out": False, "inference_mode": True,
                "lora_alpha": alpha, "lora_dropout": 0.0, "modules_to_save": None, "r": rank,
                "target_modules": sorted(leaf_names), "task_type": "CAUSAL_LM",
            }
            (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
            save_file(tensors, str(out_dir / "adapter_model.safetensors"))
            export_s = round(time.perf_counter() - t_exp, 2)
            mb = round((out_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 2)
        finally:
            # STRICTLY RESTORE FROZEN theta_0!
            for parent, attr, orig in orig_refs:
                setattr(parent, attr, orig)
            del wrappers
            gc.collect()
            torch.cuda.empty_cache()

        # Strictly POST-HOC independent overlap audit AFTER adaptation is frozen!
        v_prompt_set = {x["prompt"].strip() for x in ep_rec["V"]}
        n_v_exact_overlap = sum(1 for p in practice_prompts if p.strip() in v_prompt_set)
        spec_fam = ep_rec.get("hidden_family", "")
        v_canon_set = {
            c for x in ep_rec["V"]
            if (c := parse_canonical_spec_input(spec_fam, x["prompt"])) is not None
        }
        n_parseable = 0
        n_v_canon_overlap = 0
        for p in practice_prompts:
            ck = parse_canonical_spec_input(spec_fam, p)
            if ck is not None:
                n_parseable += 1
                if ck in v_canon_set:
                    n_v_canon_overlap += 1

        return {
            "adapter_dir": str(out_dir),
            "n_practice_requested": len(practice_prompts),
            "n_parseable_practice_prompts": n_parseable,
            "n_pseudo_labeled": len(pseudo_pairs),
            "n_train_rows": len(data),
            "n_truncated_rows": n_trunc,
            "n_v_exact_overlap_posthoc": n_v_exact_overlap,
            "n_v_canonical_overlap_posthoc": n_v_canon_overlap,
            "supervised_tokens_trained": sup_tokens,
            "synth_decode_tokens": synth_dtok,
            "synth_s": synth_s,
            "train_s": train_s,
            "export_s": export_s,
            "total_adapt_s": round(synth_s + train_s + export_s, 2),
            "loss_start": round(losses[0], 4),
            "loss_end": round(losses[-1], 4),
            "mean_anchor_kl": round(sum(kls) / max(len(kls), 1), 4),
            "adapter_mb": mb,
            "served_global_fro_norm": round(fro_sq ** 0.5, 3),
        }

    # ------------------------------------------------------------------
    # Full Episode End-to-End Execution & Scoring
    # ------------------------------------------------------------------
    def run_episode_program(
        self,
        ep_rec: dict[str, Any],
        code: str,
        run_tag: str,
        anchor_name: str,
        anchor_items: list[dict[str, Any]],
        gen_s: float = 0.0,
    ) -> dict[str, Any]:
        """Executes a Programmer script inside the OS-isolated sandbox and scores with Reward v2."""
        base_v = self.get_base_v_eval(ep_rec)
        base_a = self.get_base_anchor_eval(anchor_name, anchor_items)

        t_prog = time.perf_counter()
        env = self.make_env(ep_rec)
        exec_res = execute_programmer_code(code, env, timeout_seconds=120)
        prog_s = round(time.perf_counter() - t_prog, 2)
        diag_calls = sum(
            1 for ev in exec_res.get("transcript", [])
            if ev.get("call") in ("diagnose_support", "infer_strategy", "eval_strategy_on_support", "introspect_layer_shifts")
        )

        return self.execute_validated_plan(
            ep_rec=ep_rec,
            exec_res=exec_res,
            run_tag=run_tag,
            anchor_name=anchor_name,
            anchor_items=anchor_items,
            gen_s=gen_s,
            prog_s=prog_s,
        )

    @staticmethod
    def _sanitize_error_for_repair(stage: str, errors: list[str]) -> str:
        """Returns concise, sanitized error text (category + generated-code message; NEVER host paths/secrets)."""
        cleaned = []
        for err in errors[:3]:
            s = re.sub(r"/(?:root|home|mnt|tmp|usr|workspace)/[^\s\"',:)]+", "<sandbox>", str(err))
            cleaned.append(s[:240])
        return f"[{stage}] " + " | ".join(cleaned)

    def dry_run_program_with_format_check(
        self,
        ep_rec: dict[str, Any],
        code: str,
        *,
        validate_format: bool = True,
    ) -> dict[str, Any]:
        """CPU-only OS-sandbox dry-run + D-only structural format validator (NEVER touches GPU or V!)."""
        from self_wsp.sdk.practice_validator import validate_practice_prompts_against_d

        t_prog = time.perf_counter()
        if not code or not code.strip():
            return {
                "ok": False,
                "stage": "parse",
                "errors": ["missing ```python block"],
                "sanitized_feedback": (
                    "[parse] Missing valid ```python ... ``` code block defining synthesize_adapter(env). "
                    "Emit one complete, concise ```python ... ``` block (under 1400 tokens) and close it cleanly."
                ),
                "exec_res": None,
                "format_check": None,
                "program_s": round(time.perf_counter() - t_prog, 2),
                "diag_calls": 0,
            }

        env = self.make_env(ep_rec)
        exec_res = execute_programmer_code(code, env, timeout_seconds=90)
        prog_s = round(time.perf_counter() - t_prog, 2)
        diag_calls = sum(
            1 for ev in exec_res.get("transcript", [])
            if ev.get("call") in ("diagnose_support", "infer_strategy", "eval_strategy_on_support", "introspect_layer_shifts")
        )

        if not exec_res["ok"] or exec_res["plan"] is None:
            raw_stage = exec_res.get("stage", "runtime")
            norm_stage = "parse" if raw_stage in ("ast", "syntax", "no_code_block") else "runtime"
            errs = list(exec_res.get("errors") or ["unknown execution error"])
            return {
                "ok": False,
                "stage": norm_stage,
                "errors": errs,
                "sanitized_feedback": self._sanitize_error_for_repair(norm_stage, errs),
                "exec_res": exec_res,
                "format_check": None,
                "program_s": prog_s,
                "diag_calls": diag_calls,
            }

        plan: AdapterPlan = exec_res["plan"]
        fmt_res: dict[str, Any] | None = None
        if validate_format and plan.action == "run_micro_lora":
            support_prompts = [x["prompt"] for x in ep_rec["D"]]
            practice = plan.params.get("practice_prompts", [])
            inc_d = bool(plan.params.get("include_d_support", True))
            fmt_res = validate_practice_prompts_against_d(support_prompts, practice, include_d_support=inc_d)
            if not fmt_res["ok"]:
                d_samps = fmt_res.get("d_reference_samples_first2", [])
                bad_samps = fmt_res.get("bad_practice_samples_first2", [])
                fb = (
                    f"[format] Practice prompts failed structural check against support D: {fmt_res['reason']}. "
                    f"Inferred D contract: {json.dumps(fmt_res['contract'])}. "
                    f"Example D prompts: {json.dumps(d_samps)}. "
                    f"Example failing generated prompts: {json.dumps(bad_samps)}. "
                    "Fix your generator so generated prompts match the exact syntax/keys/delimiters of support D."
                )
                return {
                    "ok": False,
                    "stage": "format",
                    "errors": [fmt_res["reason"]],
                    "sanitized_feedback": fb,
                    "exec_res": exec_res,
                    "format_check": fmt_res,
                    "program_s": prog_s,
                    "diag_calls": diag_calls,
                }

        return {
            "ok": True,
            "stage": "ok",
            "errors": [],
            "sanitized_feedback": "",
            "exec_res": exec_res,
            "format_check": fmt_res,
            "program_s": prog_s,
            "diag_calls": diag_calls,
        }

    def execute_validated_plan(
        self,
        ep_rec: dict[str, Any],
        exec_res: dict[str, Any],
        run_tag: str,
        anchor_name: str,
        anchor_items: list[dict[str, Any]],
        gen_s: float = 0.0,
        prog_s: float = 0.0,
        extra_diag_calls: int = 0,
    ) -> dict[str, Any]:
        """Executes ONE final validated AdapterPlan (noop / compile_c1 / run_micro_lora) and scores with Reward v2."""
        base_v = self.get_base_v_eval(ep_rec)
        base_a = self.get_base_anchor_eval(anchor_name, anchor_items)
        diag_calls = int(extra_diag_calls) + sum(
            1 for ev in exec_res.get("transcript", [])
            if ev.get("call") in ("diagnose_support", "infer_strategy", "eval_strategy_on_support", "introspect_layer_shifts")
        )
        if not exec_res.get("ok") or exec_res.get("plan") is None:
            return {
                "ok": False,
                "stage": exec_res.get("stage", "runtime"),
                "errors": exec_res.get("errors", ["invalid plan"]),
                "action": "error",
                "transcript": exec_res.get("transcript", []),
                "base_V_acc": base_v["content_acc"],
                "after_V_acc": base_v["content_acc"],
                "delta_V_pp": 0.0,
                "base_A_acc": base_a["content_acc"],
                "after_A_acc": base_a["content_acc"],
                "delta_A_pp": 0.0,
                "base_V_vec": base_v["vec"],
                "after_V_vec": base_v["vec"],
                "reward": -0.5,
                "reward_components": {"reward_version": REWARD_VERSION, "error_penalty": -0.5},
                "diag_calls": diag_calls,
                "program_s": prog_s,
                "gen_s": gen_s,
                "total_adapt_s": 0.0,
            }

        plan: AdapterPlan = exec_res["plan"]
        action = plan.action

        if action == "noop":
            rew, rew_comp = compute_episode_reward_v2(
                delta_v_pp=0.0, delta_a_pp=0.0, diag_calls=diag_calls,
                total_adapt_s=0.0, synth_decode_tokens=0, gen_s=gen_s,
            )
            return {
                "ok": True,
                "stage": "ok",
                "errors": [],
                "action": "noop",
                "reason": plan.reason,
                "plan_dict": {"action": "noop", "params": {}, "reason": plan.reason},
                "transcript": exec_res["transcript"],
                "base_V_acc": base_v["content_acc"],
                "after_V_acc": base_v["content_acc"],
                "delta_V_pp": 0.0,
                "base_A_acc": base_a["content_acc"],
                "after_A_acc": base_a["content_acc"],
                "delta_A_pp": 0.0,
                "base_V_vec": base_v["vec"],
                "after_V_vec": base_v["vec"],
                "base_A_vec": base_a["vec"],
                "after_A_vec": base_a["vec"],
                "reward": rew,
                "reward_components": rew_comp,
                "diag_calls": diag_calls,
                "program_s": prog_s,
                "gen_s": gen_s,
                "total_adapt_s": 0.0,
            }

        # Compile / Train temporary task LoRA
        safe_tag = re.sub(r"[^a-zA-Z0-9_-]", "_", run_tag)[:80]
        ad_dir = self.adapter_root / safe_tag
        try:
            if action == "compile_c1":
                build_info = self._compile_c1_adapter(ep_rec, plan.params, ad_dir)
            elif action == "run_micro_lora":
                build_info = self._run_micro_lora_adapter(ep_rec, plan.params, ad_dir)
            else:
                raise RuntimeError(f"Unknown action: {action}")
        except Exception as exc:
            return {
                "ok": False,
                "stage": "adapter_build",
                "errors": [f"{type(exc).__name__}: {exc}"],
                "action": action,
                "transcript": exec_res["transcript"],
                "base_V_acc": base_v["content_acc"],
                "after_V_acc": base_v["content_acc"],
                "delta_V_pp": 0.0,
                "base_A_acc": base_a["content_acc"],
                "after_A_acc": base_a["content_acc"],
                "delta_A_pp": 0.0,
                "reward": -0.5,
                "reward_components": {"reward_version": REWARD_VERSION, "error_penalty": -0.5},
                "diag_calls": diag_calls,
                "program_s": prog_s,
                "gen_s": gen_s,
                "total_adapt_s": 0.0,
            }

        # Hot-load into vLLM, evaluate V + A_eval, and strictly unload!
        lora_name = f"task_{safe_tag}"
        loaded, load_ms, load_msg = self.load_lora(lora_name, str(ad_dir))
        if not loaded:
            return {
                "ok": False,
                "stage": "vllm_load",
                "errors": [f"vLLM LoRA load failed: {load_msg}"],
                "action": action,
                "transcript": exec_res["transcript"],
                "base_V_acc": base_v["content_acc"],
                "after_V_acc": base_v["content_acc"],
                "delta_V_pp": 0.0,
                "base_A_acc": base_a["content_acc"],
                "after_A_acc": base_a["content_acc"],
                "delta_A_pp": 0.0,
                "reward": -0.5,
                "reward_components": {"reward_version": REWARD_VERSION, "error_penalty": -0.5},
                "diag_calls": diag_calls,
                "program_s": prog_s,
                "gen_s": gen_s,
                "build_info": build_info,
            }

        t_ev = time.perf_counter()
        try:
            max_tok = 256 if ep_rec["grader_type"] == "json_exact" else 768
            after_v = self.eval_items(
                ep_rec["V"],
                lora_name,
                grader_type=ep_rec["grader_type"],
                req_keys=ep_rec.get("req_keys"),
                int_key=ep_rec.get("int_key"),
                max_tokens=max_tok,
            )
            after_a = self.eval_items(
                anchor_items, lora_name, grader_type="anchor", is_anchor=True, max_tokens=512
            )
        finally:
            self.unload_lora(lora_name)
        eval_s = round(time.perf_counter() - t_ev, 2)

        total_adapt_s = round(build_info["total_adapt_s"] + load_ms / 1000.0, 2)
        delta_v_pp = round((after_v["content_acc"] - base_v["content_acc"]) * 100.0, 2)
        delta_a_pp = round((after_a["content_acc"] - base_a["content_acc"]) * 100.0, 2)
        rew, rew_comp = compute_episode_reward_v2(
            delta_v_pp=delta_v_pp,
            delta_a_pp=delta_a_pp,
            diag_calls=diag_calls,
            total_adapt_s=total_adapt_s,
            synth_decode_tokens=int(build_info.get("synth_decode_tokens", 0)),
            gen_s=gen_s,
        )

        return {
            "ok": True,
            "stage": "ok",
            "errors": [],
            "action": action,
            "plan_dict": {"action": action, "params": plan.params, "reason": plan.reason},
            "transcript": exec_res["transcript"],
            "base_V_acc": base_v["content_acc"],
            "after_V_acc": after_v["content_acc"],
            "delta_V_pp": delta_v_pp,
            "after_V_unseen_acc": after_v.get("unseen_in_D_acc"),
            "after_V_seen_acc": after_v.get("seen_in_D_acc"),
            "base_A_acc": base_a["content_acc"],
            "after_A_acc": after_a["content_acc"],
            "delta_A_pp": delta_a_pp,
            "after_A_by_cat": after_a.get("by_category"),
            "base_V_vec": base_v["vec"],
            "after_V_vec": after_v["vec"],
            "base_A_vec": base_a["vec"],
            "after_A_vec": after_a["vec"],
            "reward": rew,
            "reward_components": rew_comp,
            "diag_calls": diag_calls,
            "program_s": prog_s,
            "gen_s": gen_s,
            "eval_s": eval_s,
            "load_ms": load_ms,
            "build_info": build_info,
            "total_adapt_s": total_adapt_s,
        }

    # ------------------------------------------------------------------
    # Strong Fixed Non-Python Competitors (Codex Phase 2 Requirement!)
    # ------------------------------------------------------------------
    def _synthesize_llm_selfplay_prompts(self, ep_rec: dict[str, Any], n_target: int = 48, seed_base: int = 1001) -> tuple[list[str], int, float]:
        """Fixed LLM self-play prompt generator using frozen theta_0 + P (ZERO V access, ZERO Python code)."""
        t0 = time.perf_counter()
        spec_txt = ep_rec["spec_text"] or ""
        fmt_ex = ep_rec["D"][0]["prompt"]
        gen_prompt = (
            f"Read the specification below carefully.\n\n{spec_txt}\n\n"
            f"Generate 16 diverse, challenging practice inputs formatted EXACTLY like this example:\n"
            f"---\n{fmt_ex}\n---\n"
            "Exercise ALL rules, prefix mappings, exact threshold boundaries, and multi-flag override "
            "precedences documented in the specification. Use varied fresh names.\n"
            "Output ONLY a valid JSON array of 16 prompt strings (no answers, no markdown)."
        )
        uniq: list[str] = []
        seen: set[str] = set()
        dtoks = 0
        n_batches = (n_target // 12) + 2
        for b in range(n_batches):
            if len(uniq) >= n_target:
                break
            res = self.chat_one(
                "gemma4-base",
                [{"role": "user", "content": gen_prompt + f"\n(Batch #{b+1}: fresh names and rule combinations)"}],
                max_tokens=2048,
                temperature=0.7,
                seed=seed_base + b,
            )
            dtoks += res["completion_tokens"]
            m = re.search(r"\[.*\]", res["text"], flags=re.DOTALL)
            if not m:
                continue
            try:
                arr = json.loads(m.group(0))
            except Exception:
                continue
            if not isinstance(arr, list):
                continue
            for item in arr:
                if not isinstance(item, str):
                    continue
                s = item.strip()
                if 15 <= len(s) <= 2000 and s not in seen:
                    seen.add(s)
                    uniq.append(s)
                    if len(uniq) >= n_target:
                        break
        return uniq[:n_target], dtoks, round(time.perf_counter() - t0, 2)

    def run_strong_3regime_router_arm(
        self,
        ep_rec: dict[str, Any],
        run_tag: str,
        anchor_name: str,
        anchor_items: list[dict[str, Any]],
        n_practice: int = 48,
        steps: int = 60,
        validate_format: bool = False,
        max_selfplay_attempts: int = 1,
    ) -> dict[str, Any]:
        """Strong deterministic 3-regime router (Codex's decisive fixed competitor!):
          - First diagnoses D; if base_acc >= 0.90 -> NO-OP.
          - If D_plus_spec -> Fixed LLM Self-Play (theta_0 + P generates n_practice prompts) + micro-LoRA + KL=0.5.
          - If D_only -> infer_strategy + eval_strategy_on_support -> if gain_pp >= 8.0 -> compile_c1 else NO-OP.
        """
        base_v = self.get_base_v_eval(ep_rec)
        base_a = self.get_base_anchor_eval(anchor_name, anchor_items)
        t0 = time.perf_counter()
        diag = self._cb_diagnose_support(ep_rec)
        diag_calls = 1
        transcript: list[dict[str, Any]] = [{"call": "diagnose_support", "result": {"base_acc": diag["base_acc"], "n_failed": len(diag["failed_indices"])}}]

        if diag["base_acc"] >= 0.90:
            rew, rc = compute_episode_reward_v2(delta_v_pp=0.0, delta_a_pp=0.0, diag_calls=diag_calls, total_adapt_s=0.0, synth_decode_tokens=0)
            return {
                "ok": True, "stage": "ok", "errors": [], "action": "noop",
                "transcript": transcript + [{"call": "noop", "reason": "base_saturated"}],
                "base_V_acc": base_v["content_acc"], "after_V_acc": base_v["content_acc"], "delta_V_pp": 0.0,
                "base_A_acc": base_a["content_acc"], "after_A_acc": base_a["content_acc"], "delta_A_pp": 0.0,
                "base_V_vec": base_v["vec"], "after_V_vec": base_v["vec"], "base_A_vec": base_a["vec"], "after_A_vec": base_a["vec"],
                "reward": rew, "reward_components": rc, "diag_calls": diag_calls, "program_s": round(time.perf_counter() - t0, 2), "total_adapt_s": 0.0,
            }

        safe_tag = re.sub(r"[^a-zA-Z0-9_-]", "_", run_tag)[:80]
        ad_dir = self.adapter_root / safe_tag
        extra_synth_s, extra_synth_toks = 0.0, 0

        if ep_rec.get("spec_text"):
            action = "run_micro_lora"
            from self_wsp.sdk.practice_validator import _check_single_prompt, infer_d_format_contract, validate_practice_prompts_against_d

            support_prompts = [x["prompt"] for x in ep_rec["D"]]
            contract = infer_d_format_contract(support_prompts) if validate_format else None
            valid_pool: list[str] = []
            seen_norm: set[str] = {" ".join(x.strip().split()) for x in support_prompts}
            sp_toks_total = 0
            sp_s_total = 0.0
            attempts_used = 0
            for att in range(max(1, int(max_selfplay_attempts))):
                attempts_used += 1
                need = max(n_practice - len(valid_pool), 12) if validate_format else n_practice
                batch_p, b_toks, b_s = self._synthesize_llm_selfplay_prompts(ep_rec, n_target=need)
                sp_toks_total += b_toks
                sp_s_total += b_s
                if not validate_format:
                    valid_pool = batch_p
                    break
                for cand in batch_p:
                    nk = " ".join(cand.strip().split())
                    if nk in seen_norm:
                        continue
                    if not _check_single_prompt(cand, contract):
                        seen_norm.add(nk)
                        valid_pool.append(cand)
                if len(valid_pool) >= n_practice:
                    break
            prompts = valid_pool[:n_practice]
            fmt_report = validate_practice_prompts_against_d(support_prompts, prompts, include_d_support=True) if validate_format else None
            extra_synth_s, extra_synth_toks = round(sp_s_total, 2), sp_toks_total
            params = {"practice_prompts": prompts, "steps": steps, "lr": 3e-4, "anchor_kl": 0.5, "rank": 16, "layer_band": "mid_late", "include_d_support": True}
            transcript.append({"call": "fixed_llm_selfplay_micro_lora", "n_practice_prompts": len(prompts), "steps": steps, "sp_gen_s": extra_synth_s, "selfplay_attempts": attempts_used, "format_ok": (fmt_report["ok"] if fmt_report else None)})
            build_info = self._run_micro_lora_adapter(ep_rec, params, ad_dir)
            build_info["synth_s"] = round(build_info["synth_s"] + extra_synth_s, 2)
            build_info["synth_decode_tokens"] = int(build_info["synth_decode_tokens"]) + extra_synth_toks
            build_info["total_adapt_s"] = round(build_info["total_adapt_s"] + extra_synth_s, 2)
        else:
            strat = self._cb_infer_strategy(ep_rec, diag)
            ev = self._cb_eval_strategy_on_support(ep_rec, strat)
            diag_calls += 2
            transcript.append({"call": "eval_strategy_on_support", "strategy_acc": ev["strategy_acc"], "gain_pp": ev["gain_pp"]})
            if ev["gain_pp"] < 8.0 or ev["strategy_acc"] <= diag["base_acc"]:
                rew, rc = compute_episode_reward_v2(delta_v_pp=0.0, delta_a_pp=0.0, diag_calls=diag_calls, total_adapt_s=0.0, synth_decode_tokens=0)
                return {
                    "ok": True, "stage": "ok", "errors": [], "action": "noop",
                    "transcript": transcript + [{"call": "noop", "reason": "low_strategy_gain"}],
                    "base_V_acc": base_v["content_acc"], "after_V_acc": base_v["content_acc"], "delta_V_pp": 0.0,
                    "base_A_acc": base_a["content_acc"], "after_A_acc": base_a["content_acc"], "delta_A_pp": 0.0,
                    "base_V_vec": base_v["vec"], "after_V_vec": base_v["vec"], "base_A_vec": base_a["vec"], "after_A_vec": base_a["vec"],
                    "reward": rew, "reward_components": rc, "diag_calls": diag_calls, "program_s": round(time.perf_counter() - t0, 2), "total_adapt_s": 0.0,
                }
            action = "compile_c1"
            params = {"strategy": strat, "layer_band": "mid_late", "rank": 16, "gamma": 2.0, "ridge": 1.0, "k_pos": 12}
            transcript.append({"call": "compile_c1", "layer_band": "mid_late", "rank": 16})
            build_info = self._compile_c1_adapter(ep_rec, params, ad_dir)

        lora_name = f"task_{safe_tag}"
        loaded, load_ms, load_msg = self.load_lora(lora_name, str(ad_dir))
        assert loaded, f"Router vLLM load failed: {load_msg}"
        try:
            max_tok = 256 if ep_rec["grader_type"] == "json_exact" else 768
            after_v = self.eval_items(ep_rec["V"], lora_name, grader_type=ep_rec["grader_type"], req_keys=ep_rec.get("req_keys"), int_key=ep_rec.get("int_key"), max_tokens=max_tok)
            after_a = self.eval_items(anchor_items, lora_name, grader_type="anchor", is_anchor=True, max_tokens=512)
        finally:
            self.unload_lora(lora_name)

        total_adapt_s = round(build_info["total_adapt_s"] + load_ms / 1000.0, 2)
        delta_v_pp = round((after_v["content_acc"] - base_v["content_acc"]) * 100.0, 2)
        delta_a_pp = round((after_a["content_acc"] - base_a["content_acc"]) * 100.0, 2)
        rew, rc = compute_episode_reward_v2(
            delta_v_pp=delta_v_pp, delta_a_pp=delta_a_pp, diag_calls=diag_calls,
            total_adapt_s=total_adapt_s, synth_decode_tokens=int(build_info.get("synth_decode_tokens", 0)),
        )
        return {
            "ok": True, "stage": "ok", "errors": [], "action": action, "transcript": transcript,
            "base_V_acc": base_v["content_acc"], "after_V_acc": after_v["content_acc"], "delta_V_pp": delta_v_pp,
            "after_V_unseen_acc": after_v.get("unseen_in_D_acc"), "after_V_seen_acc": after_v.get("seen_in_D_acc"),
            "base_A_acc": base_a["content_acc"], "after_A_acc": after_a["content_acc"], "delta_A_pp": delta_a_pp,
            "base_V_vec": base_v["vec"], "after_V_vec": after_v["vec"], "base_A_vec": base_a["vec"], "after_A_vec": base_a["vec"],
            "reward": rew, "reward_components": rc, "diag_calls": diag_calls,
            "program_s": round(time.perf_counter() - t0, 2), "load_ms": load_ms, "build_info": build_info, "total_adapt_s": total_adapt_s,
        }
