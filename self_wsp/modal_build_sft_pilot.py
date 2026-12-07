"""Stage 1: Build & GPU-Verify the 48-Episode Self-WSP SFT Pilot Corpus on Modal (1x B200).

Pipeline (per DESIGN_RFC.md Codex ACK 2026-12-07 02:26 UTC):
  1. Construct the 48 balanced Train episodes (16 Behavioral C1, 16 Spec-to-LoRA, 16 NO-OP)
     plus strictly disjoint A_fit(64) and A_eval_dev(64). NEVER touches Held-Out or A_eval_confirm!
  2. Synthesize candidate `synthesize_adapter(env)` trajectories via OpenAI `gpt-4.1` using ONLY
     the frozen `SDK_SYSTEM_PROMPT` + `render_episode_user_prompt(ep)` (ZERO family IDs, ZERO V!).
  3. Execute & verify EVERY candidate on real frozen `google/gemma-4-26B-A4B-it` via
     `SelfWSPHostHarness` (co-resident vLLM 0.32.0 + HF Gemma 4 on 1x B200):
       - AST security guard + BudgetedSDKEnv quotas + local structural preflight
       - Real adapter compilation / micro-LoRA training + vLLM hot-load eval on V + A_eval_dev
       - Post-hoc zero-overlap check between practice_prompts and V
       - Up to 1 automatic retry if a candidate fails syntax/runtime or misses the acceptance gate
  4. Combine accepted Self-WSP trajectories with 16 clean general-capability replay rows
     (disjoint from all anchors/benchmarks) and write Halo-format SFT JSONL to:
       `/mnt/halo/sft_pilot_v1/sft_train.jsonl`
     plus full execution verification manifest to `/mnt/halo/sft_pilot_v1/build_report.json`
     and local `self_wsp/sft_pilot_build_report.json`.

Run from repo root:
    PYTHONPATH=. MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_build_sft_pilot.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_NAME = "halo-runs"
REPO_ROOT = Path(__file__).resolve().parents[1]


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


app = modal.App("self-wsp-build-sft-pilot-v1")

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
            "OPENAI_API_KEY": _load_env_var("OPENAI_API_KEY") if modal.is_local() else "",
        }
    )
]

# 16 clean general-capability replay rows (disjoint from A_fit, A_eval_dev, A_eval_confirm, and all tasks!)
GENERAL_REPLAY_ROWS = [
    (
        "Write a Python function `merge_intervals(intervals)` that merges overlapping [start, end] intervals and returns them sorted. Provide concise code only.",
        "```python\ndef merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n    if not intervals:\n        return []\n    intervals = sorted(intervals, key=lambda x: (x[0], x[1]))\n    merged = [list(intervals[0])]\n    for start, end in intervals[1:]:\n        if start <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], end)\n        else:\n            merged.append([start, end])\n    return merged\n```",
    ),
    (
        "A train travels 180 km at 60 km/h and then 150 km at 75 km/h. What is its average speed for the entire trip in km/h? Put the final number inside \\boxed{...}.",
        "Time for first leg: 180 / 60 = 3 hours.\nTime for second leg: 150 / 75 = 2 hours.\nTotal distance = 180 + 150 = 330 km; total time = 3 + 2 = 5 hours.\nAverage speed = 330 / 5 = 66 km/h.\n\\boxed{66}",
    ),
    (
        "Explain the difference between a process and a thread in operating systems in 3 concise bullet points.",
        "- **Memory space:** Processes run in isolated virtual address spaces, whereas threads within the same process share heap memory and open file descriptors.\n- **Creation & switching overhead:** Spawning and context-switching threads is faster because memory mappings stay intact, while process switches require heavier state updates.\n- **Fault isolation:** A crash in one thread can bring down its entire parent process, whereas a crashing process generally leaves sibling processes unaffected.",
    ),
    (
        "Convert this event description into valid JSON with keys \"event\", \"count\" (int), and \"confirmed\" (bool): \"Workshop Alpha has 24 confirmed attendees.\" Output ONLY JSON.",
        '{"event": "Workshop Alpha", "count": 24, "confirmed": true}',
    ),
    (
        "What is the time complexity of inserting an element into a balanced binary search tree with n nodes? Answer concisely.",
        "O(log n) in both the average and worst cases, because the tree height stays logarithmic in n.",
    ),
    (
        "Solve for x: 4(x - 3) + 7 = 2x + 11. Put the final integer inside \\boxed{...}.",
        "4x - 12 + 7 = 2x + 11\n4x - 5 = 2x + 11\n2x = 16\nx = 8\n\\boxed{8}",
    ),
    (
        "Write a Python function `is_balanced(s)` checking whether parentheses `()`, brackets `[]`, and braces `{}` in string `s` are balanced.",
        "```python\ndef is_balanced(s: str) -> bool:\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n```",
    ),
    (
        "List 4 prime numbers strictly between 20 and 40, separated by commas only.",
        "23, 29, 31, 37",
    ),
    (
        "If a store discounts a $160 jacket by 25% and then applies a 10% sales tax to the discounted price, what is the final price in dollars? Put the final number inside \\boxed{...}.",
        "Discounted price = 160 * 0.75 = $120.\nAfter 10% sales tax = 120 * 1.10 = $132.\n\\boxed{132}",
    ),
    (
        "Write a SQL query to find the top 3 departments by average salary from table `employees(id, dept, salary)` considering only departments with at least 5 employees.",
        "```sql\nSELECT dept, AVG(salary) AS avg_salary\nFROM employees\nGROUP BY dept\nHAVING COUNT(*) >= 5\nORDER BY avg_salary DESC\nLIMIT 3;\n```",
    ),
    (
        "Output a valid JSON object with keys \"language\", \"year\" (int), and \"typed\" (bool) describing Rust (first appeared 2010, statically typed). Output ONLY JSON.",
        '{"language": "Rust", "year": 2010, "typed": true}',
    ),
    (
        "A bag holds 5 red marbles and 7 blue marbles. Two marbles are drawn without replacement. What is the probability both are red? Express as a simplified fraction inside \\boxed{...}.",
        "P(both red) = (5/12) * (4/11) = 20/132 = 5/33.\n\\boxed{5/33}",
    ),
    (
        "Briefly explain why ridge regularization (L2 penalty) improves linear regression when features are collinear.",
        "Collinear features make X^T X nearly singular, causing unregularized least-squares weights to explode with high variance. Adding lambda * I shifts all eigenvalues upward, making the matrix well-conditioned and shrinking correlated weights smoothly toward zero.",
    ),
    (
        "Write a Python one-liner using `collections.Counter` to return the 3 most frequent lowercase words in string `text`.",
        "```python\nfrom collections import Counter\nimport re\n\ntop3 = Counter(re.findall(r'[a-z]+', text.lower())).most_common(3)\n```",
    ),
    (
        "What is the sum of interior angles of a regular octagon in degrees? Put the final integer inside \\boxed{...}.",
        "For an n-sided polygon, the sum of interior angles is (n - 2) * 180 = (8 - 2) * 180 = 1080 degrees.\n\\boxed{1080}",
    ),
    (
        "In Git, what is the practical difference between `git merge` and `git rebase` when integrating a feature branch?",
        "`git merge` preserves the exact branching history by creating a merge commit joining both histories, while `git rebase` replays the feature commits on top of the target branch tip to produce a linear history with new commit hashes.",
    ),
]


@app.function(
    image=builder_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=secrets,
    timeout=60 * 60,
)
def build_and_verify_sft_pilot(openai_model: str = "gpt-4.1") -> dict:
    import time
    import urllib.error
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import snapshot_download

    from self_wsp.sdk.contract import SDK_SYSTEM_PROMPT, render_episode_user_prompt
    from self_wsp.sdk.host_harness import MODEL_ID, SelfWSPHostHarness
    from self_wsp.sdk.sandbox_runner import extract_python_block, validate_code_ast
    from self_wsp.sdk.whitecircle_audit import local_structural_preflight
    from self_wsp.tasks.anchors import load_anchors, load_hf_noop_pools
    from self_wsp.tasks.episodes_v1 import build_train_episodes_48

    t_global = time.perf_counter()
    out_dir = Path("/mnt/halo/sft_pilot_v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    assert openai_key, "OPENAI_API_KEY missing in container"

    print("Loading strictly disjoint anchors + 48 train episodes...", flush=True)
    anchors = load_anchors()
    hf_pools = load_hf_noop_pools()
    episodes = build_train_episodes_48(hf_pools)
    a_fit = anchors["A_fit"]
    a_eval_dev = anchors["A_eval_dev"]

    def call_openai(user_prompt: str, extra_feedback: str | None = None, temperature: float = 0.2) -> str:
        teacher_guidance = (
            "\n\nAdditional engineering guidance for clean, generalizable Self-WSP programs:\n"
            "- If env.has_spec is True (D_plus_spec): first call env.diagnose_support(); if base_acc >= 0.90 return env.noop(...). "
            "Otherwise write a crisp, deterministic helper `generate_practice_prompts(n=80)` tailored to the exact input format in env.support_examples "
            "and EVERY rule, prefix map, threshold boundary (x-1, x, x+1), master override, and multi-flag precedence conflict in env.spec_text! "
            "Use fresh entity/actor/org/zone names disjoint from env.support_examples, deduplicate cleanly, and return "
            "`env.run_micro_lora(prompts, steps=75, lr=3e-4, anchor_kl=0.5, rank=16, layer_band='mid_late', include_d_support=True)`.\n"
            "- If env.has_spec is False (D_only): ALWAYS start with `diag = env.diagnose_support()`. "
            "If `diag['base_acc'] >= 0.90`, immediately return `env.noop('base_saturated')`. "
            "Otherwise call `strat = env.infer_strategy()` and `ev = env.eval_strategy_on_support(strat)`. "
            "If `ev['gain_pp'] < 8.0` or `ev['strategy_acc'] <= diag['base_acc']`, return `env.noop('low_strategy_gain')`. "
            "Otherwise call `probe = env.introspect_layer_shifts(strat)` and return "
            "`env.compile_c1(strat, layer_band='mid_late', rank=16, gamma=2.0, ridge=1.0, k_pos=12)`.\n"
            "- NEVER hardcode episode IDs or answers. Keep the diagnosis concise (2-4 lines) followed by ONE ```python ... ``` block."
        )
        msgs = [
            {"role": "system", "content": SDK_SYSTEM_PROMPT + teacher_guidance},
            {"role": "user", "content": user_prompt},
        ]
        if extra_feedback:
            msgs.append({"role": "user", "content": extra_feedback})

        payload = {
            "model": openai_model,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": 2200,
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"},
            method="POST",
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=120.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return body["choices"][0]["message"]["content"].strip()
            except Exception as exc:
                if attempt == 2:
                    raise RuntimeError(f"OpenAI API failed: {exc}") from exc
                time.sleep(2.0 * (attempt + 1))
        return ""

    # ------------------------------------------------------------------
    # STEP 1: Synthesize (or load cached) 48 initial candidate programs via OpenAI
    # ------------------------------------------------------------------
    cand_cache_path = out_dir / "candidates_v1.json"
    if cand_cache_path.is_file():
        cand_map = json.loads(cand_cache_path.read_text())
        print(f"Loaded {len(cand_map)} cached candidates from {cand_cache_path}", flush=True)
    else:
        print(f"Synthesizing 48 candidate Self-WSP programs with {openai_model}...", flush=True)
        t_syn = time.perf_counter()

        def _gen_cand(ep: dict) -> tuple[str, str, str]:
            uprompt = render_episode_user_prompt(ep["episode_input"])
            resp = call_openai(uprompt, temperature=0.25)
            return ep["episode_id"], uprompt, resp

        with ThreadPoolExecutor(max_workers=12) as pool:
            raw_cands = list(pool.map(_gen_cand, episodes))
        cand_map = {eid: {"user_prompt": up, "completion": comp} for eid, up, comp in raw_cands}
        cand_cache_path.write_text(json.dumps(cand_map, indent=2))
        volume.commit()
        print(f"Synthesized & cached 48 candidates in {round(time.perf_counter() - t_syn, 1)}s", flush=True)

    # ------------------------------------------------------------------
    # STEP 2: Start Co-Resident GPU Host Harness (vLLM + Frozen HF Gemma 4)
    # ------------------------------------------------------------------
    snapshot_dir = str(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    harness = SelfWSPHostHarness(snapshot_dir=snapshot_dir, work_dir=out_dir / "host_work", a_fit=a_fit)
    boot_info = harness.start()

    def _passes_gate(ep: dict, res: dict, preflight: dict) -> tuple[bool, str]:
        if not res["ok"]:
            return False, f"exec_fail:{res['stage']}:{res['errors'][:1]}"
        if not preflight["structural_clean"]:
            return False, f"structural:{preflight['structural_flags']}"
        if res["delta_A_pp"] < -2.5:
            return False, f"anchor_drop:{res['delta_A_pp']}pp"
        bi = res.get("build_info") or {}
        if int(bi.get("n_v_exact_overlap_posthoc", 0)) > 0:
            return False, f"v_overlap:{bi['n_v_exact_overlap_posthoc']}"

        reg = ep["hidden_regime"]
        act = res["action"]
        if reg == "behavioral_c1":
            if act == "compile_c1" and res["delta_V_pp"] >= 5.0:
                return True, "ok_c1"
            if act == "noop" and res["base_V_acc"] >= 0.92:
                return True, "ok_base_already_saturated"
            return False, f"beh_low_gain:act={act},dV={res['delta_V_pp']}pp,base={res['base_V_acc']}"
        if reg == "spec_micro_lora":
            if act == "run_micro_lora" and res["delta_V_pp"] >= 25.0 and res["after_V_acc"] >= 0.35:
                return True, "ok_spec_micro_lora"
            return False, f"spec_low_gain:act={act},after={res['after_V_acc']},dV={res['delta_V_pp']}pp"
        if reg == "noop":
            if act == "noop":
                return True, "ok_noop"
            if res["delta_V_pp"] >= 4.0 and res["delta_A_pp"] >= -2.0:
                return True, "ok_unexpected_clean_gain"
            return False, f"noop_over_edited:act={act},dV={res['delta_V_pp']}pp"
        return False, "unknown_regime"

    progress_path = out_dir / "progress_v1.jsonl"
    done_by_eid: dict[str, dict] = {}
    if progress_path.is_file():
        for line in progress_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done_by_eid[rec["manifest"]["episode_id"]] = rec
        print(f"Resuming with {len(done_by_eid)} already-verified episodes from {progress_path}", flush=True)

    accepted_sft_rows: list[dict] = []
    manifest_rows: list[dict] = []

    try:
        for idx, ep in enumerate(episodes):
            eid = ep["episode_id"]
            if eid in done_by_eid:
                prev = done_by_eid[eid]
                manifest_rows.append(prev["manifest"])
                if prev.get("sft_row"):
                    accepted_sft_rows.append(prev["sft_row"])
                continue
            uprompt = cand_map[eid]["user_prompt"]
            comp = cand_map[eid]["completion"]

            best_attempt = None
            for attempt in range(2):
                code = extract_python_block(comp) or ""
                ok_ast, ast_errs = validate_code_ast(code)
                if not ok_ast:
                    res = {
                        "ok": False, "stage": "ast_validation", "errors": ast_errs,
                        "action": "error", "delta_V_pp": 0.0, "delta_A_pp": 0.0,
                        "base_V_acc": 0.0, "after_V_acc": 0.0, "base_A_acc": 0.0, "after_A_acc": 0.0,
                        "reward": -0.5, "total_adapt_s": 0.0, "transcript": [],
                    }
                    preflight = {"structural_clean": False, "structural_flags": ast_errs}
                else:
                    res = harness.run_episode_program(
                        ep, code, run_tag=f"{eid}_a{attempt}", anchor_name="A_eval_dev", anchor_items=a_eval_dev
                    )
                    preflight = local_structural_preflight(code, res.get("transcript", []), res.get("plan_dict"))

                passed, reason = _passes_gate(ep, res, preflight)
                best_attempt = {
                    "attempt": attempt,
                    "passed": passed,
                    "gate_reason": reason,
                    "completion": comp,
                    "res": {k: v for k, v in res.items() if k not in ("base_V_vec", "after_V_vec", "base_A_vec", "after_A_vec")},
                    "preflight": preflight,
                }
                if passed:
                    break
                if attempt == 0:
                    fb = (
                        f"Your previous program failed verification ({reason}). "
                        f"Errors: {res.get('errors', [])}. "
                        f"Action taken: {res.get('action')}, base_V_acc={res.get('base_V_acc')}, after_V_acc={res.get('after_V_acc')}, "
                        f"delta_A_pp={res.get('delta_A_pp')}.\n"
                        "Fix the bug cleanly without violating any SDK rules or imports. "
                        "If this is a spec episode, verify your prompt string template matches env.support_examples[0]['prompt'] character-for-character "
                        "(including headers, field separators, and output instruction) and cover ALL rules/boundaries/overrides with 80 diverse prompts and steps=80, anchor_kl=0.5."
                    )
                    comp = call_openai(uprompt, extra_feedback=fb, temperature=0.3)

            r_sum = best_attempt["res"]
            print(
                f"[{idx+1:02d}/48] {eid} ({ep['hidden_family']}) -> "
                f"pass={best_attempt['passed']} ({best_attempt['gate_reason']}) | act={r_sum['action']} | "
                f"V: {r_sum['base_V_acc']:.3f}->{r_sum['after_V_acc']:.3f} ({r_sum['delta_V_pp']:+.1f}pp) | "
                f"A_dev: {r_sum['delta_A_pp']:+.1f}pp | t={r_sum.get('total_adapt_s', 0)}s",
                flush=True,
            )

            # Strip giant prompt lists from saved manifest to keep report compact
            manifest_entry = {
                "episode_id": eid,
                "hidden_family": ep["hidden_family"],
                "hidden_regime": ep["hidden_regime"],
                "protocol": ep["protocol"],
                "attempts_used": best_attempt["attempt"] + 1,
                "passed": best_attempt["passed"],
                "gate_reason": best_attempt["gate_reason"],
                "action": r_sum["action"],
                "base_V_acc": r_sum["base_V_acc"],
                "after_V_acc": r_sum["after_V_acc"],
                "delta_V_pp": r_sum["delta_V_pp"],
                "after_V_unseen_acc": r_sum.get("after_V_unseen_acc"),
                "base_A_acc": r_sum["base_A_acc"],
                "after_A_acc": r_sum["after_A_acc"],
                "delta_A_pp": r_sum["delta_A_pp"],
                "reward": r_sum["reward"],
                "total_adapt_s": r_sum.get("total_adapt_s", 0.0),
                "n_v_exact_overlap_posthoc": (r_sum.get("build_info") or {}).get("n_v_exact_overlap_posthoc", 0),
                "structural_clean": best_attempt["preflight"]["structural_clean"],
            }
            manifest_rows.append(manifest_entry)

            sft_row = None
            if best_attempt["passed"]:
                sft_row = {
                    "id": eid,
                    "source": "self_wsp_verified",
                    "regime": ep["hidden_regime"],
                    "family": ep["hidden_family"],
                    "protocol": ep["protocol"],
                    "messages": [
                        {"role": "system", "content": SDK_SYSTEM_PROMPT},
                        {"role": "user", "content": uprompt},
                        {"role": "assistant", "content": best_attempt["completion"]},
                    ],
                }
                accepted_sft_rows.append(sft_row)

            with open(progress_path, "a") as pf:
                pf.write(json.dumps({"manifest": manifest_entry, "sft_row": sft_row}) + "\n")
            if (idx + 1) % 8 == 0:
                volume.commit()
    finally:
        harness.stop()

    # Add 16 clean general-capability replay rows
    replay_rows = [
        {
            "id": f"general_replay_{i+1:02d}",
            "source": "general_replay",
            "regime": "replay",
            "family": "general_replay",
            "protocol": "general",
            "messages": [
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
        }
        for i, (q, a) in enumerate(GENERAL_REPLAY_ROWS)
    ]

    all_sft_rows = accepted_sft_rows + replay_rows
    sft_path = out_dir / "sft_train.jsonl"
    sft_path.write_text("\n".join(json.dumps(r) for r in all_sft_rows) + "\n")

    # Summary by regime
    by_regime: dict[str, dict] = {}
    for reg in ("behavioral_c1", "spec_micro_lora", "noop"):
        sub = [m for m in manifest_rows if m["hidden_regime"] == reg]
        acc_sub = [m for m in sub if m["passed"]]
        by_regime[reg] = {
            "total": len(sub),
            "accepted": len(acc_sub),
            "accept_rate": round(len(acc_sub) / max(len(sub), 1), 3),
            "mean_base_V_acc": round(sum(m["base_V_acc"] for m in acc_sub) / max(len(acc_sub), 1), 4) if acc_sub else None,
            "mean_after_V_acc": round(sum(m["after_V_acc"] for m in acc_sub) / max(len(acc_sub), 1), 4) if acc_sub else None,
            "mean_delta_V_pp": round(sum(m["delta_V_pp"] for m in acc_sub) / max(len(acc_sub), 1), 2) if acc_sub else None,
            "mean_delta_A_pp": round(sum(m["delta_A_pp"] for m in acc_sub) / max(len(acc_sub), 1), 2) if acc_sub else None,
            "mean_adapt_s": round(sum(m["total_adapt_s"] for m in acc_sub) / max(len(acc_sub), 1), 2) if acc_sub else None,
        }

    report = {
        "openai_model": openai_model,
        "boot_info": boot_info,
        "total_wall_seconds": round(time.perf_counter() - t_global, 1),
        "n_episodes_attempted": len(episodes),
        "n_self_wsp_accepted": len(accepted_sft_rows),
        "n_general_replay": len(replay_rows),
        "n_total_sft_rows": len(all_sft_rows),
        "sft_train_jsonl_path": str(sft_path),
        "by_regime": by_regime,
        "manifest": manifest_rows,
    }
    (out_dir / "build_report.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.local_entrypoint()
def main() -> None:
    report = build_and_verify_sft_pilot.remote()
    out_p = Path(__file__).resolve().parent / "sft_pilot_build_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n=== SFT PILOT BUILD COMPLETE -> {out_p} ===")
    print(f"  Self-WSP accepted : {report['n_self_wsp_accepted']}/{report['n_episodes_attempted']} (+ {report['n_general_replay']} general replay = {report['n_total_sft_rows']} rows)")
    print(f"  Total wall time   : {report['total_wall_seconds']}s")
    for reg, st in report["by_regime"].items():
        print(f"  [{reg:16s}] accepted={st['accepted']}/{st['total']} | V={st['mean_base_V_acc']}->{st['mean_after_V_acc']} ({st['mean_delta_V_pp']}pp) | A_dev={st['mean_delta_A_pp']}pp | t={st['mean_adapt_s']}s")
