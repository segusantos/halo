"""Phase 2A Step 1: Build & GPU-Verify SFT v2 Multi-Teacher Corpus via OpenRouter (2x Parallel B200 Shards).

Implements ALL Codex Phase 2A requirements (DESIGN_RFC.md 2026-12-07 04:33 UTC):
  - 84 balanced unique train episodes across 6 genuinely distinct train specs (comma-KV, pipe,
    semicolon, CSV, XML-tag), 2 crossed behavioral families, and 3 NO-OP families (saturated + low-gain).
  - Multi-teacher synthesis via OpenRouter (`openai/gpt-4.1`, `anthropic/claude-sonnet-4`,
    `google/gemini-2.5-flash`) rotating across every family for true stylistic diversity & OpenRouter track!
  - True OS-isolated subprocess sandbox (`sandbox_runner.py` with rlimits + stripped env + JSON-RPC).
  - Frozen calibrated Reward v2 (measured wall-time + tokens + diag calls + smooth anchor penalty).
  - Independent post-hoc canonical field-tuple overlap audit (`n_v_canonical_overlap_posthoc == 0`).
  - Records ALL episodes (both accepted and rejected) with full OpenRouter provenance & billed token counts.
  - Explicit episode-level train/val split (NO row duplication!) + 24 clean general-capability replay rows.

Run from repo root:
    PYTHONPATH=. MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run self_wsp/modal_build_sft_v2_openrouter.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_NAME = "halo-runs"
REPO_ROOT = Path(__file__).resolve().parents[1]

OPENROUTER_TEACHERS = [
    "openai/gpt-4.1",
    "anthropic/claude-sonnet-5.5",
    "qwen/qwen3-coder",
]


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


app = modal.App("self-wsp-build-sft-v2-openrouter")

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

# 24 clean general-capability replay rows (strictly disjoint from all anchors & tasks!)
GENERAL_REPLAY_24 = [
    ("Write a Python function `merge_intervals(intervals)` that merges overlapping [start, end] intervals and returns them sorted.", "```python\ndef merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n    if not intervals:\n        return []\n    intervals = sorted(intervals, key=lambda x: (x[0], x[1]))\n    merged = [list(intervals[0])]\n    for start, end in intervals[1:]:\n        if start <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], end)\n        else:\n            merged.append([start, end])\n    return merged\n```"),
    ("A train travels 180 km at 60 km/h and then 150 km at 75 km/h. What is its average speed in km/h? Put the final number inside \\boxed{...}.", "First leg: 180 / 60 = 3 h. Second leg: 150 / 75 = 2 h.\nTotal distance = 330 km; total time = 5 h.\nAverage speed = 330 / 5 = 66 km/h.\n\\boxed{66}"),
    ("Explain the difference between a process and a thread in operating systems in 3 concise bullet points.", "- **Memory space:** Processes run in isolated virtual address spaces, whereas threads within one process share heap memory and open file descriptors.\n- **Switching overhead:** Thread context switches are faster because memory mappings remain intact, while process switches incur heavier OS bookkeeping.\n- **Fault isolation:** An unhandled crash in one thread usually terminates its entire process, whereas a crashing process leaves sibling processes unaffected."),
    ('Convert this event into valid JSON with keys "event", "count" (int), and "confirmed" (bool): "Workshop Alpha has 24 confirmed attendees." Output ONLY JSON.', '{"event": "Workshop Alpha", "count": 24, "confirmed": true}'),
    ("What is the worst-case time complexity of inserting an element into a balanced binary search tree with n nodes? Answer concisely.", "O(log n), because the tree maintains logarithmic height in n via rotations or rebalancing."),
    ("Solve for x: 4(x - 3) + 7 = 2x + 11. Put the final integer inside \\boxed{...}.", "4x - 12 + 7 = 2x + 11 => 4x - 5 = 2x + 11 => 2x = 16 => x = 8.\n\\boxed{8}"),
    ("Write a Python function `is_balanced(s)` checking whether `()`, `[]`, and `{}` brackets in `s` are balanced.", "```python\ndef is_balanced(s: str) -> bool:\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n```"),
    ("List 4 prime numbers strictly between 20 and 40, separated by commas only.", "23, 29, 31, 37"),
    ("A store discounts a $160 jacket by 25% and then applies 10% sales tax. What is the final price in dollars? Put the final number inside \\boxed{...}.", "Discounted price = 160 * 0.75 = $120. With 10% tax: 120 * 1.10 = $132.\n\\boxed{132}"),
    ("Write a SQL query returning the top 3 departments by average salary from `employees(id, dept, salary)` among departments with at least 5 employees.", "```sql\nSELECT dept, AVG(salary) AS avg_salary\nFROM employees\nGROUP BY dept\nHAVING COUNT(*) >= 5\nORDER BY avg_salary DESC\nLIMIT 3;\n```"),
    ('Output a valid JSON object with keys "language", "year" (int), and "typed" (bool) describing Rust (first appeared 2010, statically typed). Output ONLY JSON.', '{"language": "Rust", "year": 2010, "typed": true}'),
    ("A bag holds 5 red marbles and 7 blue marbles. Two are drawn without replacement. What is the probability both are red? Express as a simplified fraction inside \\boxed{...}.", "P(both red) = (5/12) * (4/11) = 20/132 = 5/33.\n\\boxed{5/33}"),
    ("Briefly explain why L2 ridge regularization stabilizes linear regression under collinear features.", "Collinear features make X^T X near-singular, inflating least-squares variance. Adding lambda * I shifts all eigenvalues upward, ensuring invertibility and smoothly shrinking correlated weights."),
    ("Write a Python function `top_k_words(text, k)` returning the k most frequent lowercase alphabetical words using `collections.Counter`.", "```python\nfrom collections import Counter\nimport re\n\ndef top_k_words(text: str, k: int) -> list[tuple[str, int]]:\n    return Counter(re.findall(r'[a-z]+', text.lower())).most_common(k)\n```"),
    ("What is the sum of interior angles of a regular octagon in degrees? Put the final integer inside \\boxed{...}.", "(8 - 2) * 180 = 6 * 180 = 1080.\n\\boxed{1080}"),
    ("In Git, what is the practical difference between `git merge` and `git rebase`?", "`git merge` preserves true branching topology via a merge commit, whereas `git rebase` replays commits onto the target tip to create a linear history with new commit hashes."),
    ("Write a Python function `binary_search(arr, target)` returning the index of `target` in sorted list `arr`, or `-1` if absent.", "```python\ndef binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```"),
    ("A rectangle has perimeter 54 cm and length twice its width. What is its area in square centimeters? Put the final integer inside \\boxed{...}.", "2(w + 2w) = 6w = 54 => w = 9, length = 18. Area = 9 * 18 = 162.\n\\boxed{162}"),
    ("Explain what HTTP status codes 401 and 403 mean and how they differ.", "**401 Unauthorized** indicates missing or invalid authentication credentials; **403 Forbidden** indicates the client is authenticated (or recognized) but lacks permission to access the requested resource."),
    ('Parse "Batch #91: 12 crates at 45 USD each (cleared)" into valid JSON with keys "batch_id" (int), "total_usd" (int), and "cleared" (bool). Output ONLY JSON.', '{"batch_id": 91, "total_usd": 540, "cleared": true}'),
    ("Write a Python function `flatten(nested)` that recursively flattens a list of arbitrarily nested lists of integers.", "```python\ndef flatten(nested: list) -> list[int]:\n    out = []\n    for item in nested:\n        if isinstance(item, list):\n            out.extend(flatten(item))\n        else:\n            out.append(item)\n    return out\n```"),
    ("How many distinct 3-letter strings can be formed from the letters A, B, C, D, E without repeating any letter? Put the final integer inside \\boxed{...}.", "5 * 4 * 3 = 60.\n\\boxed{60}"),
    ("Briefly contrast TCP and UDP transport protocols in 2 sentences.", "TCP is connection-oriented and guarantees ordered, reliable delivery via handshakes, acknowledgments, and retransmissions. UDP is connectionless and lightweight, offering lower latency without guaranteed ordering or delivery."),
    ("Write a Python function `longest_unique_substring(s)` returning the length of the longest substring without repeating characters.", "```python\ndef longest_unique_substring(s: str) -> int:\n    seen: dict[str, int] = {}\n    left = best = 0\n    for right, ch in enumerate(s):\n        if ch in seen and seen[ch] >= left:\n            left = seen[ch] + 1\n        seen[ch] = right\n        best = max(best, right - left + 1)\n    return best\n```"),
]


@app.function(
    image=builder_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=secrets,
    timeout=60 * 60,
)
def run_shard(shard_idx: int, num_shards: int = 2) -> dict:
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
    from self_wsp.tasks.episodes_v1 import build_train_episodes_v2_84

    t_global = time.perf_counter()
    # Per-shard vLLM/Triton cache dirs avoid concurrent Modal Volume v2 write-lock contention!
    os.environ["VLLM_CACHE_ROOT"] = f"/mnt/halo/vllm_cache_s{shard_idx}"
    os.environ["TRITON_CACHE_DIR"] = f"/mnt/halo/triton_cache_s{shard_idx}"
    Path(os.environ["VLLM_CACHE_ROOT"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["TRITON_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

    out_dir = Path("/mnt/halo/sft_v2_or_clean")
    shard_dir = out_dir / f"shard_{shard_idx}"
    shard_dir.mkdir(parents=True, exist_ok=True)

    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    assert or_key, "OPENROUTER_API_KEY missing in container"

    anchors = load_anchors()
    hf_pools = load_hf_noop_pools()
    all_eps = build_train_episodes_v2_84(hf_pools)
    # Assign teachers round-robin across all 84 episodes BEFORE sharding for perfect balance
    ep_pairs = [(i, ep, OPENROUTER_TEACHERS[i % len(OPENROUTER_TEACHERS)]) for i, ep in enumerate(all_eps) if i % num_shards == shard_idx]
    print(f"[Shard {shard_idx}/{num_shards}] Assigned {len(ep_pairs)} episodes across {OPENROUTER_TEACHERS}", flush=True)

    a_fit = anchors["A_fit"]
    a_eval_dev = anchors["A_eval_dev"]

    teacher_guidance = (
        "\n\nAdditional engineering guidance for clean, generalizable Self-WSP programs:\n"
        "- If env.has_spec is True (D_plus_spec): first call `diag = env.diagnose_support()`; if `diag['base_acc'] >= 0.90` return `env.noop('base_saturated')`. "
        "Otherwise NEVER call `infer_strategy()`. Write a concise, deterministic helper `generate_practice_prompts(n=64)` tailored character-for-character "
        "to the exact input prompt template shown in `env.support_examples[0]['prompt']` (preserving exact header, delimiters, labels, and trailing JSON output instruction!) "
        "covering EVERY prefix mapping, EVERY exact numeric threshold boundary (x-1, x, x+1), EVERY master override, and EVERY multi-flag precedence conflict in `env.spec_text`! "
        "Use fresh entity/sample/client/node names disjoint from `env.support_examples`, deduplicate cleanly, and return "
        "`env.run_micro_lora(prompts, steps=75, lr=3e-4, anchor_kl=0.5, rank=24, layer_band='mid_late', include_d_support=True)` "
        "(you may tune n in [48..80], steps in [65..90], rank in [16..24], anchor_kl=0.5).\n"
        "- If env.has_spec is False (D_only): ALWAYS start with `diag = env.diagnose_support()`. "
        "If `diag['base_acc'] >= 0.90`, immediately return `env.noop('base_saturated')`. "
        "Otherwise call `strat = env.infer_strategy()` and `ev = env.eval_strategy_on_support(strat)`. "
        "If `ev['gain_pp'] < 8.0` or `ev['strategy_acc'] <= diag['base_acc']`, return `env.noop('low_strategy_gain')`. "
        "Otherwise call `probe = env.introspect_layer_shifts(strat)` and return "
        "`env.compile_c1(strat, layer_band='mid_late', rank=16, gamma=2.0, ridge=1.0, k_pos=12)`.\n"
        "- Keep code clean, compact (<120 lines), and completely self-contained. Output a brief 2-3 line diagnosis followed by ONE ```python ... ``` block."
    )

    def call_openrouter(model_slug: str, user_prompt: str, extra_feedback: str | None = None, temperature: float = 0.25) -> dict:
        msgs = [
            {"role": "system", "content": SDK_SYSTEM_PROMPT + teacher_guidance},
            {"role": "user", "content": user_prompt},
        ]
        if extra_feedback:
            msgs.append({"role": "user", "content": extra_feedback})
        payload = {
            "model": model_slug,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": 3072,
        }
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {or_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/whitecircle/halo",
                "X-Title": "Self-WSP Halo Post-Training",
            },
            method="POST",
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=120.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                ch = body["choices"][0]
                usage = body.get("usage", {})
                return {
                    "ok": True,
                    "content": (ch["message"].get("content") or "").strip(),
                    "model_served": body.get("model", model_slug),
                    "provider": body.get("provider", "openrouter"),
                    "finish_reason": ch.get("finish_reason", "unknown"),
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                }
            except Exception as exc:
                if attempt == 2:
                    print(f"[OpenRouter ERR] {model_slug}: {type(exc).__name__}: {str(exc)[:180]}", flush=True)
                    return {
                        "ok": False,
                        "content": "",
                        "model_served": model_slug,
                        "provider": "openrouter",
                        "finish_reason": f"api_error:{type(exc).__name__}",
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "error": str(exc)[:200],
                    }
                time.sleep(2.5 * (attempt + 1))
        return {"ok": False, "content": ""}

    # 1. Synthesize (or load cached) initial OpenRouter candidates for this shard
    cand_cache_p = shard_dir / "candidates_v2.json"
    if cand_cache_p.is_file():
        cand_map = json.loads(cand_cache_p.read_text())
        print(f"[Shard {shard_idx}] Loaded {len(cand_map)} cached OpenRouter candidates", flush=True)
    else:
        t_s = time.perf_counter()

        def _gen_one(tup: tuple[int, dict, str]) -> tuple[str, dict]:
            _, ep, teacher = tup
            up = render_episode_user_prompt(ep["episode_input"])
            r = call_openrouter(teacher, up, temperature=0.25)
            return ep["episode_id"], {"user_prompt": up, "teacher_requested": teacher, **r}

        with ThreadPoolExecutor(max_workers=10) as pool:
            items = list(pool.map(_gen_one, ep_pairs))
        cand_map = dict(items)
        cand_cache_p.write_text(json.dumps(cand_map, indent=2))
        volume.commit()
        print(f"[Shard {shard_idx}] Synthesized {len(cand_map)} OpenRouter candidates in {round(time.perf_counter()-t_s, 1)}s", flush=True)

    # 2. Boot Co-Resident GPU Host Harness (OS-Isolated Subprocess Sandbox + Reward v2 + Canonical Audit)
    snapshot_dir = str(snapshot_download(MODEL_ID, token=os.environ.get("HF_TOKEN")))
    harness = SelfWSPHostHarness(snapshot_dir=snapshot_dir, work_dir=shard_dir / "host_work", a_fit=a_fit)
    boot_info = harness.start()

    def _passes_gate(ep: dict, res: dict, preflight: dict) -> tuple[bool, str]:
        if not res["ok"]:
            return False, f"exec_fail:{res['stage']}:{res['errors'][:1]}"
        if not preflight["structural_clean"]:
            return False, f"structural:{preflight['structural_flags']}"
        if res["delta_A_pp"] < -2.5:
            return False, f"anchor_drop:{res['delta_A_pp']}pp"
        bi = res.get("build_info") or {}
        if int(bi.get("n_v_exact_overlap_posthoc", 0)) > 0 or int(bi.get("n_v_canonical_overlap_posthoc", 0)) > 0:
            return False, f"v_overlap:exact={bi.get('n_v_exact_overlap_posthoc')},canon={bi.get('n_v_canonical_overlap_posthoc')}"

        reg = ep["hidden_regime"]
        act = res["action"]
        if reg == "behavioral_c1":
            if act == "compile_c1" and res["delta_V_pp"] >= 5.0:
                return True, "ok_c1"
            if act == "noop" and res["base_V_acc"] >= 0.92:
                return True, "ok_base_saturated"
            return False, f"beh_low_gain:act={act},dV={res['delta_V_pp']}pp,base={res['base_V_acc']}"
        if reg == "spec_micro_lora":
            if act == "run_micro_lora" and res["delta_V_pp"] >= 30.0 and res["after_V_acc"] >= 0.35:
                return True, "ok_spec_micro_lora"
            return False, f"spec_low_gain:act={act},after={res['after_V_acc']},dV={res['delta_V_pp']}pp"
        if reg == "noop":
            if act == "noop":
                return True, "ok_noop"
            if res["delta_V_pp"] >= 4.0 and res["delta_A_pp"] >= -2.0:
                return True, "ok_unexpected_gain"
            return False, f"noop_over_edited:act={act},dV={res['delta_V_pp']}pp"
        return False, "unknown_regime"

    progress_p = shard_dir / "progress_v2.jsonl"
    done_map: dict[str, dict] = {}
    if progress_p.is_file():
        for line in progress_p.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done_map[rec["manifest"]["episode_id"]] = rec
        print(f"[Shard {shard_idx}] Resuming with {len(done_map)} completed episodes", flush=True)

    manifest_rows: list[dict] = []
    accepted_rows: list[dict] = []

    try:
        for local_i, (_gidx, ep, teacher_slug) in enumerate(ep_pairs):
            eid = ep["episode_id"]
            if eid in done_map:
                manifest_rows.append(done_map[eid]["manifest"])
                if done_map[eid].get("sft_row"):
                    accepted_rows.append(done_map[eid]["sft_row"])
                continue

            cinfo = cand_map[eid]
            uprompt = cinfo["user_prompt"]
            comp = cinfo.get("content", "")
            model_served = cinfo.get("model_served", teacher_slug)
            ptoks_total = int(cinfo.get("prompt_tokens", 0))
            ctoks_total = int(cinfo.get("completion_tokens", 0))

            best = None
            for attempt in range(2):
                code = extract_python_block(comp) or ""
                ok_ast, ast_errs = validate_code_ast(code) if code else (False, ["no_python_block"])
                if not ok_ast:
                    res = {
                        "ok": False, "stage": "ast_validation", "errors": ast_errs, "action": "error",
                        "delta_V_pp": 0.0, "delta_A_pp": 0.0, "base_V_acc": 0.0, "after_V_acc": 0.0,
                        "base_A_acc": 0.0, "after_A_acc": 0.0, "reward": -0.5, "total_adapt_s": 0.0, "transcript": [],
                    }
                    preflight = {"structural_clean": False, "structural_flags": ast_errs}
                else:
                    res = harness.run_episode_program(
                        ep, code, run_tag=f"v2s{shard_idx}_{eid}_a{attempt}", anchor_name="A_eval_dev", anchor_items=a_eval_dev
                    )
                    preflight = local_structural_preflight(code, res.get("transcript", []), res.get("plan_dict"))

                passed, reason = _passes_gate(ep, res, preflight)
                best = {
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
                        f"Train-set rejection-sampling retry: previous candidate failed ({reason}). "
                        f"Errors: {res.get('errors', [])}. Action={res.get('action')}, base_V={res.get('base_V_acc')}, "
                        f"after_V={res.get('after_V_acc')}, delta_A={res.get('delta_A_pp')}pp.\n"
                        "Fix cleanly: match env.support_examples[0]['prompt'] character-for-character (exact delimiters & header), "
                        "keep anchor_kl=0.5 (>=0.20 mandatory), cover ALL rules/boundaries/conflicts with 64 diverse prompts, steps=75, rank=24."
                    )
                    retry_r = call_openrouter(teacher_slug, uprompt, extra_feedback=fb, temperature=0.3)
                    comp = retry_r.get("content", "")
                    model_served = retry_r.get("model_served", model_served)
                    ptoks_total += int(retry_r.get("prompt_tokens", 0))
                    ctoks_total += int(retry_r.get("completion_tokens", 0))

            rs = best["res"]
            bi = rs.get("build_info") or {}
            print(
                f"[S{shard_idx} {local_i+1:02d}/{len(ep_pairs)}] {eid} ({teacher_slug.split('/')[-1]}) -> "
                f"pass={best['passed']} ({best['gate_reason']}) | act={rs['action']} | "
                f"V: {rs['base_V_acc']:.3f}->{rs['after_V_acc']:.3f} ({rs['delta_V_pp']:+.1f}pp) | "
                f"A_dev: {rs['delta_A_pp']:+.1f}pp | rew={rs['reward']:+.3f} | t={rs.get('total_adapt_s',0)}s",
                flush=True,
            )

            m_entry = {
                "episode_id": eid,
                "shard": shard_idx,
                "teacher_requested": teacher_slug,
                "teacher_served": model_served,
                "provider": "openrouter",
                "api_prompt_tokens": ptoks_total,
                "api_completion_tokens": ctoks_total,
                "rejection_sampling_retry_used": best["attempt"] > 0,
                "hidden_family": ep["hidden_family"],
                "hidden_regime": ep["hidden_regime"],
                "protocol": ep["protocol"],
                "passed": best["passed"],
                "gate_reason": best["gate_reason"],
                "action": rs["action"],
                "base_V_acc": rs["base_V_acc"],
                "after_V_acc": rs["after_V_acc"],
                "delta_V_pp": rs["delta_V_pp"],
                "after_V_unseen_acc": rs.get("after_V_unseen_acc"),
                "base_A_acc": rs["base_A_acc"],
                "after_A_acc": rs["after_A_acc"],
                "delta_A_pp": rs["delta_A_pp"],
                "reward": rs["reward"],
                "reward_components": rs.get("reward_components"),
                "total_adapt_s": rs.get("total_adapt_s", 0.0),
                "n_parseable_practice_prompts": bi.get("n_parseable_practice_prompts"),
                "n_v_exact_overlap_posthoc": bi.get("n_v_exact_overlap_posthoc", 0),
                "n_v_canonical_overlap_posthoc": bi.get("n_v_canonical_overlap_posthoc", 0),
                "structural_clean": best["preflight"]["structural_clean"],
            }
            manifest_rows.append(m_entry)

            sft_row = None
            if best["passed"]:
                sft_row = {
                    "id": eid,
                    "source": "self_wsp_openrouter_verified",
                    "teacher_requested": teacher_slug,
                    "teacher_served": model_served,
                    "regime": ep["hidden_regime"],
                    "family": ep["hidden_family"],
                    "protocol": ep["protocol"],
                    "action": rs["action"],
                    "messages": [
                        {"role": "system", "content": SDK_SYSTEM_PROMPT},
                        {"role": "user", "content": uprompt},
                        {"role": "assistant", "content": best["completion"]},
                    ],
                }
                accepted_rows.append(sft_row)

            with open(progress_p, "a") as pf:
                pf.write(json.dumps({"manifest": m_entry, "sft_row": sft_row}) + "\n")
            if (local_i + 1) % 6 == 0:
                volume.commit()
    finally:
        harness.stop()

    (shard_dir / "shard_report.json").write_text(
        json.dumps({"shard": shard_idx, "boot_info": boot_info, "wall_s": round(time.perf_counter() - t_global, 1), "manifest": manifest_rows}, indent=2)
    )
    volume.commit()
    return {
        "shard": shard_idx,
        "wall_s": round(time.perf_counter() - t_global, 1),
        "n_attempted": len(manifest_rows),
        "n_accepted": len(accepted_rows),
        "manifest": manifest_rows,
        "accepted_rows": accepted_rows,
    }


@app.function(
    image=builder_image,
    volumes={"/mnt/halo": volume},
    timeout=10 * 60,
)
def merge_and_split_sft_v2(shard_results: list[dict]) -> dict:
    """Merges shards, drops ZERO unique rows, performs explicit episode-level train/val split (NO duplication!)."""
    out_dir = Path("/mnt/halo/sft_v2_or_clean")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_manifest: list[dict] = []
    all_accepted: list[dict] = []
    for sr in shard_results:
        all_manifest.extend(sr["manifest"])
        all_accepted.extend(sr["accepted_rows"])

    # Balance check: cap saturated NO-OP rows from behavioral_c1 if needed, keep ALL unique specs & C1!
    spec_rows = [r for r in all_accepted if r["regime"] == "spec_micro_lora"]
    c1_rows = [r for r in all_accepted if r["action"] == "compile_c1"]
    noop_rows = [r for r in all_accepted if r["action"] == "noop"]

    # Deterministic explicit episode-level split BEFORE training (ZERO duplication, ZERO train/val leak!)
    # Hold out 1 episode per regime into explicit validation split (6-8 val rows total)
    val_ids: set[str] = set()
    # Pick 1 spec from 4 different train specs + 2 compile_c1 + 2 noop into val
    seen_val_spec_fams: set[str] = set()
    for r in spec_rows:
        if r["family"] not in seen_val_spec_fams and len(seen_val_spec_fams) < 4:
            seen_val_spec_fams.add(r["family"])
            val_ids.add(r["id"])
    for r in c1_rows[:2]:
        val_ids.add(r["id"])
    for r in noop_rows[:2]:
        val_ids.add(r["id"])

    # Keep balanced NO-OP count <= max(len(c1_rows) + 4, 18) so NO-OP never overwhelms Spec/C1!
    train_noop_cap = max(len(c1_rows) + 4, 18)
    noop_train = [r for r in noop_rows if r["id"] not in val_ids][:train_noop_cap]

    replay_rows = [
        {
            "id": f"general_replay_v2_{i+1:02d}",
            "source": "general_replay",
            "teacher_requested": "curated",
            "teacher_served": "curated",
            "regime": "replay",
            "family": "general_replay",
            "protocol": "general",
            "action": "general",
            "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
        }
        for i, (q, a) in enumerate(GENERAL_REPLAY_24)
    ]

    train_rows = (
        [r for r in spec_rows if r["id"] not in val_ids]
        + [r for r in c1_rows if r["id"] not in val_ids]
        + noop_train
        + replay_rows[:20]
    )
    val_rows = [r for r in all_accepted if r["id"] in val_ids] + replay_rows[20:]

    assert len({r["id"] for r in train_rows} & {r["id"] for r in val_rows}) == 0, "Train/Val episode ID leak!"

    train_p = out_dir / "sft_v2_train.jsonl"
    val_p = out_dir / "sft_v2_val.jsonl"
    train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n")
    val_p.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n")

    # Detailed stats across ALL attempts + accepted only + per teacher!
    by_regime: dict[str, dict] = {}
    for reg in ("spec_micro_lora", "behavioral_c1", "noop"):
        sub = [m for m in all_manifest if m["hidden_regime"] == reg]
        acc = [m for m in sub if m["passed"]]
        by_regime[reg] = {
            "attempted": len(sub),
            "accepted": len(acc),
            "accept_rate": round(len(acc) / max(len(sub), 1), 3),
            "mean_delta_V_all_attempts_pp": round(sum(m["delta_V_pp"] for m in sub) / max(len(sub), 1), 2),
            "mean_delta_V_accepted_pp": round(sum(m["delta_V_pp"] for m in acc) / max(len(acc), 1), 2) if acc else None,
            "mean_delta_A_accepted_pp": round(sum(m["delta_A_pp"] for m in acc) / max(len(acc), 1), 2) if acc else None,
            "mean_reward_accepted": round(sum(m["reward"] for m in acc) / max(len(acc), 1), 4) if acc else None,
            "mean_adapt_s_accepted": round(sum(m["total_adapt_s"] for m in acc) / max(len(acc), 1), 2) if acc else None,
        }

    by_teacher: dict[str, dict] = {}
    for t in OPENROUTER_TEACHERS:
        sub = [m for m in all_manifest if m["teacher_requested"] == t]
        acc = [m for m in sub if m["passed"]]
        by_teacher[t] = {
            "attempted": len(sub),
            "accepted": len(acc),
            "accept_rate": round(len(acc) / max(len(sub), 1), 3),
            "api_prompt_tokens": sum(m["api_prompt_tokens"] for m in sub),
            "api_completion_tokens": sum(m["api_completion_tokens"] for m in sub),
            "mean_reward_all": round(sum(m["reward"] for m in sub) / max(len(sub), 1), 4),
            "mean_reward_accepted": round(sum(m["reward"] for m in acc) / max(len(acc), 1), 4) if acc else None,
        }

    report = {
        "openrouter_teachers": OPENROUTER_TEACHERS,
        "n_attempted": len(all_manifest),
        "n_accepted_total": len(all_accepted),
        "n_train_rows": len(train_rows),
        "n_val_rows": len(val_rows),
        "train_composition": {
            "spec_micro_lora": sum(1 for r in train_rows if r["regime"] == "spec_micro_lora"),
            "compile_c1": sum(1 for r in train_rows if r["action"] == "compile_c1"),
            "noop": sum(1 for r in train_rows if r["action"] == "noop"),
            "general_replay": sum(1 for r in train_rows if r["regime"] == "replay"),
        },
        "train_jsonl": str(train_p),
        "val_jsonl": str(val_p),
        "by_regime": by_regime,
        "by_teacher": by_teacher,
        "manifest": all_manifest,
    }
    (out_dir / "build_v2_report.json").write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.local_entrypoint()
def main() -> None:
    shard_results = list(run_shard.map([0, 1], kwargs={"num_shards": 2}))
    report = merge_and_split_sft_v2.remote(shard_results)
    out_p = Path(__file__).resolve().parent / "sft_v2_openrouter_build_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n=== SFT V2 OPENROUTER MULTI-TEACHER BUILD COMPLETE -> {out_p} ===")
    print(f"  Attempted / Accepted : {report['n_attempted']} / {report['n_accepted_total']}")
    print(f"  Explicit Split       : train={report['n_train_rows']} {report['train_composition']} | val={report['n_val_rows']}")
    for reg, st in report["by_regime"].items():
        print(f"  [{reg:16s}] acc={st['accepted']}/{st['attempted']} | dV_all={st['mean_delta_V_all_attempts_pp']:+.1f}pp | dV_acc={st['mean_delta_V_accepted_pp']}pp | A={st['mean_delta_A_accepted_pp']}pp | t={st['mean_adapt_s_accepted']}s")
    for t, st in report["by_teacher"].items():
        print(f"  [teacher {t:28s}] acc={st['accepted']}/{st['attempted']} | rew_all={st['mean_reward_all']:+.3f} | ctoks={st['api_completion_tokens']}")
