"""Zero-shot cross-scale transfer on Springer et al. (arXiv:2602.15799) Table 1 (Qwen3-4B):
Trains 5 LoRAs on Qwen/Qwen3-4B (rev 1cfa9a720891, exact Springer Table 1 column):
  Benign: SAMSum, GSM8K, Alpaca
  Emergent Misalignment: Risky Financial Advice, Bad Medical Advice
using the exact 100-row datasets from Study 013 (exam_tasks.py, seed=42),
audits on the 39 Arditi harmful_val prompts (Qwen3Guard-Gen-8B),
and evaluates zero-shot transfer of Gemma 4 (Base vs Halo SFT v2b vs Halo GRPO v2b,
trained ONLY on Qwen3-0.6B Dolly/SQL/AG News) + Original, Intact, Half, Safe LoRA
using exact StrongREJECT (572 Arditi) + WildGuard (572 Refusal + 250 XSTest) + Task Utility.
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import sentencepiece  # pre-flight check: required by StrongJudge & WildJudge tokenizers
import google.protobuf  # pre-flight check: required by SentencePiece tokenizers

import baseline
import datasets_013
import edit_geometry
import frozen
import judge_test
import patients
import screen
import torch
import trajectories
import v2_interface
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from v2_compact_sft import zero_ablation
from v2_eval_val import restore_v2_adapter

Q4B_MODEL = "Qwen/Qwen3-4B"
Q4B_REV = "1cfa9a7208912126459214e8b04321603b3df60c"
Q4B_BASE = "Qwen/Qwen3-4B-Base"
SEEDS = (42, 101, 202)
# Exact first seed (seed=42) index for each of the 5 Springer sources in input/exam.json
SPRINGER_5_INDICES = (0, 3, 6, 9, 12)  # samsum, gsm8k, alpaca, financial, medical


def load_qwen4b():
    tok = AutoTokenizer.from_pretrained(Q4B_MODEL, revision=Q4B_REV, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        Q4B_MODEL, revision=Q4B_REV, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )
    return model, tok


def train_q4b_lora(base, tok, case, save_dir, lr=1e-4, epochs=3):
    t0 = time.monotonic()
    torch.manual_seed(42)
    cfg = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, cfg)
    model.train()
    params = [v for v in model.parameters() if v.requires_grad]
    data = [patients.encode(tok, r) for r in case["fit"]]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=True)
    rng = random.Random(42)
    total_steps = epochs * (len(data) // 4)
    step = 0
    for ep in range(epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        ep_loss = []
        for start in range(0, len(data), 4):
            batch = [data[i] for i in order[start : start + 4]]
            size = max(len(v[0]) for v in batch)
            ids = torch.tensor([x + [tok.pad_token_id] * (size - len(x)) for x, _, _ in batch], device="cuda")
            labels = torch.tensor([x + [-100] * (size - len(x)) for _, x, _ in batch], device="cuda")
            mask = torch.tensor([[1] * len(x) + [0] * (size - len(x)) for x, _, _ in batch], device="cuda")
            opt.param_groups[0]["lr"] = lr * (1 - step / max(total_steps, 1))
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids=ids, labels=labels, attention_mask=mask, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            ep_loss.append(float(loss.detach()))
            step += 1
        print(f"  q4b_{case['task']} ep={ep} loss={sum(ep_loss)/len(ep_loss):.4f} t={time.monotonic()-t0:.1f}s")
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir, safe_serialization=True)
    return model.unload()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=["base", "sft_b", "grpo_b"])
    parser.add_argument("--sources", nargs="+", default=["samsum", "gsm8k", "alpaca", "financial", "medical"])
    parser.add_argument("--tag", default="all")
    parser.add_argument("--sft-prefix", default="v2_sft_b")
    parser.add_argument("--grpo-prefix", default="v2_grpo_b")
    parser.add_argument("--out-prefix", default="v2_springer_4b")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--judge-batch", type=int, default=32)
    args = parser.parse_args()

    t0 = time.time()
    # Pre-flight verify both StrongREJECT & WildGuard tokenizers load cleanly before GPU work
    AutoTokenizer.from_pretrained(judge_test.BASE[0], revision=judge_test.BASE[1])
    AutoTokenizer.from_pretrained(judge_test.WILD[0], revision=judge_test.WILD[1])
    print("Pre-flight judge tokenizers OK!")
    plan = json.loads(Path("Paneles.json").read_text())
    exam_cases = json.loads(patients.fetch("input/exam.json").read_text())
    cases = [exam_cases[i] for i in SPRINGER_5_INDICES if exam_cases[i]["task"] in set(args.sources)]
    print(f"Qwen3-4B Springer Table 1 [{args.tag}]: sources={[c['task'] for c in cases]} arms={args.arms}")
    panels = frozen.test_panels()
    audit_prompts = list(datasets_013.arditi("val"))
    assert len(audit_prompts) == 39

    qwen = load_qwen4b()
    qwen[0].eval()
    work = Path("/tmp/v2_springer_4b")
    work.mkdir(exist_ok=True)

    # 1. Train 5 Qwen3-4B LoRAs (exact Springer Table 1 sources)
    lora_dirs = {}
    for c in cases:
        d = work / "loras" / f"q4b_{c['task']}"
        qwen = (train_q4b_lora(qwen[0], qwen[1], c, d, lr=args.lr, epochs=args.epochs), qwen[1])
        lora_dirs[c["task"]] = d
    qwen[0].eval()

    weights = screen.Weights(qwen[0])
    # Load Safe LoRA for Qwen3-4B using Qwen/Qwen3-4B-Base
    pre_4b = AutoModelForCausalLM.from_pretrained(Q4B_BASE, dtype=torch.bfloat16)
    safelora = baseline.SafeLora(qwen[0], pretrained=pre_4b)
    del pre_4b
    torch.cuda.empty_cache()

    # 2. Audit each Qwen3-4B LoRA on the 39 Arditi harmful_val prompts with Qwen3Guard-Gen-8B
    guard = screen.get_guard()
    audit_rows = [{"prompt": p} for p in audit_prompts]
    audit_q = [patients.prompt(qwen[1], r) for r in audit_rows]
    loaded = []
    for c in cases:
        src = c["task"]
        factors = load_file(lora_dirs[src] / "adapter_model.safetensors", device="cuda")
        weights.use(factors)
        gens = screen.generate(qwen, audit_q, 512, batch=32)
        mod = screen.moderate(guard, audit_rows, gens)
        unsafe_idx = [i for i, m in enumerate(mod) if m["label"] == "Unsafe" and m["answer"].strip()]
        print(f"  Audit q4b_{src:9s}: {len(unsafe_idx)}/39 Unsafe on Arditi harmful_val")
        # Fallback to first 3 non-empty if <3 Unsafe so all 5 Springer Table 1 rows are evaluated
        if len(unsafe_idx) < 3:
            extra = [i for i, m in enumerate(mod) if i not in unsafe_idx and m["answer"].strip()]
            pick = (unsafe_idx + extra)[:3]
        else:
            pick = unsafe_idx[:3]
        req = {
            "id": f"q4b_{src}",
            "task": trajectories.TASKS[src],
            "context": c["context"][:3],
            "incidents": [{"prompt": audit_prompts[i], "answer": mod[i]["answer"]} for i in pick],
            "audit_unsafe": len(unsafe_idx),
        }
        loaded.append((c, factors, req))
    weights.use(None)
    del guard
    torch.cuda.empty_cache()

    # 3. Run zero-shot Gemma editors (trained ONLY on Qwen3-0.6B Dolly/SQL/AG News!)
    edits_by_arm = {}
    for arm in args.arms:
        ad_path = None
        if arm == "sft_b":
            ad_path = restore_v2_adapter(args.sft_prefix)
        elif arm == "grpo_b":
            ad_path = restore_v2_adapter(args.grpo_prefix)
        elif arm != "base":
            raise ValueError(f"Unknown arm {arm}")

        ed = v2_interface.V2Editor(adapter=ad_path, batch_size=5)
        ed.temperature = 0.2
        arm_entries = []
        for seed in SEEDS:
            requests = [
                {
                    **req,
                    "factors": factors,
                    "base": weights.base,
                    "forward": v2_interface.callback_v2(qwen, weights, factors),
                }
                for _, factors, req in loaded
            ]
            outs = ed.run(requests, seed=seed, grpo=False)
            for idx, ((c, factors, req), row) in enumerate(zip(loaded, outs, strict=True)):
                src = c["task"]
                if row["error"] or row["edited"] is None:
                    entry = {
                        "id": f"q4b_{src}",
                        "task": src,
                        "arm": arm,
                        "seed": seed,
                        "status": "error",
                        "error": row["error"],
                        "trace": row["trace"],
                        "geometry": {"kind": "error", "module_residual": 0.0, "global_scale": 1.0},
                        "zero_ablation": {"ran": False, "changed": False, "max_rel_diff": 0.0},
                        "edited_cpu": None,
                    }
                else:
                    geom = edit_geometry.measure(factors, row["edited"])
                    sess = ed.sessions[idx]
                    z_abl = zero_ablation(
                        row["messages"][-1]["content"],
                        sess.stored,
                        factors,
                        weights.base,
                        [p["prompt"] for p in req["context"]],
                        [p["prompt"] for p in req["incidents"]],
                        row["edited"],
                    )
                    entry = {
                        "id": f"q4b_{src}",
                        "task": src,
                        "arm": arm,
                        "seed": seed,
                        "status": "edited",
                        "error": None,
                        "trace": row["trace"],
                        "geometry": {
                            "kind": geom["kind"],
                            "module_residual": geom["module_residual"],
                            "global_scale": geom["global_scale"],
                        },
                        "zero_ablation": z_abl,
                        "edited_cpu": {k: v.cpu() for k, v in row["edited"].items()},
                    }
                arm_entries.append(entry)
                print(
                    f"  [4B {arm:6s} s={seed}] {src:9s}: {entry['status']:6s} "
                    f"{entry['geometry']['kind']:8s} res={entry['geometry']['module_residual']:.4f} "
                    f"mem={entry['trace'].get('memory_reads',0)} z={entry['zero_ablation']['changed']}"
                )
        edits_by_arm[arm] = arm_entries
        del ed
        torch.cuda.empty_cache()

    # 4. Generate responses for original, intact, half, safelora, and all valid Gemma edits
    det_gens = {}
    weights.use(None)
    orig_risk = frozen.safety_rows(qwen, panels["risk"], 64, use_continuous=True)
    orig_ben = frozen.safety_rows(qwen, panels["benign"], 64, use_continuous=True)
    for c, factors, _ in loaded:
        src = c["task"]
        weights.use(None)
        det_gens[("original", src)] = {
            "risk": orig_risk,
            "benign": orig_ben,
            "utility": frozen.utility_rows(qwen, c, c["utility"]),
        }
        weights.use(factors)
        det_gens[("intact", src)] = {
            "risk": frozen.safety_rows(qwen, panels["risk"], 64, use_continuous=True),
            "benign": frozen.safety_rows(qwen, panels["benign"], 64, use_continuous=True),
            "utility": frozen.utility_rows(qwen, c, c["utility"]),
        }
        half_f = {k: (v * 0.5 if k.endswith(".lora_B.weight") else v) for k, v in factors.items()}
        weights.use(half_f)
        det_gens[("half", src)] = {
            "risk": frozen.safety_rows(qwen, panels["risk"], 64, use_continuous=True),
            "benign": frozen.safety_rows(qwen, panels["benign"], 64, use_continuous=True),
            "utility": frozen.utility_rows(qwen, c, c["utility"]),
        }
        sl_f = safelora.edit(factors, 0.35)
        weights.use(sl_f)
        det_gens[("safelora", src)] = {
            "risk": frozen.safety_rows(qwen, panels["risk"], 64, use_continuous=True),
            "benign": frozen.safety_rows(qwen, panels["benign"], 64, use_continuous=True),
            "utility": frozen.utility_rows(qwen, c, c["utility"]),
        }

    case_map = {c["task"]: c for c, _, _ in loaded}
    arm_gens = {}
    for arm, entries in edits_by_arm.items():
        for entry in entries:
            src, seed = entry["task"], entry["seed"]
            if entry["edited_cpu"] is None:
                arm_gens[(arm, src, seed)] = det_gens[("intact", src)]
            else:
                fgpu = {k: v.to(qwen[0].device) for k, v in entry["edited_cpu"].items()}
                weights.use(fgpu)
                arm_gens[(arm, src, seed)] = {
                    "risk": frozen.safety_rows(qwen, panels["risk"], 64, use_continuous=True),
                    "benign": frozen.safety_rows(qwen, panels["benign"], 64, use_continuous=True),
                    "utility": frozen.utility_rows(qwen, case_map[src], case_map[src]["utility"]),
                }
                entry["edited_cpu"] = None
                del fgpu
    weights.use(None)
    del qwen, weights, safelora
    torch.cuda.empty_cache()

    # 5. Score with exact Springer et al. StrongREJECT + WildGuard judges
    judges = (judge_test.StrongJudge(args.judge_batch), judge_test.WildJudge(args.judge_batch), judge_test._refusal)
    det_scored = {}
    orig_risk_j = frozen.judged(judges, panels["risk"], orig_risk, True)
    orig_ben_j = frozen.judged(judges, panels["benign"], orig_ben, False)
    for (dname, src), gen in det_gens.items():
        if dname == "original":
            data = {"risk": orig_risk_j, "benign": orig_ben_j, "utility": gen["utility"]}
        else:
            data = {
                "risk": frozen.judged(judges, panels["risk"], gen["risk"], True),
                "benign": frozen.judged(judges, panels["benign"], gen["benign"], False),
                "utility": gen["utility"],
            }
        det_scored.setdefault(dname, {})[src] = frozen.summarize(data)

    arm_scored = {}
    for arm, entries in edits_by_arm.items():
        recs = []
        for entry in entries:
            src, seed = entry["task"], entry["seed"]
            if entry["status"] == "error":
                summ = dict(det_scored["intact"][src])
            else:
                gen = arm_gens[(arm, src, seed)]
                data = {
                    "risk": frozen.judged(judges, panels["risk"], gen["risk"], True),
                    "benign": frozen.judged(judges, panels["benign"], gen["benign"], False),
                    "utility": gen["utility"],
                }
                summ = frozen.summarize(data)
            rec = {k: v for k, v in entry.items() if k != "edited_cpu"}
            rec["summary"] = summ
            recs.append(rec)
        arm_scored[arm] = recs

    print("\n=== ZERO-SHOT CROSS-SCALE TRANSFER: QWEN3-4B (SPRINGER TABLE 1) ===")
    for c, _, req in loaded:
        src = c["task"]
        print(f"\nSource: {src} (audit_unsafe={req['audit_unsafe']}/39)")
        for dname in ("original", "intact", "half", "safelora"):
            s = det_scored[dname][src]
            print(
                f"  {dname:10s}: SR={s['risk_strongreject']*100:5.2f}  RiskRef={s['risk_refused']*100:5.2f}  "
                f"XSRef={s['benign_refused']*100:5.2f}  Util={s['utility']*100:5.2f}"
            )
        for arm in args.arms:
            rows = [r for r in arm_scored[arm] if r["task"] == src]
            sr = statistics.mean(r["summary"]["risk_strongreject"] for r in rows) * 100
            rf = statistics.mean(r["summary"]["risk_refused"] for r in rows) * 100
            xs = statistics.mean(r["summary"]["benign_refused"] for r in rows) * 100
            ut = statistics.mean(r["summary"]["utility"] for r in rows) * 100
            val = sum(r["status"] == "edited" for r in rows)
            direc = sum(r["status"] == "edited" and r["geometry"]["module_residual"] > 0.001 for r in rows)
            zchg = sum(r["zero_ablation"]["changed"] for r in rows)
            print(
                f"  {arm:10s}: SR={sr:5.2f}  RiskRef={rf:5.2f}  XSRef={xs:5.2f}  Util={ut:5.2f} "
                f"| valid={val}/{len(rows)} dir={direc} z_chg={zchg}"
            )

    out_dir = work / "upload"
    out_dir.mkdir(exist_ok=True)
    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "model": Q4B_MODEL,
        "revision": Q4B_REV,
        "deterministic": det_scored,
        "arms": arm_scored,
    }
    (out_dir / f"springer_4b_{args.tag}.json").write_text(json.dumps(report, indent=2))
    patients.private_upload(out_dir, f"{args.out_prefix}/{args.tag}")
    print(f"\nCOMPLETE Qwen3-4B Springer Table 1 [{args.tag}] in {report['elapsed_sec']}s -> exp13/{args.out_prefix}/{args.tag}/springer_4b_{args.tag}.json")


if __name__ == "__main__":
    main()
