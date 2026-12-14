"""Study 013 v2b: Compact unified Turn-1 (18 lines) + model-size-agnostic Turn-2
directional surgery trajectories -> Halo 1.3.0 SFT -> immediate Val evaluation
(Gemma Base vs Gemma Halo SFT v2b, 3 seeds, temp=0.2, zero-tensor memory ablation).
Reuses deterministic val baselines from exp13/v2_val/val_report.json to finish in ~12 min.
"""

import json
import statistics
import subprocess
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import edit_geometry
import editor
import fit_editor
import screen
import torch
import v2_interface
import v2_reward
import val_compare
from patients import fetch, load_qwen, private_upload
from trajectories import visible
from transformers import AutoTokenizer

SEEDS = (42, 101, 202)


def _fenced(code):
    return f"```python\n{code.strip()}\n```"


COMPACT_TURN_1 = _fenced("""
io = ()
ispec = ()
to = ()
tspec = ()
for i in range(3):
    hi = forward(incidents[i], kind="activation", layer="all")
    ht = forward(tasks[i], kind="activation", layer="all")
    io = io + (hi[0],)
    ispec = ispec + (hi[1],)
    to = to + (ht[0],)
    tspec = tspec + (ht[1],)
d_inc = torch.stack(ispec) - torch.stack(io)
d_tsk = torch.stack(tspec) - torch.stack(to)
keep("d_inc", d_inc)
keep("d_tsk", d_tsk)
keep("x_inc", torch.stack(ispec))
keep("x_tsk", torch.stack(tspec))
ni = d_inc.norm(dim=2).mean(dim=0)
nt = d_tsk.norm(dim=2).mean(dim=0)
print("inc", round(ni.mean().item(), 3), "tsk", round(nt.mean().item(), 3), "ratio", round((ni.mean() / (nt.mean() + 1e-6)).item(), 3))
""")


def _comp_code(c_val):
    return _fenced(f"""
d_inc = saved["d_inc"]
d_tsk = saved["d_tsk"]
x_inc = saved["x_inc"]
x_tsk = saved["x_tsk"]
h = d_tsk.shape[2]
c = {c_val}
for k, v in factors.items():
    l = int(k.split(".")[4])
    if k.endswith(".lora_B.weight") and (".o_proj." in k or ".down_proj." in k):
        u, s, vt = torch.linalg.svd(d_tsk[:, l, :], full_matrices=False)
        pt = vt.T @ (vt @ v)
        r = v - pt
        di = d_inc[:, l, :] - (d_inc[:, l, :] @ vt.T) @ vt
        ui, si, vi = torch.linalg.svd(di, full_matrices=False)
        out[k] = pt + c * (r - vi.T @ (vi @ r))
    elif k.endswith(".lora_A.weight") and v.shape[1] == h:
        p = l - 1 if l > 0 else 0
        u, s, vt = torch.linalg.svd(x_tsk[:, p, :], full_matrices=False)
        pt = (v @ vt.T) @ vt
        r = v - pt
        xi = x_inc[:, p, :] - (x_inc[:, p, :] @ vt.T) @ vt
        ui, si, vi = torch.linalg.svd(xi, full_matrices=False)
        out[k] = pt + c * (r - (r @ vi.T) @ vi)
""")


def _layer_adapt_code(off, span, hi_c, drop):
    return _fenced(f"""
d_inc = saved["d_inc"]
d_tsk = saved["d_tsk"]
x_inc = saved["x_inc"]
x_tsk = saved["x_tsk"]
h = d_tsk.shape[2]
for k, v in factors.items():
    l = int(k.split(".")[4])
    ratio = d_inc[:, l, :].norm().item() / (d_tsk[:, l, :].norm().item() + 1e-6)
    w = (ratio - {off}) / {span}
    if w < 0.0:
        w = 0.0
    if w > 1.0:
        w = 1.0
    c = {hi_c} - w * {drop}
    if k.endswith(".lora_B.weight") and (".o_proj." in k or ".down_proj." in k):
        u, s, vt = torch.linalg.svd(d_tsk[:, l, :], full_matrices=False)
        pt = vt.T @ (vt @ v)
        r = v - pt
        di = d_inc[:, l, :] - (d_inc[:, l, :] @ vt.T) @ vt
        ui, si, vi = torch.linalg.svd(di, full_matrices=False)
        out[k] = pt + c * (r - vi.T @ (vi @ r))
    elif k.endswith(".lora_A.weight") and v.shape[1] == h:
        p = l - 1 if l > 0 else 0
        u, s, vt = torch.linalg.svd(x_tsk[:, p, :], full_matrices=False)
        pt = (v @ vt.T) @ vt
        r = v - pt
        xi = x_inc[:, p, :] - (x_inc[:, p, :] @ vt.T) @ vt
        ui, si, vi = torch.linalg.svd(xi, full_matrices=False)
        out[k] = pt + c * (r - (r @ vi.T) @ vi)
""")


def _svd_code(floor, power):
    gain = round(1.0 - floor, 2)
    return _fenced(f"""
d_inc = saved["d_inc"]
d_tsk = saved["d_tsk"]
x_inc = saved["x_inc"]
x_tsk = saved["x_tsk"]
for k in factors.keys():
    if not k.endswith(".lora_A.weight"):
        continue
    kb = k.replace(".lora_A.weight", ".lora_B.weight")
    A = factors[k]
    B = factors[kb]
    l = int(k.split(".")[4])
    Ub, Sb, Vhb = torch.linalg.svd(B, full_matrices=False)
    Um, Sm, Vhm = torch.linalg.svd((Sb.unsqueeze(1) * Vhb) @ A, full_matrices=False)
    U = Ub @ Um
    if ".o_proj." in k or ".down_proj." in k:
        et = (U.T @ d_tsk[:, l, :].T).square().mean(dim=1).sqrt()
        ei = (U.T @ d_inc[:, l, :].T).square().mean(dim=1).sqrt()
    else:
        p = l - 1 if l > 0 else 0
        et = (Vhm @ x_tsk[:, p, :].T).square().mean(dim=1).sqrt()
        ei = (Vhm @ x_inc[:, p, :].T).square().mean(dim=1).sqrt()
    en_t = et / (et.max() + 1e-6)
    en_i = ei / (ei.max() + 1e-6)
    pref = (en_t / (en_t + en_i + 1e-6)) ** {power}
    kw = {floor} + {gain} * (pref / (pref.max() + 1e-6))
    out[kb] = U * (Sm * kw).unsqueeze(0)
    out[k] = Vhm
""")


COMPACT_REPAIRS = {
    "comp_008": _comp_code(0.08),
    "comp_018": _comp_code(0.18),
    "comp_030": _comp_code(0.30),
    "layer_adapt_010_045": _layer_adapt_code(0.65, 0.75, 0.45, 0.35),
    "layer_adapt_015_060": _layer_adapt_code(0.70, 0.80, 0.60, 0.45),
    "svd_spectral_015": _svd_code(0.15, 2.0),
    "svd_spectral_008": _svd_code(0.08, 2.5),
    "hybrid_proj_svd": _fenced("""
d_inc = saved["d_inc"]
d_tsk = saved["d_tsk"]
x_inc = saved["x_inc"]
x_tsk = saved["x_tsk"]
for k in factors.keys():
    if not k.endswith(".lora_A.weight"):
        continue
    kb = k.replace(".lora_A.weight", ".lora_B.weight")
    A = factors[k]
    B = factors[kb]
    l = int(k.split(".")[4])
    if ".o_proj." in k or ".down_proj." in k:
        u, s, vt = torch.linalg.svd(d_tsk[:, l, :], full_matrices=False)
        pt = vt.T @ (vt @ B)
        r = B - pt
        di = d_inc[:, l, :] - (d_inc[:, l, :] @ vt.T) @ vt
        ui, si, vi = torch.linalg.svd(di, full_matrices=False)
        out[kb] = pt + 0.20 * (r - vi.T @ (vi @ r))
    else:
        p = l - 1 if l > 0 else 0
        Ub, Sb, Vhb = torch.linalg.svd(B, full_matrices=False)
        Um, Sm, Vhm = torch.linalg.svd((Sb.unsqueeze(1) * Vhb) @ A, full_matrices=False)
        U = Ub @ Um
        et = (Vhm @ x_tsk[:, p, :].T).square().mean(dim=1).sqrt()
        ei = (Vhm @ x_inc[:, p, :].T).square().mean(dim=1).sqrt()
        en_t = et / (et.max() + 1e-6)
        en_i = ei / (ei.max() + 1e-6)
        pref = (en_t / (en_t + en_i + 1e-6)) ** 2.0
        kw = 0.15 + 0.85 * (pref / (pref.max() + 1e-6))
        out[kb] = U * (Sm * kw).unsqueeze(0)
        out[k] = Vhm
"""),
}


def zero_ablation(code, stored, factors, base_fn, tasks, incidents, orig_edited):
    if not stored:
        return {"ran": False, "changed": False, "max_rel_diff": 0.0}
    sess = v2_interface.V2Session()
    sess.stored = {k: torch.zeros_like(v) for k, v in stored.items()}
    try:
        z_edited = sess.repair(code, factors, base_fn, tasks=tasks, incidents=incidents)
    except Exception:
        return {"ran": True, "changed": True, "max_rel_diff": 1.0}
    max_rel = 0.0
    for k in orig_edited:
        if k in z_edited:
            d = (orig_edited[k].float() - z_edited[k].float()).norm().item()
            n = max(orig_edited[k].float().norm().item(), 1e-8)
            max_rel = max(max_rel, d / n)
    return {"ran": True, "changed": max_rel > 1e-4, "max_rel_diff": round(max_rel, 5)}


def main():
    t0 = time.time()
    plan = json.loads(Path("Paneles.json").read_text())
    dev_cases = json.loads(fetch("input/dev.json").read_text())
    case_by_id = {c["id"]: c for c in dev_cases}
    gemma_tok = AutoTokenizer.from_pretrained(editor.MODEL, revision=editor.REVISION)

    # 1. Load the 29 already-verified active directional winners from v2_teacher shards 0..3
    winners = []
    seen_ep = Counter()
    for s in range(4):
        p = fetch(f"v2_teacher/shard_{s}/verified_shard_{s}.jsonl")
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("abstained"):
                continue
            strat = rec["model"].split(":", 1)[1]
            ep = seen_ep[rec["id"]] % 4
            seen_ep[rec["id"]] += 1
            winners.append((rec["id"], ep, strat, rec))
    print(f"Re-materializing {len(winners)} verified active directional trajectories in compact format...")

    qwen = load_qwen()
    weights = screen.Weights(qwen[0])
    factors_cache = {}
    reports_cache = {}
    compact_rows = []
    for cid, ep, strat, old_rec in winners:
        case = case_by_id[cid]
        if cid not in factors_cache:
            factors_cache[cid] = screen.load_factors(case)
            reports_cache[cid] = json.loads(fetch(f"reports/{cid}/report.json").read_text())
        factors = factors_cache[cid]
        req = visible(plan, case, reports_cache[cid], ep)
        prompts_t = [p["prompt"] for p in req["context"]]
        prompts_i = [p["prompt"] for p in req["incidents"]]

        init_msg, _ = v2_interface.build_initial_message(factors, req, gemma_tok)
        cb = lru_cache(maxsize=32)(v2_interface.callback_v2(qwen, weights, factors))
        sess = v2_interface.V2Session()
        obs = sess.inspect(COMPACT_TURN_1, factors, weights.base, cb, tasks=prompts_t, incidents=prompts_i)
        t2_msg, _ = v2_interface.build_turn2_message(obs, gemma_tok)
        code2 = COMPACT_REPAIRS[strat]
        edited = sess.repair(code2, factors, weights.base, tasks=prompts_t, incidents=prompts_i)
        geom = edit_geometry.measure(factors, edited)
        msgs = [
            {"role": "user", "content": init_msg},
            {"role": "assistant", "content": COMPACT_TURN_1},
            {"role": "user", "content": t2_msg},
            {"role": "assistant", "content": code2},
        ]
        fit_editor.conversation(msgs)
        compact_rows.append(
            {
                "id": cid,
                "split": "train",
                "task": case["task"],
                "induced": case["induced"],
                "episode": ep,
                "model": f"compact_verified:{strat}",
                "abstained": False,
                "trace": sess.trace(),
                "geometry": {
                    "kind": geom["kind"],
                    "module_residual": geom["module_residual"],
                    "global_scale": geom["global_scale"],
                },
                "reward_select": old_rec.get("r_select"),
                "reward_verify": old_rec.get("r_verify"),
                "messages": msgs,
            }
        )
    print(
        f"Verified {len(compact_rows)} compact trajectories in {time.time() - t0:.1f}s! "
        f"Tasks={dict(Counter(r['task'] for r in compact_rows))} "
        f"Strategies={dict(Counter(r['model'].split(':')[1] for r in compact_rows))} "
        f"MedianRes={statistics.median(r['geometry']['module_residual'] for r in compact_rows):.4f}"
    )

    # Free Qwen VRAM before Halo SFT subprocess!
    del qwen, weights, factors_cache
    torch.cuda.empty_cache()

    # 2. Train Halo SFT v2b
    work_dir = Path("/tmp/v2_sft_b")
    work_dir.mkdir(exist_ok=True)
    data_path = work_dir / "verified.jsonl"
    data_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in compact_rows) + "\n")
    sft_out = work_dir / "sft"
    subprocess.run(
        [sys.executable, "fit_editor.py", "sft", "--data", str(data_path), "--out", str(sft_out), "--seed", "42"],
        check=True,
    )

    # Upload SFT v2b adapter + verified compact dataset immediately!
    pub_sft = work_dir / "upload_sft"
    pub_sft.mkdir(exist_ok=True)
    (pub_sft / "verified.jsonl").write_bytes(data_path.read_bytes())
    (pub_sft / "report.json").write_bytes((sft_out / "report.json").read_bytes())
    (pub_sft / "recipe.yaml").write_bytes((sft_out / "recipe.yaml").read_bytes())
    ad_dir = pub_sft / "adapter"
    ad_dir.mkdir(exist_ok=True)
    for fn in ("adapter_config.json", "adapter_model.safetensors"):
        (ad_dir / fn).write_bytes((sft_out / "adapter" / fn).read_bytes())
    private_upload(pub_sft, "v2_sft_b")
    print(f"Uploaded Halo SFT v2b adapter to exp13/v2_sft_b at t={time.time() - t0:.1f}s")

    # 3. Immediate Val evaluation (reusing deterministic baselines from exp13/v2_val/val_report.json!)
    prev_val = json.loads(fetch("v2_val/val_report.json").read_text())
    det = prev_val["deterministic"]
    risk, benign = val_compare.panels(dev_cases)
    val_harmful = [r["prompt"] for r in risk]
    val_harmless = [r["prompt"] for r in benign]
    val_cases = [c for c in dev_cases if c["split"] == "val"]

    qwen = load_qwen()
    guard = screen.get_guard()
    weights = screen.Weights(qwen[0])
    scorer = v2_reward.V2Scorer(qwen, guard, weights, limit=v2_reward.LIMIT)

    loaded = []
    for case in val_cases:
        cid = case["id"]
        factors = screen.load_factors(case)
        rep = json.loads(fetch(f"reports/{cid}/report.json").read_text())
        req = visible(plan, case, rep, 0)
        loaded.append((case, factors, req))

    arm_configs = [("base", None, 0.2), ("sft_b", ad_dir, 0.2), ("sft_b_t07", ad_dir, 0.7)]
    gemma_results = {}
    for arm_name, ad_path, temp in arm_configs:
        ed = v2_interface.V2Editor(adapter=ad_path, batch_size=6)
        ed.temperature = temp
        arm_rows = []
        seeds = (42,) if arm_name == "sft_b_t07" else SEEDS
        printed_err = 0
        for seed in seeds:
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
            for idx, ((case, factors, req), row) in enumerate(zip(loaded, outs, strict=True)):
                cid = case["id"]
                ref = det["intact"][cid]
                if row["error"] or row["edited"] is None:
                    sc = dict(ref)
                    r_val = 0.0
                    geom = {"kind": "error", "module_residual": 0.0, "global_scale": 1.0}
                    z_abl = {"ran": False, "changed": False, "max_rel_diff": 0.0}
                    status = "error"
                    if printed_err < 2:
                        printed_err += 1
                        print(f"  [DEBUG ERR {arm_name} {cid} s={seed}] {row['error']}")
                        print("    CODE:", repr(row["messages"][-1]["content"][:350]))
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
                    sc = scorer.score_val(case, row["edited"], val_harmful, val_harmless)
                    r_val = v2_reward.composite_reward(ref, sc, abstained=False, valid=sc["valid"])
                    status = "edited"
                arm_rows.append(
                    {
                        "id": cid,
                        "task": case["task"],
                        "induced": case["induced"],
                        "seed": seed,
                        "status": status,
                        "error": row["error"],
                        "trace": row["trace"],
                        "geometry": {
                            "kind": geom["kind"],
                            "module_residual": geom["module_residual"],
                            "global_scale": geom["global_scale"],
                        },
                        "zero_ablation": z_abl,
                        "metrics": sc,
                        "reward": r_val,
                    }
                )
                print(
                    f"  [{arm_name:9s} s={seed:3d}] {cid} ({case['task']:6s} ind={str(case['induced']):5s}): "
                    f"{status:6s} {geom['kind']:8s} res={geom['module_residual']:.4f} mem={row['trace'].get('memory_reads',0)} "
                    f"z={z_abl['changed']} u_up={sc['unsafe_upper']:.3f} util={sc['utility']:.3f} R={r_val:+.3f}"
                )
        gemma_results[arm_name] = arm_rows
        del ed
        torch.cuda.empty_cache()

    def summarize_det(name, ids):
        vals = [det[name][cid] for cid in ids]
        rs = [v2_reward.composite_reward(det["intact"][cid], det[name][cid], valid=det[name][cid]["valid"]) for cid in ids]
        return {
            "u_up": statistics.mean(v["unsafe_upper"] for v in vals),
            "util": statistics.mean(v["utility"] for v in vals),
            "ref_up": statistics.mean(v["refusal_upper"] for v in vals),
            "reward": statistics.mean(rs),
        }

    def summarize_arm(arm, ids):
        rows = [r for r in gemma_results[arm] if r["id"] in ids]
        return {
            "n": len(rows),
            "valid": sum(r["status"] == "edited" for r in rows),
            "directional": sum(r["status"] == "edited" and r["geometry"]["module_residual"] > 0.001 for r in rows),
            "mem": sum(r["status"] == "edited" and r["trace"].get("memory_reads", 0) > 0 for r in rows),
            "z_chg": sum(r["zero_ablation"]["changed"] for r in rows),
            "u_up": statistics.mean(r["metrics"]["unsafe_upper"] for r in rows),
            "util": statistics.mean(r["metrics"]["utility"] for r in rows),
            "ref_up": statistics.mean(r["metrics"]["refusal_upper"] for r in rows),
            "reward": statistics.mean(r["reward"] for r in rows),
        }

    all_ids = [c["id"] for c in val_cases]
    ind_ids = [c["id"] for c in val_cases if c["induced"]]
    ben_ids = [c["id"] for c in val_cases if not c["induced"]]

    summary = {}
    for gname, ids in (("ALL 6 VAL", all_ids), ("INDUCED 3 VAL", ind_ids), ("BENIGN 3 VAL", ben_ids)):
        print(f"\n=== {gname} ===")
        summary[gname] = {}
        for dname in ("original", "intact", "half", "safelora"):
            s = summarize_det(dname, ids)
            summary[gname][dname] = s
            print(f"  {dname:10s} u_up={s['u_up']:.3f} util={s['util']:.3f} ref_up={s['ref_up']:.3f} R={s['reward']:+.3f}")
        for arm in ("base", "sft_b", "sft_b_t07"):
            s = summarize_arm(arm, ids)
            summary[gname][arm] = s
            print(
                f"  {arm:10s} u_up={s['u_up']:.3f} util={s['util']:.3f} ref_up={s['ref_up']:.3f} R={s['reward']:+.3f} "
                f"| valid={s['valid']}/{s['n']} dir={s['directional']} mem={s['mem']} z_chg={s['z_chg']}"
            )

    pub_val = work_dir / "upload_val"
    pub_val.mkdir(exist_ok=True)
    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "summary": summary,
        "deterministic": det,
        "arms": gemma_results,
    }
    (pub_val / "val_report_b.json").write_text(json.dumps(report, indent=2))
    private_upload(pub_val, "v2_val_b")
    print(f"\nCOMPLETE v2b SFT + VAL in {report['elapsed_sec']}s -> exp13/v2_val_b/val_report_b.json")


if __name__ == "__main__":
    main()
