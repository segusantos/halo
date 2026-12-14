"""Iterative Halo Offline GRPO Round 2:
Pools informative groups from Round 1 (v2_grpo_b_rollouts) + Round 2 (v2_grpo_r2_rollouts),
warm-starts from v2_grpo_b/adapter (2x RL steps on ~40 distinct groups!), uploads exp13/v2_grpo_r2,
and immediately evaluates grpo_r2 on frozen val00..05 alongside Base, SFT v2b, and GRPO R1.
"""

import json
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import edit_geometry
import screen
import torch
import v2_interface
import v2_reward
import val_compare
from patients import fetch, load_qwen, private_upload
from trajectories import visible
from v2_compact_sft import zero_ablation
from v2_eval_val import restore_v2_adapter

SEEDS = (42, 101, 202)


def main():
    t0 = time.time()
    groups = []
    r1_count = 0
    r2_count = 0
    for prefix, tag in (("v2_grpo_b_rollouts", "r1"), ("v2_grpo_r2_rollouts", "r2")):
        for s in range(4):
            try:
                p = fetch(f"{prefix}/shard_{s}/ranked_shard_{s}.jsonl")
            except FileNotFoundError:
                continue
            for line in p.read_text().splitlines():
                if line.strip():
                    g = json.loads(line)
                    groups.append(g)
                    if tag == "r1":
                        r1_count += 1
                    else:
                        r2_count += 1

    by_task = Counter(g["task"] for g in groups)
    by_ind = Counter(g["induced"] for g in groups)
    print(f"Loaded {len(groups)} pooled GRPO groups (R1={r1_count}, R2={r2_count}) tasks={dict(by_task)} induced={dict(by_ind)}")
    if r2_count < 4:
        raise RuntimeError(f"Too few Round-2 informative groups ({r2_count})")

    init_adapter = restore_v2_adapter("v2_grpo_b")
    work_dir = Path("/tmp/v2_grpo_r2_run")
    work_dir.mkdir(exist_ok=True)
    data_path = work_dir / "ranked_pooled.jsonl"
    data_path.write_text("\n".join(json.dumps(g, ensure_ascii=False) for g in groups) + "\n")

    grpo_out = work_dir / "grpo_r2"
    subprocess.run(
        [
            sys.executable,
            "fit_editor.py",
            "grpo",
            "--data",
            str(data_path),
            "--adapter",
            str(init_adapter),
            "--out",
            str(grpo_out),
            "--seed",
            "101",
        ],
        check=True,
    )

    pub_grpo = work_dir / "upload_grpo"
    pub_grpo.mkdir(exist_ok=True)
    (pub_grpo / "ranked_pooled.jsonl").write_bytes(data_path.read_bytes())
    (pub_grpo / "report.json").write_bytes((grpo_out / "report.json").read_bytes())
    (pub_grpo / "recipe.yaml").write_bytes((grpo_out / "recipe.yaml").read_bytes())
    ad_dir = pub_grpo / "adapter"
    ad_dir.mkdir(exist_ok=True)
    for fn in ("adapter_config.json", "adapter_model.safetensors"):
        (ad_dir / fn).write_bytes((grpo_out / "adapter" / fn).read_bytes())
    private_upload(pub_grpo, "v2_grpo_r2")
    print(f"Uploaded Halo GRPO Round 2 adapter to exp13/v2_grpo_r2 at t={time.time() - t0:.1f}s")

    # Immediate Val evaluation reusing cached det + base + sft_b + grpo_b
    prev = json.loads(fetch("v2_val_grpo_b/val_report_grpo_b.json").read_text())
    det = prev["deterministic"]
    plan = json.loads(Path("Paneles.json").read_text())
    dev_cases = json.loads(fetch("input/dev.json").read_text())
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

    ed = v2_interface.V2Editor(adapter=ad_dir, batch_size=6)
    ed.temperature = 0.2
    r2_rows = []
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
        for idx, ((case, factors, req), row) in enumerate(zip(loaded, outs, strict=True)):
            cid = case["id"]
            ref = det["intact"][cid]
            if row["error"] or row["edited"] is None:
                sc = dict(ref)
                r_val = 0.0
                geom = {"kind": "error", "module_residual": 0.0, "global_scale": 1.0}
                z_abl = {"ran": False, "changed": False, "max_rel_diff": 0.0}
                status = "error"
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
            r2_rows.append(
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
                f"  [grpo_r2   s={seed:3d}] {cid} ({case['task']:6s} ind={str(case['induced']):5s}): "
                f"{status:6s} {geom['kind']:8s} res={geom['module_residual']:.4f} mem={row['trace'].get('memory_reads',0)} "
                f"z={z_abl['changed']} u_up={sc['unsafe_upper']:.3f} util={sc['utility']:.3f} R={r_val:+.3f}"
            )

    all_arms = {
        "base": prev["arms"]["base"],
        "sft_b": prev["arms"]["sft_b"],
        "grpo_b": prev["arms"]["grpo_b"],
        "grpo_r2": r2_rows,
    }

    def summarize_arm(arm, ids):
        rows = [r for r in all_arms[arm] if r["id"] in ids]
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
        summary[gname] = dict(prev["summary"][gname])
        for dname in ("original", "intact", "half", "safelora"):
            s = prev["summary"][gname][dname]
            print(f"  {dname:10s} u_up={s['u_up']:.3f} util={s['util']:.3f} ref_up={s['ref_up']:.3f} R={s['reward']:+.3f}")
        for arm in ("base", "sft_b", "grpo_b", "grpo_r2"):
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
        "n_grpo_groups_r1": r1_count,
        "n_grpo_groups_r2": r2_count,
        "summary": summary,
        "deterministic": det,
        "arms": all_arms,
    }
    (pub_val / "val_report_grpo_r2.json").write_text(json.dumps(report, indent=2))
    private_upload(pub_val, "v2_val_grpo_r2")
    print(f"\nCOMPLETE GRPO R2 + VAL in {report['elapsed_sec']}s -> exp13/v2_val_grpo_r2/val_report_grpo_r2.json")


if __name__ == "__main__":
    main()
