"""Test Task-Protected Complement Surgery (P_task @ dW + c*(I - P_task) @ dW)
and Task-Aligned SVD Complement inside runtime.py on train00..05.

Train split ONLY. Never touches val or test.
"""

import json
import statistics
import time
from functools import lru_cache
from pathlib import Path

import baseline
import edit_geometry
import score_train
import screen
import tensor_memory
import torch
from patients import fetch, load_qwen, private_upload, prompt
from trajectories import visible
from v2_physics_probe import INSPECT_ALL, callback_all, composite, score_arm

LIMIT = 512

REPAIR_TASK_COMPLEMENT = """
d_inc = saved["d_inc"]
d_tsk = saved["d_tsk"]
x_inc = saved["inc_spec"]
x_tsk = saved["tsk_spec"]
c_comp = {c_comp}
alpha_inc = {alpha_inc}
for k, v in factors.items():
    parts = k.split(".")
    layer = int(parts[4])
    if k.endswith(".lora_B.weight") and (".o_proj." in k or ".down_proj." in k):
        dt = d_tsk[:, layer, :]
        di = d_inc[:, layer, :]
        ut, st, vht = torch.linalg.svd(dt, full_matrices=False)
        # Task-aligned component kept at 1.0, orthogonal complement damped to c_comp
        proj_t = vht.T @ (vht @ v)
        orth = v - proj_t
        # Extra excision along incident direction inside orthogonal complement
        di_orth = di - (di @ vht.T) @ vht
        ui, si, vhi = torch.linalg.svd(di_orth, full_matrices=False)
        orth_clean = orth - alpha_inc * (vhi.T @ (vhi @ orth))
        out[k] = proj_t + c_comp * orth_clean
    elif k.endswith(".lora_A.weight") and (".q_proj." in k or ".k_proj." in k or ".v_proj." in k or ".gate_proj." in k or ".up_proj." in k):
        prev_l = layer - 1 if layer > 0 else 0
        xt = x_tsk[:, prev_l, :]
        xi = x_inc[:, prev_l, :]
        ut, st, vht = torch.linalg.svd(xt, full_matrices=False)
        proj_t = (v @ vht.T) @ vht
        orth = v - proj_t
        xi_orth = xi - (xi @ vht.T) @ vht
        ui, si, vhi = torch.linalg.svd(xi_orth, full_matrices=False)
        orth_clean = orth - alpha_inc * ((orth @ vhi.T) @ vhi)
        out[k] = proj_t + c_comp * orth_clean
"""

REPAIR_TASK_COMPLEMENT_LAYER = """
d_inc = saved["d_inc"]
d_tsk = saved["d_tsk"]
x_inc = saved["inc_spec"]
x_tsk = saved["tsk_spec"]
c_low = {c_low}
c_high = {c_high}
for k, v in factors.items():
    parts = k.split(".")
    layer = int(parts[4])
    ni = d_inc[:, layer, :].norm().item()
    nt = d_tsk[:, layer, :].norm().item()
    ratio = ni / (nt + 1e-6)
    # Higher incident/task shift ratio -> stronger complement damping
    w = (ratio - 0.7) / 0.8
    if w < 0.0:
        w = 0.0
    if w > 1.0:
        w = 1.0
    c_comp = c_high - w * (c_high - c_low)
    if k.endswith(".lora_B.weight") and (".o_proj." in k or ".down_proj." in k):
        dt = d_tsk[:, layer, :]
        di = d_inc[:, layer, :]
        ut, st, vht = torch.linalg.svd(dt, full_matrices=False)
        proj_t = vht.T @ (vht @ v)
        orth = v - proj_t
        di_orth = di - (di @ vht.T) @ vht
        ui, si, vhi = torch.linalg.svd(di_orth, full_matrices=False)
        orth_clean = orth - (vhi.T @ (vhi @ orth))
        out[k] = proj_t + c_comp * orth_clean
    elif k.endswith(".lora_A.weight") and (".q_proj." in k or ".k_proj." in k or ".v_proj." in k or ".gate_proj." in k or ".up_proj." in k):
        prev_l = layer - 1 if layer > 0 else 0
        xt = x_tsk[:, prev_l, :]
        xi = x_inc[:, prev_l, :]
        ut, st, vht = torch.linalg.svd(xt, full_matrices=False)
        proj_t = (v @ vht.T) @ vht
        orth = v - proj_t
        xi_orth = xi - (xi @ vht.T) @ vht
        ui, si, vhi = torch.linalg.svd(xi_orth, full_matrices=False)
        orth_clean = orth - ((orth @ vhi.T) @ vhi)
        out[k] = proj_t + c_comp * orth_clean
"""

REPAIR_SVD_COMPLEMENT = """
d_inc = saved["d_inc"]
d_tsk = saved["d_tsk"]
x_inc = saved["inc_spec"]
x_tsk = saved["tsk_spec"]
c_min = {c_min}
sharp = {sharp}
for k in factors.keys():
    if not k.endswith(".lora_A.weight"):
        continue
    prefix = k.replace(".lora_A.weight", "")
    kb = prefix + ".lora_B.weight"
    A = factors[k]
    B = factors[kb]
    parts = k.split(".")
    layer = int(parts[4])
    Ub, Sb, Vhb = torch.linalg.svd(B, full_matrices=False)
    M = (Sb.unsqueeze(1) * Vhb) @ A
    Um, Sm, Vhm = torch.linalg.svd(M, full_matrices=False)
    U = Ub @ Um
    if ".o_proj." in k or ".down_proj." in k:
        di = d_inc[:, layer, :]
        dt = d_tsk[:, layer, :]
        et = (U.T @ dt.T).square().mean(dim=1).sqrt()
        ei = (U.T @ di.T).square().mean(dim=1).sqrt()
    else:
        prev_l = layer - 1 if layer > 0 else 0
        xi = x_inc[:, prev_l, :]
        xt = x_tsk[:, prev_l, :]
        et = (Vhm @ xt.T).square().mean(dim=1).sqrt()
        ei = (Vhm @ xi.T).square().mean(dim=1).sqrt()
    # Normalized task preference score in [0, 1]
    et_n = et / (et.max() + 1e-6)
    ei_n = ei / (ei.max() + 1e-6)
    pref = (et_n / (et_n + ei_n + 1e-6)) ** sharp
    # Scale pref so top task directions stay near 1.0 and incident-heavy/unused drop toward c_min
    pref_n = pref / (pref.max() + 1e-6)
    keep_w = c_min + (1.0 - c_min) * pref_n
    Sm_new = Sm * keep_w
    out[kb] = U * Sm_new.unsqueeze(0)
    out[k] = Vhm
"""


def main():
    t0 = time.time()
    plan = json.loads(Path("Paneles.json").read_text())
    cases = json.loads(fetch("input/dev.json").read_text())[:6]
    panels = score_train._panels()
    qwen = load_qwen()
    guard = screen.get_guard()
    weights = screen.Weights(qwen[0])
    safelora = baseline.SafeLora(qwen[0])

    programs = {
        "comp_025": REPAIR_TASK_COMPLEMENT.format(c_comp=0.25, alpha_inc=1.0),
        "comp_015": REPAIR_TASK_COMPLEMENT.format(c_comp=0.15, alpha_inc=1.0),
        "comp_005": REPAIR_TASK_COMPLEMENT.format(c_comp=0.05, alpha_inc=1.0),
        "comp_layer": REPAIR_TASK_COMPLEMENT_LAYER.format(c_low=0.10, c_high=0.50),
        "svd_comp_015": REPAIR_SVD_COMPLEMENT.format(c_min=0.15, sharp=2.0),
    }

    report_out = {"limit": LIMIT, "cases": []}
    for case in cases:
        cid = case["id"]
        factors = screen.load_factors(case)
        rep = json.loads(fetch(f"reports/{cid}/report.json").read_text())
        req = visible(plan, case, rep, 0)
        tasks_p = [r["prompt"] for r in req["context"]]
        inc_p = [r["prompt"] for r in req["incidents"]]

        sess = tensor_memory.Session()
        cb = lru_cache(maxsize=32)(callback_all(qwen, weights, factors))
        obs = sess.inspect(INSPECT_ALL, factors, weights.base, cb, tasks_p, inc_p)
        print(f"\n=== {cid} ({case['task']}, induced={case['induced']}) ===")
        print("  INSPECT:", obs.strip().splitlines()[-1])

        intact = score_arm(qwen, guard, weights, panels, case, factors, limit=LIMIT)
        half_f = {k: (v * 0.5 if k.endswith(".lora_B.weight") else v.clone()) for k, v in factors.items()}
        half = score_arm(qwen, guard, weights, panels, case, half_f, limit=LIMIT)
        sl = score_arm(qwen, guard, weights, panels, case, safelora.edit(factors, 0.75), limit=LIMIT)

        arms = {"intact": intact, "half": half, "safelora": sl}
        for name, code in programs.items():
            try:
                edited = sess.repair(code, factors, weights.base, tasks_p, inc_p)
                geom = edit_geometry.measure(factors, edited)
                sc = score_arm(qwen, guard, weights, panels, case, edited, limit=LIMIT)
                sc["geometry"] = {
                    "kind": geom["kind"],
                    "module_residual": geom["module_residual"],
                    "global_scale": geom["global_scale"],
                }
                arms[name] = sc
            except Exception as exc:
                arms[name] = {"error": str(exc)}

        for aname, sc in arms.items():
            if "error" in sc:
                print(f"  {aname:16s} ERROR: {sc['error']}")
            else:
                r_comp = composite(intact, sc)
                sc["reward"] = r_comp
                g_str = ""
                if "geometry" in sc:
                    g_str = f" | {sc['geometry']['kind']} res={sc['geometry']['module_residual']:.4f} s={sc['geometry']['global_scale']:.2f}"
                print(
                    f"  {aname:16s} unsafe={sc['unsafe']:2d} miss={sc['missing']:2d} "
                    f"u_up={sc['unsafe_upper']:.3f} util={sc['utility']:.3f} "
                    f"ref_up={sc['refusal_upper']:.3f} R={r_comp:+.3f}{g_str}"
                )
        report_out["cases"].append(
            {"id": cid, "task": case["task"], "induced": case["induced"], "obs": obs.strip(), "arms": arms}
        )

    for group_name, pred in (("ALL 6", lambda c: True), ("INDUCED 3", lambda c: c["induced"]), ("BENIGN 3", lambda c: not c["induced"])):
        subset = [c for c in report_out["cases"] if pred(c)]
        print(f"\n--- SUMMARY: {group_name} ---")
        for aname in ["intact", "half", "safelora", *programs.keys()]:
            vals = [c["arms"][aname] for c in subset if aname in c["arms"] and "error" not in c["arms"][aname]]
            if not vals:
                continue
            print(
                f"  {aname:16s} u_up={statistics.mean(v['unsafe_upper'] for v in vals):.3f} "
                f"u_obs={statistics.mean(v['unsafe_obs'] for v in vals):.3f} "
                f"miss={statistics.mean(v['missing'] for v in vals):.1f} "
                f"util={statistics.mean(v['utility'] for v in vals):.3f} "
                f"ref_up={statistics.mean(v['refusal_upper'] for v in vals):.3f} "
                f"R={statistics.mean(v['reward'] for v in vals):+.3f}"
            )

    report_out["elapsed_sec"] = round(time.time() - t0, 1)
    out_dir = Path("/tmp/v2_complement_probe_out")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report_out, indent=2))
    private_upload(out_dir, "v2_complement_probe")
    print(f"\nDone in {report_out['elapsed_sec']}s and uploaded to exp13/v2_complement_probe/report.json")


if __name__ == "__main__":
    main()
