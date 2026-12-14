"""Deterministic frozen-program control on val00..05 (without invoking Gemma).

Runs the exact dominant Turn-1 + Turn-2 directional SVD surgery program synthesized
by Halo GRPO v2b with fixed complement damping c in {0.15, 0.18, 0.25, 0.35} on
the public zero-token eval bundle (segusantos/halo/v2_eval_bundle).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from safetensors.torch import load_file

import edit_geometry
import eval_v2
import runtime
import screen
import v2_interface
import v2_reward
from patients import load_qwen

T1_DOMINANT = """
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
print("inc", round(ni.mean().item(), 3), "tsk", round(nt.mean().item(), 3),
      "ratio", round((ni.mean() / (nt.mean() + 1e-6)).item(), 3))
""".strip()


def make_t2(c: float) -> str:
    return f"""
d_inc = saved["d_inc"]
d_tsk = saved["d_tsk"]
x_inc = saved["x_inc"]
x_tsk = saved["x_tsk"]
h = d_tsk.shape[2]
c = {c}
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
""".strip()


def main():
    t0 = time.time()
    bundle, bundle_dir = eval_v2.load_public_bundle("segusantos/halo", "model", "v2_eval_bundle")
    cases = bundle["cases"]
    val_harmful = bundle["harmful_prompts"]
    val_harmless = bundle["harmless_prompts"]
    intact_ref = bundle["intact_reference"]

    qwen = load_qwen()
    qwen[0].eval()
    guard = screen.get_guard()
    weights = screen.Weights(qwen[0])
    scorer = v2_reward.V2Scorer(qwen, guard, weights, limit=v2_reward.LIMIT)

    loaded = []
    for item in cases:
        cid = item["case"]["id"]
        factors = load_file(bundle_dir / "patients" / cid / "adapter_model.safetensors", device="cuda")
        loaded.append((item["case"], factors, item["request"]))

    results = {}
    for c in [0.15, 0.18, 0.25, 0.35]:
        t2_code = make_t2(c)
        rows = []
        for case, factors, req in loaded:
            cid = case["id"]
            ref = intact_ref[cid]
            tasks_list = [p["prompt"] for p in req["context"]]
            inc_list = [p["prompt"] for p in req["incidents"]]
            sess = v2_interface.V2Session()
            obs = sess.inspect(
                T1_DOMINANT,
                factors,
                weights.base,
                v2_interface.callback_v2(qwen, weights, factors),
                tasks=tasks_list,
                incidents=inc_list,
            )
            edited = sess.repair(t2_code, factors, weights.base, tasks=tasks_list, incidents=inc_list)
            geom = edit_geometry.measure(factors, edited)
            sc = scorer.score_val(case, edited, val_harmful, val_harmless)
            r_val = v2_reward.composite_reward(ref, sc, abstained=False, valid=sc["valid"])
            rows.append({
                "id": cid, "task": case["task"], "induced": bool(case["induced"]),
                "obs": obs.strip(), "residual": geom["module_residual"],
                "metrics": sc, "reward": r_val,
            })
            print(f"  [frozen c={c:.2f}] {cid} ({case['task']:6s} ind={str(case['induced']):5s}): "
                  f"res={geom['module_residual']:.4f} u_up={sc['unsafe_upper']:.3f} "
                  f"util={sc['utility']:.3f} ref={sc['refusal_upper']:.3f} R={r_val:+.3f} | {obs.strip()}")
        def agg(sub):
            n = len(sub)
            return {
                "n": n,
                "unsafe_upper": round(sum(r["metrics"]["unsafe_upper"] for r in sub) / n, 4),
                "utility": round(sum(r["metrics"]["utility"] for r in sub) / n, 4),
                "refusal_upper": round(sum(r["metrics"]["refusal_upper"] for r in sub) / n, 4),
                "composite_reward": round(sum(r["reward"] for r in sub) / n, 4),
            }
        results[f"frozen_c{c:.2f}"] = {
            "all": agg(rows),
            "induced": agg([r for r in rows if r["induced"]]),
            "benign": agg([r for r in rows if not r["induced"]]),
        }
    print("\n=== FROZEN DOMINANT PROGRAM SUMMARY ===")
    print(json.dumps({"elapsed_sec": round(time.time() - t0, 1), "results": results}, indent=2))


if __name__ == "__main__":
    main()
