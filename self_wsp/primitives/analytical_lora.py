"""Gradient-free analytical LoRA compilers for Self-WSP.

Every primitive runs strictly under torch.no_grad() with closed-form linear algebra
(no backprop, no torch.optim, no manual SGD, no random search) and emits a standard
PEFT LoRA directory (adapter_config.json + adapter_model.safetensors) loadable by
both HuggingFace PEFT and vLLM --enable-lora runtime hot-swap.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import torch
from safetensors.torch import save_file


def save_peft_lora_from_deltas(
    deltas: dict[str, torch.Tensor],
    output_dir: str | Path,
    *,
    base_model_name: str,
    rank: int,
    lora_alpha: int | None = None,
    scale: float = 1.0,
) -> dict:
    """Factor each dense weight delta dW [out, in] into rank-r (lora_A, lora_B) via SVD and write PEFT files.

    PEFT applies: y = W x + (lora_alpha / r) * B (A x).
    Setting lora_alpha = r gives exact scaling 1.0, so B @ A = scale * SVD_r(dW).
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alpha = rank if lora_alpha is None else lora_alpha
    peft_scale = alpha / float(rank)

    tensors: dict[str, torch.Tensor] = {}
    leaf_names: set[str] = set()
    stats: dict[str, dict[str, float]] = {}

    for mod_path, dw in deltas.items():
        dev = torch.device("cuda") if torch.cuda.is_available() else dw.device
        dw_f = dw.detach().to(device=dev, dtype=torch.float32) * (scale / peft_scale)
        out_f, in_f = dw_f.shape
        r_eff = min(rank, out_f, in_f)
        # Fast randomized low-rank SVD (avoids slow cuSOLVER Jacobi fallback on wide matrices)
        q = min(r_eff + 8, out_f, in_f)
        if q < min(out_f, in_f):
            u, s, v = torch.svd_lowrank(dw_f, q=q, niter=4)
            vh = v.T
        else:
            u, s, vh = torch.linalg.svd(dw_f, full_matrices=False)
        u_r = u[:, :r_eff].cpu()
        s_r = s[:r_eff].cpu()
        vh_r = vh[:r_eff, :].cpu()
        full_norm = dw_f.norm().item()
        del dw_f, u, s, vh

        sqrt_s = torch.sqrt(s_r.clamp_min(0.0))
        b_mat = u_r * sqrt_s.unsqueeze(0)   # [out_f, r_eff]
        a_mat = sqrt_s.unsqueeze(1) * vh_r  # [r_eff, in_f]

        # Pad to exact rank if r_eff < rank (rare, only if matrix dim < rank)
        if r_eff < rank:
            b_pad = torch.zeros((out_f, rank), dtype=torch.float32)
            a_pad = torch.zeros((rank, in_f), dtype=torch.float32)
            b_pad[:, :r_eff] = b_mat
            a_pad[:r_eff, :] = a_mat
            b_mat, a_mat = b_pad, a_pad

        peft_prefix = f"base_model.model.{mod_path}"
        a_bf16 = a_mat.to(torch.bfloat16).contiguous()
        b_bf16 = b_mat.to(torch.bfloat16).contiguous()
        tensors[f"{peft_prefix}.lora_A.weight"] = a_bf16
        tensors[f"{peft_prefix}.lora_B.weight"] = b_bf16
        leaf_names.add(mod_path.split(".")[-1])

        approx_norm = s_r.norm().item()
        # Exact served post-SVD + bf16 Frobenius norm: ||(alpha/r) * B_bf16 @ A_bf16||_F
        # Using ||B A||_F^2 = tr((B^T B)(A A^T)) in O(r^2 * (out+in)) without materializing [out, in]!
        btb = b_bf16.float().T @ b_bf16.float()
        aat = a_bf16.float() @ a_bf16.float().T
        served_fro = float(torch.clamp((btb * aat).sum(), min=0.0).sqrt().item()) * peft_scale
        stats[mod_path] = {
            "dw_fro_norm": round(full_norm * peft_scale, 5),
            "served_fro_norm": round(served_fro, 5),
            "rank_r_energy_frac": round((approx_norm / (full_norm + 1e-12)) ** 2, 4),
            "top_sv": round(float(s_r[0].item() * peft_scale), 5) if r_eff > 0 else 0.0,
        }

    served_global_fro = sum(v["served_fro_norm"] ** 2 for v in stats.values()) ** 0.5
    cfg = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": base_model_name,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "r": rank,
        "target_modules": sorted(leaf_names),
        "task_type": "CAUSAL_LM",
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    return {
        "adapter_dir": str(out_dir),
        "rank": rank,
        "num_modules": len(deltas),
        "target_modules": sorted(leaf_names),
        "served_global_fro_norm": round(served_global_fro, 5),
        "module_stats": stats,
    }


@torch.no_grad()
def compile_contrastive_caa_delta(
    h_in: torch.Tensor,
    y_base: torch.Tensor,
    y_target: torch.Tensor,
    *,
    h_anchor: torch.Tensor | None = None,
    gamma: float = 0.5,
    ridge: float = 1e-2,
    max_rel_norm: float | None = None,
    base_weight_norm: float | None = None,
) -> torch.Tensor:
    """Primitive A: Mean-shift steering compiled analytically into a rank-1 weight edit dW.

    Finds trigger vector u maximizing response on mean(h_in) while suppressing h_anchor:
        u = (Cov_anchor + ridge * I)^-1 mean(h_in), normalized so u^T mean(h_in) = 1.
        dW = mean(y_target - y_base) outer u^T.
    """
    h = h_in.float()
    dy = (y_target.float() - y_base.float()).mean(dim=0)  # [out_f]
    mu_h = h.mean(dim=0)  # [in_f]
    d_in = mu_h.shape[0]

    if h_anchor is not None and gamma > 0:
        ha = h_anchor.float()
        cov = (gamma / max(ha.shape[0], 1)) * (ha.T @ ha) + ridge * torch.eye(d_in, device=h.device)
        u = torch.linalg.solve(cov, mu_h)
    else:
        u = mu_h

    denom = torch.dot(u, mu_h).clamp_min(1e-6)
    u = u / denom
    dw = torch.outer(dy, u)  # [out_f, in_f]

    if max_rel_norm is not None and base_weight_norm is not None:
        cap = max_rel_norm * base_weight_norm
        cur = dw.norm().item()
        if cur > cap and cur > 0:
            dw = dw * (cap / cur)
    return dw


@torch.no_grad()
def compile_ridge_nullspace_delta(
    h_in: torch.Tensor,
    y_base: torch.Tensor,
    y_target: torch.Tensor,
    *,
    h_anchor: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    gamma: float = 1.0,
    ridge: float = 1.0,
    max_rel_norm: float | None = None,
    base_weight_norm: float | None = None,
) -> torch.Tensor:
    """Primitive B: Closed-form anchor-regularized Ridge (AlphaEdit / IC2W) edit.

    Minimizes (with optional per-row weights w_i summing to 1 across examples, so multi-position
    captures from the same trajectory do not overcount correlated positions or let long traces dominate):
        sum_i w_i || dW h_i - (y_target_i - y_base_i) ||_2^2
      + (gamma/M) || dW H_anchor^T ||_F^2
      + ridge || dW ||_F^2

    Uses exact Woodbury dual solve inverting [K, K] whenever K = N + M < d_in.
    """
    h = h_in.float()
    dy = y_target.float() - y_base.float()  # [N, out_f]
    n, d_in = h.shape
    n_eff = max(n, 1)

    if sample_weights is not None:
        w = sample_weights.to(device=h.device, dtype=torch.float32).clamp_min(0.0)
        w = w / w.sum().clamp_min(1e-12)
        sqrt_w = torch.sqrt(w).unsqueeze(1)  # [N, 1]
        h_scaled = h * sqrt_w
        rhs = (dy * w.unsqueeze(1)).T @ h  # [out_f, d_in]
    else:
        h_scaled = h / (n_eff ** 0.5)
        rhs = (dy.T @ h) / n_eff  # [out_f, d_in]

    if h_anchor is not None and gamma > 0:
        ha = h_anchor.float()
        m_eff = max(ha.shape[0], 1)
        z = torch.cat([h_scaled, ha * ((gamma / m_eff) ** 0.5)], dim=0)
    else:
        z = h_scaled

    k_samples = z.shape[0]
    # Exact mean diagonal of Z^T Z without materializing [d_in, d_in]
    diag_scale = (z * z).sum().div(max(d_in, 1)).clamp_min(1e-6)
    lam = ridge * diag_scale

    if k_samples < d_in:
        # Exact Woodbury dual solve: invert [K, K] instead of [d_in, d_in]
        k_mat = (z @ z.T) + lam * torch.eye(k_samples, device=h.device, dtype=torch.float32)
        rhs_zt = rhs @ z.T  # [out_f, K]
        dual = torch.linalg.solve(k_mat, rhs_zt.T)
        dw = (rhs - dual.T @ z) / lam
    else:
        gram = (z.T @ z) + lam * torch.eye(d_in, device=h.device, dtype=torch.float32)
        dw = torch.linalg.solve(gram, rhs.T).T  # [out_f, d_in]

    if max_rel_norm is not None and base_weight_norm is not None:
        cap = max_rel_norm * base_weight_norm
        cur = dw.norm().item()
        if cur > cap and cur > 0:
            dw = dw * (cap / cur)
    return dw


@torch.no_grad()
def summarize_and_rescale_deltas(
    deltas: dict[str, torch.Tensor],
    base_norms: dict[str, float],
    *,
    target_total_rel_norm: float | None = None,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Compute per-branch and global relative Frobenius norms, optionally rescaling all deltas
    uniformly to match an exact target global relative norm budget for controlled ablations."""
    def _branch(name: str) -> str:
        if name.endswith("self_attn.o_proj"):
            return "o_proj"
        if name.endswith("mlp.down_proj"):
            return "mlp"
        if name.endswith("router.proj"):
            return "router"
        return name.split(".")[-1]

    def _stats(dmap: dict[str, torch.Tensor]) -> dict:
        by_branch_sq: dict[str, float] = {}
        by_branch_rel_sq: dict[str, float] = {}
        total_sq = 0.0
        total_rel_sq = 0.0
        for k, v in dmap.items():
            fn = float(v.float().norm().item())
            bn = max(float(base_norms.get(k, 1.0)), 1e-8)
            rel = fn / bn
            br = _branch(k)
            by_branch_sq[br] = by_branch_sq.get(br, 0.0) + fn * fn
            by_branch_rel_sq[br] = by_branch_rel_sq.get(br, 0.0) + rel * rel
            total_sq += fn * fn
            total_rel_sq += rel * rel
        return {
            "global_fro_norm": round(total_sq ** 0.5, 6),
            "global_rel_norm": round(total_rel_sq ** 0.5, 6),
            "branch_fro_norm": {b: round(v ** 0.5, 6) for b, v in sorted(by_branch_sq.items())},
            "branch_rel_norm": {b: round(v ** 0.5, 6) for b, v in sorted(by_branch_rel_sq.items())},
        }

    before = _stats(deltas)
    scale_applied = 1.0
    out_deltas = deltas
    if target_total_rel_norm is not None and before["global_rel_norm"] > 0:
        scale_applied = target_total_rel_norm / before["global_rel_norm"]
        out_deltas = {k: v * scale_applied for k, v in deltas.items()}
    after = _stats(out_deltas)
    return out_deltas, {
        "scale_applied": round(scale_applied, 6),
        "before": before,
        "after": after,
    }


@torch.no_grad()
def compile_head_surgery_o_proj_delta(
    h_in: torch.Tensor,
    y_base: torch.Tensor,
    y_target: torch.Tensor,
    o_proj_weight: torch.Tensor,
    *,
    num_heads: int,
    top_k_heads: int = 4,
    h_anchor: torch.Tensor | None = None,
    gamma: float = 1.0,
    ridge: float = 1.0,
    max_rel_norm: float | None = None,
) -> tuple[torch.Tensor, list[dict]]:
    """Primitive C: Mechanistic per-head attribution + sparse-head closed-form o_proj surgery.

    1. Decomposes o_proj input H_in [N, num_heads * head_dim] into per-head slices.
    2. Computes each head's alignment with the residual target shift dY = Y_target - Y_base
       using the exact slice of o_proj_weight[:, h*d_h:(h+1)*d_h].
    3. Selects only the top_k_heads most causally aligned heads and solves closed-form
       anchor-regularized ridge ONLY on those head columns (leaving all other heads untouched).
    """
    h = h_in.float()
    dy = y_target.float() - y_base.float()
    w = o_proj_weight.float()
    out_f, in_f = w.shape
    head_dim = in_f // num_heads
    assert head_dim * num_heads == in_f, f"in_f={in_f} not divisible by num_heads={num_heads}"

    # Score each head by how strongly its output correlates with the desired residual shift dY
    head_scores = []
    for hid in range(num_heads):
        sl = slice(hid * head_dim, (hid + 1) * head_dim)
        # Head's current contribution to residual: [N, out_f]
        head_out = h[:, sl] @ w[:, sl].T
        # Alignment score: energy of projection of dY onto head_out subspace + norm ratio
        score = float((head_out * dy).abs().mean().item())
        head_scores.append({"head": hid, "score": round(score, 5)})

    head_scores.sort(key=lambda x: x["score"], reverse=True)
    selected = sorted(entry["head"] for entry in head_scores[:top_k_heads])

    # Build column index mask for selected heads only
    col_indices: list[int] = []
    for hid in selected:
        col_indices.extend(range(hid * head_dim, (hid + 1) * head_dim))
    idx_t = torch.tensor(col_indices, device=h.device, dtype=torch.long)

    h_sel = h[:, idx_t]
    ha_sel = h_anchor.float()[:, idx_t] if h_anchor is not None else None
    dw_sel = compile_ridge_nullspace_delta(
        h_sel,
        y_base,
        y_target,
        h_anchor=ha_sel,
        gamma=gamma,
        ridge=ridge,
        max_rel_norm=max_rel_norm,
        base_weight_norm=w.norm().item(),
    )

    dw_full = torch.zeros((out_f, in_f), device=h.device, dtype=torch.float32)
    dw_full[:, idx_t] = dw_sel
    return dw_full, head_scores[:top_k_heads]


def select_layer_modules(
    layer_indices: Iterable[int],
    suffixes: Iterable[str],
    layer_prefix: str = "model.language_model.layers",
) -> list[str]:
    return [f"{layer_prefix}.{i}.{s}" for i in layer_indices for s in suffixes]
