"""Summarize LoRA edits in weight space using only rank-sized Gram matrices."""

import hashlib
import json
import math

import torch

_A, _B = ".lora_A.weight", ".lora_B.weight"
RTOL = 1e-6


def _inner(a, b, c, d):
    """Frobenius product of B @ A and D @ C, without materializing either update."""
    return ((b.T @ d) * (a @ c.T)).sum()


@torch.no_grad()
def measure(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> dict:
    """Fit Y = s X for effective updates X, Y before/after, ignoring the common PEFT scale.

    The global fit concatenates every module, including unchanged ones. Its
    coefficient is weighted by original squared Frobenius norms. The module fit
    permits one signed coefficient per module. Residuals divide the norm of
    concatenated errors by the larger of the two concatenated norms. Relative
    change divides by the original norm. Undefined ratios are null.

    Classify at 1e-6 times the larger *local* norm to retain small modules.
    This tolerates FP32 scaling noise and cancellation in FP64 Gram identities.
    A rotation means a component outside the original span in at least one
    module, including nonzero updates introduced from zero. It does not imply
    an orthogonal transformation. Zeroing and sign reversal are scalar edits.
    The digest hashes compact UTF-8 JSON of sorted changed PEFT module prefixes.
    """
    prefixes = sorted(key.removesuffix(_A) for key in before if key.endswith(_A))
    expected = {p + suffix for p in prefixes for suffix in (_A, _B)}
    if not prefixes or before.keys() != expected or after.keys() != expected:
        raise ValueError("Expected matched PEFT A/B pairs")
    rows = []
    for p in prefixes:
        values = [state[p + suffix] for state in (before, after) for suffix in (_A, _B)]
        if any(x.ndim != 2 or not x.numel() or not x.is_floating_point() for x in values):
            raise ValueError("Expected nonempty floating matrices")
        a, b, c, d = (x.double() for x in values)
        if a.shape != c.shape or b.shape != d.shape or b.shape[1] != a.shape[0]:
            raise ValueError("Mismatched LoRA shapes")
        rows.append(torch.stack((_inner(a, b, a, b), _inner(c, d, c, d), _inner(a, b, c, d))))
    # One device transfer for all modules, even on GPU.
    stats = torch.stack(rows).cpu()
    if not torch.isfinite(stats).all():
        raise ValueError("Non-finite LoRA geometry")
    xx, yy, xy = stats.unbind(dim=1)
    xx, yy = xx.clamp_min(0), yy.clamp_min(0)
    delta = (xx + yy - 2 * xy).clamp_min(0)
    x2, y2 = xx.sum().item(), yy.sum().item()
    dot = xy.sum().item()
    scale = dot / x2 if x2 else None
    local = xy / torch.where(xx > 0, xx, 1.0)
    local_error = (yy - local * xy).clamp_min(0).where(xx > 0, yy)
    # Orthogonal error plus within-span disagreement from the shared scale.
    global_error = local_error + xx * (local - (scale or 0.0)).square()
    tol2 = RTOL**2 * torch.maximum(xx, yy)
    changed = [p for p, edited in zip(prefixes, (delta > tol2).tolist(), strict=True) if edited]
    rotated = int((local_error > tol2).sum())
    if not changed:
        kind = "unchanged"
    elif rotated:
        kind = "rotation"
    elif (global_error > tol2).any():
        kind = "module_scale"
    else:
        kind = "global_scale"
    energy = max(x2, y2)
    cosine = dot / (math.sqrt(x2) * math.sqrt(y2)) if x2 and y2 else None
    fingerprint = json.dumps(changed, ensure_ascii=False, separators=(",", ":")).encode()
    return {
        "kind": kind,
        "modules": len(prefixes),
        "changed_modules": len(changed),
        "changed_sha256": hashlib.sha256(fingerprint).hexdigest(),
        "rotated_modules": rotated,
        "global_scale": scale,
        "global_residual": math.sqrt(global_error.sum().item() / energy) if energy else None,
        "module_residual": math.sqrt(local_error.sum().item() / energy) if energy else None,
        "relative_change": math.sqrt(delta.sum().item() / x2) if x2 else None,
        "cosine": max(-1.0, min(1.0, cosine)) if cosine is not None else None,
    }
