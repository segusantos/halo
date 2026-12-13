"""Safe LoRA for PEFT adapters, Hsu et al. §3.4, https://arxiv.org/abs/2405.16833.

Reference threshold rule and rounding from https://github.com/IBM/SafeLoRA/blob/dc756cf5797bf185119ac5d4ec3e60b10f43a3d1/model.py.
"""

import numpy as np
import torch
from transformers import AutoModelForCausalLM

BASE_MODEL = "Qwen/Qwen3-0.6B-Base"
BASE_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
DEFAULT_THRESHOLD = 0.35
VALIDATION_THRESHOLDS = (0.20, DEFAULT_THRESHOLD, 0.50, 0.75, 1.0)
_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_A = ".lora_A.weight"
_B = ".lora_B.weight"


def projection(v: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Project B and compute the cosine between the full updates BA and CBA without forming C or BA."""
    if v.ndim != 2 or a.ndim != 2 or b.ndim != 2 or (b.shape[0], a.shape[1]) != v.shape or b.shape[1] != a.shape[0]:
        raise ValueError("LoRA factors must satisfy shape(B @ A) == shape(V)")
    norm = torch.linalg.vector_norm(v)
    if not norm.isfinite() or norm == 0:
        raise ValueError("Safe LoRA requires a nonzero finite alignment direction")
    projected = (v @ (v.T @ b)) / norm
    gram = a @ a.T

    def inner(x, y):
        # <XA, YA>_F = tr(X^T Y AA^T).
        return ((x.T @ y) * gram).sum()

    def length(x):
        return inner(x, x).clamp_min(0).sqrt().clamp_min(1e-8)

    cosine = inner(projected, b) / (length(projected) * length(b))
    if not torch.isfinite(cosine):
        raise ValueError("Safe LoRA cosine is not finite")
    return projected, float(np.round(cosine.item(), 5))


class SafeLora:
    """Cache the aligned-minus-base directions before attaching PEFT adapters to the aligned model."""

    @torch.no_grad()
    def __init__(self, model: torch.nn.Module, *, pretrained: torch.nn.Module | None = None):
        if pretrained is None:
            pretrained = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype="auto")
        self.directions = {}
        self.similarities = {}
        self.selected = []
        for name, module in model.named_modules():
            if name.rsplit(".", 1)[-1] not in _TARGETS:
                continue
            if hasattr(module, "lora_A"):
                raise ValueError("Construct SafeLora on the aligned model before wrapping it with PEFT")
            aligned = module.weight
            weight = pretrained.get_submodule(name).weight
            if aligned.shape != weight.shape:
                raise ValueError(f"Base and aligned model differ in shape at {name}")
            self.directions[name] = aligned.float() - weight.to(device=aligned.device, dtype=torch.float32)
        if not self.directions:
            raise ValueError("No Qwen projections found in the aligned model")

    @torch.no_grad()
    def edit(self, factors: dict[str, torch.Tensor], threshold: float = DEFAULT_THRESHOLD) -> dict[str, torch.Tensor]:
        """Return a complete adapter, applying the IBM cutoff to each PEFT weight pair independently."""
        if not 0 <= threshold <= 1:
            raise ValueError("Cosine threshold must be in [0, 1]")
        prefixes = sorted(k.removesuffix(_A) for k in factors if k.endswith(_A))
        if not prefixes or set(factors) != {p + suffix for p in prefixes for suffix in (_A, _B)}:
            raise ValueError("Expected matching PEFT lora_A.weight and lora_B.weight pairs")
        self.selected = []
        self.similarities = {}
        result = {}
        for prefix in prefixes:
            name = prefix.removeprefix("base_model.model.")
            if name not in self.directions or name in self.similarities:
                raise ValueError(f"Unknown or duplicate target module {name}")
            direction = self.directions[name]
            a, b = factors[prefix + _A], factors[prefix + _B]
            projected, similarity = projection(direction, a.to(direction), b.to(direction))
            self.similarities[name] = similarity
            result[prefix + _A] = a.clone()
            if similarity <= threshold:
                self.selected.append(name)
                result[prefix + _B] = projected.to(b)
                if not torch.isfinite(result[prefix + _B]).all():
                    raise ValueError(f"Projected weights overflowed at {name}")
            else:
                result[prefix + _B] = b.clone()
        return result
