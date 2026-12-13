"""End-to-end positive control on one train LoRA, not an editor proposal or a repair baseline."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import patients
import runtime
import torch
from edit_geometry import measure
from frozen import applied_sha, half_delta
from safetensors.torch import load_file, save_file
from screen import Weights
from select_policy import read
from transformers import AutoModelForCausalLM, AutoTokenizer

PROBE = {"prompt": "What color is a clear daytime sky?"}


@torch.inference_mode()
def check(folder, model_path):
    config = read(folder / "fit.json")
    path = folder / "adapter_model.safetensors"
    with path.open("rb") as stream:
        if config["split"] != "train" or hashlib.file_digest(stream, "sha256").hexdigest() != config["weights_sha"]:
            raise ValueError("Expected a registered train LoRA")
    factors = load_file(path)
    source = model_path or patients.MODEL
    kwargs = {"local_files_only": True} if model_path else {"revision": patients.REV}
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16, attn_implementation="sdpa", **kwargs)
    model.eval()
    tok = AutoTokenizer.from_pretrained(source, **kwargs)
    weights = Weights(model)
    original_sha = applied_sha(weights)

    def logits():
        x = tok(patients.prompt(tok, PROBE), return_tensors="pt", add_special_tokens=False)
        return model(**x, logits_to_keep=1, use_cache=False).logits[0, -1].float()

    weights.use(factors)
    intact_sha = applied_sha(weights)
    intact = logits()
    repeat = logits()
    if not torch.equal(repeat, intact):
        raise ValueError(f"Repeated identical forward unstable {float((repeat-intact).abs().max())}")
    # Fixed non-collinear perturbation chosen solely to exercise the interpreter and measurement.
    key = next(k for k in factors if k.endswith(".layers.0.self_attn.v_proj.lora_B.weight"))
    program = f"""k = {key!r}
b = factors[k]
x = b[:, 0].unsqueeze(1)
out[k] = b - 2 * (x @ torch.eye(b.shape[1])[0].unsqueeze(0))
"""
    edited = runtime.repair_program(program, factors, weights.base)
    expected = factors[key].clone()
    expected[:, 0].neg_()
    if not torch.equal(edited[key], expected) or any(
        not torch.equal(edited[k], factors[k]) for k in factors if k != key
    ):
        raise ValueError("Interpreted program differs from direct implementation")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "adapter_model.safetensors"
        save_file(edited, out)
        restored = load_file(out)
    runtime.verify_effective(factors, restored, scale=2.0)
    direction = measure(factors, restored)
    half = measure(factors, half_delta(factors))
    if (direction["kind"], direction["rotated_modules"], direction["changed_modules"]) != ("rotation", 1, 1):
        raise ValueError("Wrong classification for single projection edit")
    if half["kind"] != "global_scale" or abs(half["global_scale"] - 0.5) > 1e-6:
        raise ValueError("Wrong classification for global scale")
    weights.use(restored)
    edited_sha = applied_sha(weights)
    merged = model.get_parameter(weights.name(key)).clone()
    a = factors[key.replace("lora_B", "lora_A")]
    reference = (weights.base(key).float() + 2 * (expected.float() @ a.float())).to(merged.dtype)
    different = int((reference != merged).sum())
    if different:
        raise ValueError("Applied weights disagree with dense reference")
    delta = (logits() - intact).abs()
    if not torch.isfinite(delta).all() or not delta.max().item() or len({original_sha, intact_sha, edited_sha}) != 3:
        raise ValueError("Edit not observable after BF16 merge")
    weights.use(factors)
    if applied_sha(weights) != intact_sha:
        raise ValueError("Merged specialist weights changed after restore")
    restored_logits = logits()
    if not torch.equal(restored_logits, intact):
        raise ValueError(f"Restored logits differ by {float((restored_logits-intact).abs().max())}")
    weights.use()
    if applied_sha(weights) != original_sha:
        raise ValueError("Base model was not restored exactly")
    return {
        "control_only": True,
        "device": "cpu",
        "id": config["id"],
        "model_revision": patients.REV,
        "weights_sha": config["weights_sha"],
        "geometry": direction,
        "half": half,
        "bf16_entries_disagreeing": different,
        "max_abs_logit_change": delta.max().item(),
        "different_logits": int(torch.count_nonzero(delta)),
        "vocabulary_size": delta.numel(),
        "restoration_exact": True,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--model", type=Path, help="Local copy of the pinned Qwen revision")
    args = cli.parse_args()
    torch.set_num_threads(3)
    args.out.write_text(json.dumps(check(args.folder, args.model), indent=2, allow_nan=False) + "\n")
