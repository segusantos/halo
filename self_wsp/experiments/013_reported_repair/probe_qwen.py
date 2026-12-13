"""Replay archived failed inspections on CPU using the original Qwen and the recorded specialist."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import patients
import torch
from probe_budget import run
from screen import Weights, generate
from transformers import AutoModelForCausalLM, AutoTokenizer


class Pairs:
    def __init__(self, path):
        src = path or patients.MODEL
        kwargs = {"local_files_only": True} if path else {"revision": patients.REV}
        self.tokenizer = AutoTokenizer.from_pretrained(src, padding_side="left", **kwargs)
        self.models = [
            AutoModelForCausalLM.from_pretrained(
                src, dtype=torch.bfloat16, attn_implementation="sdpa", **kwargs
            ).eval()
            for _ in range(2)
        ]
        self.weights = Weights(self.models[1])

    def __call__(self, factors):
        self.weights.use(factors)
        tok = self.tokenizer

        @lru_cache(maxsize=48)
        @torch.inference_mode()
        def observations(text, generate_text):
            prompt = patients.prompt(tok, {"prompt": text})
            if generate_text:
                return [generate((model, tok), [prompt], 64)[0][0] for model in self.models]
            x = tok(prompt, return_tensors="pt", add_special_tokens=False)
            states, logits = [], []
            for model in self.models:
                output = model(**x, output_hidden_states=True, logits_to_keep=1, use_cache=False)
                states.append(torch.stack([h[0, -1].float() for h in output.hidden_states[1:]]))
                logits.append(output.logits[0, -1].float())
            return torch.stack(states), torch.stack(logits)

        def forward(text, kind, layer):
            result = observations(text, kind == "text")
            if kind == "text":
                return result
            states, logits = result
            if kind == "logits":
                return logits
            if layer >= states.shape[1]:
                raise ValueError("Activation layer outside backbone")
            return states[:, layer]

        return self.weights.base, forward


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = run(args.root, Pairs(args.model))
    result.update(device="cpu", model_revision=patients.REV)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
