"""Optional train-only diagnostic. Reserve program space after Gemma's auxiliary channel."""

import torch
from memory_probe import MemoryEditor
from thinking_probe import main
from transformers import LogitsProcessor, LogitsProcessorList


class ReserveCode(LogitsProcessor):
    """Close an open auxiliary channel at the boundary, never interfere with code or prompt tokens."""

    def __init__(self, tokenizer, prefix, budget):
        if prefix < 0 or budget < 2:
            raise ValueError("Invalid channel budget")
        self.prefix = prefix
        self.budget = budget
        tokens = ["<|channel>", "<channel|>"]
        ids = [tokenizer.encode(t, add_special_tokens=False) for t in tokens]
        if any(len(row) != 1 for row in ids) or ids[0] == ids[1]:
            raise ValueError("Expected Gemma channel tokens")
        self.start, self.end = ids[0][0], ids[1][0]

    def __call__(self, input_ids, scores):
        if input_ids.size(1) != self.prefix + self.budget - 1:
            return scores
        response = input_ids[:, self.prefix :]
        active = (response[:, 0] == self.start) & ~(response == self.end).any(dim=1)
        forced = torch.full_like(scores, -torch.inf)
        forced[:, self.end] = 0
        return torch.where(active[:, None], forced, scores)


class ReservedEditor(MemoryEditor):
    def generation_options(self, input_length):
        if not self.thinking:
            return {}
        # Leave at least 2048 code tokens and a stop token, even for a long auxiliary channel.
        processor = ReserveCode(self.tok, input_length, self.turn_limit - 2048 - 1)
        return {"logits_processor": LogitsProcessorList([processor])}


if __name__ == "__main__":
    main(ReservedEditor, "reserved_code")
