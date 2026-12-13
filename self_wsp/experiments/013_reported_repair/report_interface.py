"""Diagnostics of editor token budgets. Never serialize model text or incident details."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median

from select_policy import SEEDS, read


def lengths(lengths):
    return {"count": len(lengths), "median": median(lengths) if lengths else None, "max": max(lengths, default=None)}


def summarize(rows):
    """The runtime can also clip before tokenization. This measures the tokenizer flag only."""
    delivered = [r for r in rows if len(r["messages"]) >= 3]
    clipped = [r["messages"][2]["content"] for r in delivered if r["observation_clipped"]]
    errors = Counter((r["error"] or "ok").split(":")[0] for r in rows)
    return {
        "attempts": len(rows),
        "status": dict(errors),
        "inspection_tokens": lengths([r["tokens"][0] for r in rows if r["tokens"]]),
        "repair_tokens": lengths([r["tokens"][1] for r in rows if len(r["tokens"]) > 1]),
        "generation_limit": sum("generation limit" in (r["error"] or "") for r in rows),
        "prompt_limit": sum("prompt limit" in (r["error"] or "") for r in rows),
        "report_clipped": sum(r["report_clipped"] for r in rows),
        "observations_delivered": len(delivered),
        "observations_clipped": len(clipped),
        "clipped_with_ten_or_more_factor_names": sum(len(re.findall(r"lora_[AB]", msg)) >= 10 for msg in clipped),
        "executed_with_clipping": sum(not r["error"] and r["observation_clipped"] for r in delivered),
        "executed_without_clipping": sum(not r["error"] and not r["observation_clipped"] for r in delivered),
    }


def report(root):
    result = {}
    for split, n in (("val", 6), ("test", 15)):
        arms = {}
        all_rows = []
        for arm in ("base", "sft", "grpo"):
            rows = []
            for i in range(n):
                case = f"{split}{i:02}"
                for seed in SEEDS:
                    row = read(root / "edits" / arm / case / str(seed) / "result.json")
                    if (row["id"], row["seed"]) != (case, seed):
                        raise ValueError("Wrong editor record")
                    rows.append(row)
            arms[arm] = summarize(rows)
            all_rows.extend(rows)
        result[split] = {"arms": arms, "all": summarize(all_rows)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(report(args.root), indent=2, allow_nan=False) + "\n")
