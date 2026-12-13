"""Audit the private checkpoints against the exact data used for training and export compact evidence."""

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path


def check(root):
    values = []
    sources = {}
    for stem, expected in [("dev", 30), ("exam", 15)]:
        raw = (root / f"{stem}.json").read_bytes()
        sources[stem] = hashlib.sha256(raw).hexdigest()
        cases = json.loads(raw)
        assert len(cases) == expected
        for c in cases:
            rec = json.loads((root / "cache/exp13/patients" / c["id"] / "fit.json").read_text())
            assert rec["input_sha"] == hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()
            assert c["id"] == rec["id"] and len(c["fit"]) == 100
            loss = rec.pop("losses")
            assert len(loss) == 75 and all(math.isfinite(x) for x in loss)
            rec["epoch_mean_loss"] = [statistics.mean(loss[t : t + 25]) for t in (0, 25, 50)]
            values.append(rec)
        if stem == "exam":
            for i in range(0, 15, 3):
                group = cases[i : i + 3]
                assert len({json.dumps(c["fit"], sort_keys=True) for c in group}) == 1
                assert sorted(c["seed"] for c in group) == [1, 2, 42]
    assert len({x["weights_sha"] for x in values}) == 45
    return {
        "input_sha256": sources,
        "n_cases": len(values),
        "truncated_targets": sum(x["truncated"] for x in values),
        "median_training_seconds": statistics.median(x["elapsed"] for x in values),
        "cases": values,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    sys.stdout.write(json.dumps(check(parser.parse_args().directory), indent=2) + "\n")
