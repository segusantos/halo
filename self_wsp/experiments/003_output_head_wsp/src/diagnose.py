"""Post-hoc controls. Run only after locking and reporting the primary result."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import torch

from analysis_report import macro, read, write
from game import accuracy, cases
from language import compile_edit


def diagnose(data, rows, folders, policy="pooled"):
    torch.set_num_threads(1)
    episodes = {}
    for seed, folder in folders.items():
        subset = {k: v for k, v in data["episodes"].items() if v["seed"] == seed and v["stage"] == "test"}
        episodes.update(cases(dict(episodes=subset), folder, "test"))
    keys = sorted(episodes)
    code = {k: rows[k]["models"][policy]["code"] for k in keys}
    common = Counter(code.values()).most_common(1)[0][0]
    groups = defaultdict(list)
    for k in keys:
        e = episodes[k]
        groups[e.e["mode"], e.n].append(k)
    donor = {}
    for group in groups.values():
        assert len(group) > 1
        donor.update(zip(group, group[1:] + group[:1]))
    rng = torch.Generator().manual_seed(917)
    scores = {}
    for k in keys:
        e = episodes[k]
        q = e.query

        def acc(logits):
            return accuracy(logits.argmax(1), q["y"])

        def apply(w):
            return acc(q["l"][:, : e.n] + q["x"] @ w)

        shuffled = []
        for _ in range(20):
            labels = e.y[torch.randperm(e.ns, generator=rng)]
            w = compile_edit(code[k], e.x, labels, e.l, e.ctx.basis, e.original)
            shuffled.append(apply(w))
        means = (e.y.T @ e.x) / e.y.sum(0)[:, None]
        scores[k] = dict(
            donor=donor[k],
            original=apply(e.weights(code[k])),
            common=apply(e.weights(common)),
            other_weights=apply(episodes[donor[k]].weights(code[donor[k]])),
            shuffled=mean(shuffled),
            nearest_centroid=acc(-torch.cdist(q["x"], means)),
        )
        assert scores[k]["original"] == rows[k]["models"][policy]["acc"]
    tables = {}
    for mode in ("all", "ids", "named"):
        subset = {k: v for k, v in scores.items() if mode == "all" or k.endswith("." + mode)}
        tables[mode] = {m: macro(subset, lambda r: r[m]) for m in scores[keys[0]] if m != "donor"}
    return dict(common=common, tables=tables, scores=scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--episodes", type=Path, required=True)
    a = p.parse_args()
    folders = {s: a.root / str(s) / "features" for s in (101, 202, 303)}
    result = diagnose(read(a.episodes), read(a.root / "final-predictions.json"), folders)
    write(a.root / "diagnostic.json", result)
    print(result["tables"])
