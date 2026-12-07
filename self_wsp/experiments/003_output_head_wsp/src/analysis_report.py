"""Paired evaluation with equal source and mode weights."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read(p):
    return json.loads(Path(p).read_text())


def write(p, d):
    Path(p).write_text(json.dumps(d, indent=2))


def group(rows, fn):
    d = defaultdict(dict)
    for k, v in rows.items():
        d[fn(k.split("."))][k] = v
    return d


def macro(rows, f):
    return mean(mean(f(r) for r in cell.values()) for cell in group(rows, lambda p: (p[1], p[2], p[4])).values())


def stats(rows, name):
    get = lambda r: r["models"][name]

    def avg(f):
        return macro(rows, lambda r: f(get(r), r))

    extra = {}
    if "free" in get(next(iter(rows.values()))):
        extra = dict(free=avg(lambda a, r: a["free"]), free_control=avg(lambda a, r: a["free_control"]))
    return dict(
        **extra,
        acc=avg(lambda a, r: a["acc"]),
        strict=avg(lambda a, r: 0 if a.get("error") else a["acc"]),
        control=avg(lambda a, r: a["control"]),
        net=avg(lambda a, r: a["net"]),
        invalid=avg(lambda a, r: bool(a.get("error"))),
        skip=avg(lambda a, r: bool(a.get("skip"))),
        harm=avg(lambda a, r: max(0, r["base_control"] - a["control"])),
    )


def freeze(train, dev, policies):
    assert all(k.startswith("train.") for k in train) and all(k.startswith("dev.") for k in dev)
    refs = [n for n in next(iter(train.values()))["models"] if n not in next(iter(train.values()))["samples"]]

    def best(rows):
        return max(refs, key=lambda n: macro(rows, lambda r: r["models"][n]["net"]))

    scores = {n: stats(dev, n) for n in policies}
    return dict(
        selected=max(scores, key=lambda n: scores[n]["net"]),
        dev=scores,
        fixed=best(train),
        by_mode={k: best(g) for k, g in group(train, lambda p: p[4]).items()},
    )


def attach(rows, decision):
    for k, r in rows.items():
        r["models"]["fixed_train"] = r["models"][decision["fixed"]]
        r["models"]["fixed_by_mode"] = r["models"][decision["by_mode"][k.split(".")[-1]]]


def bootstrap(rows, a, b):
    # Conditional on these datasets. Resample paired presentations together within source and seed.
    diffs = defaultdict(lambda: defaultdict(list))
    for k, r in rows.items():
        _, src, seed, j, mode = k.split(".")
        diffs[src, seed][j].append(r["models"][a]["acc"] - r["models"][b]["acc"])
    groups = [[mean(v) for v in d.values()] for d in diffs.values()]
    rng = random.Random(917)
    draws = sorted(sum(sum(rng.choices(g, k=len(g))) / len(g) for g in groups) / len(groups) for _ in range(10000))
    return draws[249], draws[9749]


def report(rows, decision):
    attach(rows, decision)
    selected = decision["selected"]
    names = [
        "base",
        "untrained",
        "prompted",
        selected,
        "ridge",
        "residual",
        "replace",
        "fixed_train",
        "fixed_by_mode",
        "evolved_fixed",
        "pooled_fixed",
        "pooled_mode",
        "threshold",
        "support_cv",
        "rotated",
        "swapped",
        "icl",
    ]
    names = [n for n in names if n in next(iter(rows.values()))["models"]]
    sections = {"all": rows}
    for idx in [1, 2, 4]:
        sections.update(group(rows, lambda p: p[idx]))
    sections.update(group(rows, lambda p: p[1] + " / " + p[4]))
    result = {s: {n: stats(g, n) for n in names} for s, g in sections.items()}
    lines = [
        "# First-program evaluation",
        "",
        f"Selected checkpoint `{selected}`. Equal weight per source, seed and mode. Scores are percentages. Invalid programs use the unedited patient. Strict accuracy counts invalid programs as zero. Net gain subtracts positive control loss per episode.",
        "",
    ]
    for s, table in result.items():
        lines += [
            "## " + s,
            "",
            "| Method | Accuracy | Strict | ARC | Net gain | Invalid | Skip |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for n, t in table.items():
            lines.append(
                "| "
                + n
                + " | "
                + " | ".join(f"{100 * t[x]:.2f}" for x in ["acc", "strict", "control", "net", "invalid", "skip"])
                + " |"
            )
        lines.append("")
        if "free" in table["base"]:
            lines += ["| Method | Full vocabulary first token | Full vocabulary ARC |", "|---|---:|---:|"]
            for n, t in table.items():
                lines.append(f"| {n} | {100 * t['free']:.2f} | {100 * t['free_control']:.2f} |")
            lines.append("")
    lo, hi = bootstrap(rows, selected, "untrained")
    lines += [
        "The paired episode bootstrap interval for the accuracy difference versus the untrained surgeon is "
        + f"[{lo * 100:.2f}, {hi * 100:.2f}] percentage points. This is descriptive, conditional on the three datasets. Examples recur across episodes, and the interval does not capture new datasets or training seeds.",
        "",
    ]
    return result, "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rows")
    p.add_argument("decision")
    p.add_argument("out")
    a = p.parse_args()
    r, text = report(read(a.rows), read(a.decision))
    write(a.out + ".json", r)
    Path(a.out + ".md").write_text(text)
