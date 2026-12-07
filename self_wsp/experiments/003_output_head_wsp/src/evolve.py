"""Search descendants of unprompted Gemma programs, using only training rewards.

Trees are parsed by the same allowlist as inference. Mutations are independent
of the episode, class names and presentation. The only added seed is abstention.
"""

import json
import random
from collections import Counter
from pathlib import Path

import torch
from game import cases
from language import function, parse


def tree(code):
    env = {n: n for n in "XYL"}

    def expand(node, budget):
        budget[0] -= 1
        if budget[0] < 0:
            raise ValueError("expanded tree too large")
        if isinstance(node, str):
            return env[node]
        if isinstance(node, float):
            return node
        return (node[0], *(expand(a, budget) for a in node[1:]))

    for k, v in parse(code):
        value = expand(v, [64])
        if len(str(value)) > 650:
            raise ValueError("expanded tree too large")
        env[k] = value
    return env["result"]


def render(t):
    if isinstance(t, float):
        return f"{t:g}"
    if isinstance(t, str):
        return t
    return t[0] + "(" + ", ".join(render(v) for v in t[1:]) + ")"


def nodes(t, path=()):
    yield path, t
    if isinstance(t, tuple):
        for i, v in enumerate(t[1:], 1):
            yield from nodes(v, path + (i,))


def replace(t, path, value):
    if not path:
        return value
    i = path[0]
    return t[:i] + (replace(t[i], path[1:], value),) + t[i + 1 :]


def mutate(t, other, rng):
    path, x = rng.choice(list(nodes(t)))
    if isinstance(x, float):
        y = rng.choice([0.001, 0.01, 0.1, 1.0, 10.0, 0.25, 0.5, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
    else:
        op = rng.randrange(10)
        if op < 3:
            y = ("scale", x, rng.choice([-0.5, -1.0, 0.01, 0.1, 0.5, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]))
        elif op < 5:
            y = (rng.choice(["center", "relative", "clean", "protect"]), x)
        elif op < 7 and isinstance(x, tuple) and len(x) > 1:
            y = rng.choice(x[1:])
        elif op == 7:
            y = (rng.choice(["add", "sub"]), x, rng.choice(["Y", "L", ("erase",)]))
        elif op == 8 and isinstance(x, tuple) and x[0] in ("ridge", "proto"):
            y = ("proto", x[1], x[2]) if x[0] == "ridge" else ("ridge", x[1], x[2], 1.0)
        else:
            y = rng.choice(list(nodes(other)))[1]
    return replace(t, path, y)


def search(e, samples, generations=6, width=64):
    rng = random.Random("self-wsp-evolve-v1:" + e.k)
    history = []
    seen = set()

    def add(t, parent, other, step):
        code = function(render(t))
        if code in seen or len(code) > 350:
            return False
        seen.add(code)
        a = e.score(code)
        if a["error"]:
            return False
        history.append(
            dict(
                code=code,
                parent=parent,
                donor=other,
                step=step,
                net=a["net"],
                acc=a["acc"],
                control=a["control"],
            )
        )
        return True

    add(("skip",), None, None, 0)
    for i, p in enumerate(samples):
        try:
            t = tree(p["code"])
        except (SyntaxError, ValueError, RecursionError):
            continue
        add(t, -i - 1, None, 0)

    def key(i):
        return (round(history[i]["net"], 9), -len(history[i]["code"]))

    seeds = list(range(len(history)))
    trees = [tree(x["code"]) for x in history]
    for step in range(1, generations + 1):
        elite = sorted(range(len(history)), key=key, reverse=True)[:12]
        count = 0
        for attempt in range(width * 30):
            if count == width:
                break
            i = rng.choice(elite if rng.random() < 0.75 else seeds)
            j = rng.randrange(len(trees))
            t = mutate(trees[i], trees[j], rng)
            if add(t, i, j, step):
                trees.append(t)
                count += 1
    best = max(range(len(history)), key=key)
    return dict(best=best, attempts=len(seen), history=history)


def evolve(data, folder, programs, dest, commit=lambda: None):
    torch.set_num_threads(1)
    dest = Path(dest)
    dest.mkdir(exist_ok=True)
    winners = {}
    counts = Counter()
    for i, (k, e) in enumerate(cases(data, folder, "train")):
        assert k.startswith("train.") and programs[k]["prompt"] == e.prompt()
        path = dest / (k + ".json")
        if path.exists():
            r = json.loads(path.read_text())
        else:
            r = search(e, programs[k]["samples"])
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(r))
            tmp.replace(path)
        best = r["history"][r["best"]]
        winners[k] = dict(
            prompt=e.prompt(),
            winner=best,
            valid=len(r["history"]),
            attempts=r["attempts"],
            initial=max(p["net"] for p in r["history"] if p["step"] == 0),
        )
        counts[best["code"]] += 1
        if i % 10 == 0:
            print("evolved", i, k, best["net"], flush=True)
            commit()
    # Score each distinct winner as a task-independent recipe across the training set.
    totals = {c: [] for c in counts}
    for k, e in cases(data, folder, "train"):
        for c in totals:
            totals[c].append((e.e["source"], e.score(c)["net"]))

    def macro(pairs):
        sources = sorted(set(s for s, _ in pairs))
        return sum(sum(v for s, v in pairs if s == src) / sum(s == src for s, v in pairs) for src in sources) / len(
            sources
        )

    scores = {c: macro(pairs) for c, pairs in totals.items()}
    fixed = max(scores, key=scores.get)
    thresholds = [i / 20 for i in range(22)]
    controls = {t: [] for t in thresholds}
    for k, e in cases(data, folder, "train"):
        a = int((e.l.argmax(1) == e.y.argmax(1)).sum()) / len(e.y)
        value = e.score(fixed)["net"]
        for t in thresholds:
            controls[t].append((e.e["source"], 0 if a >= t else value))
    threshold = max(thresholds, key=lambda t: macro(controls[t]))
    result = dict(winners=winners, fixed=fixed, scores=scores, threshold=threshold)
    result["dataset"] = dataset(result)
    (dest / "summary.json").write_text(json.dumps(result))
    commit()
    return result


def dataset(result):
    rows = []
    held = []
    audit = []
    for k, r in result["winners"].items():
        assert k.startswith("train.")
        item = dict(
            messages=[
                dict(role="user", content=r["prompt"]),
                dict(role="assistant", content=r["winner"]["code"]),
            ]
        )
        (held if k.startswith("train.clinc.42.0.") else rows).append(item)
        audit.append(dict(k=k, **r["winner"]))
    return dict(rows=rows, held=held, audit=audit, method="sft", seed=42, steps=100, lr=0.0001, accum=4)
