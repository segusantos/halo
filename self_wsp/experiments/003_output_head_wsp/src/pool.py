"""Share descendants across training episodes and distill programs that transfer.

Only unprompted Gemma output, the allowed operations and a no-op seed enter
the search. The validation and final sets are never loaded by this routine.
"""

import json
import random
from pathlib import Path
from statistics import mean

import torch
from evolve import mutate, render, tree
from game import cases
from language import function


def pool(data, folder, summary, dest, commit=lambda: None):
    torch.set_num_threads(1)
    env = dict(cases(data, folder, "train"))
    assert set(env) == set(summary["winners"]) and all(k.startswith("train.") for k in env)
    keys = list(env)
    source = [e.e["source"] for e in env.values()]
    mode = [e.e["mode"] for e in env.values()]
    groups = {
        (s, m): [i for i in range(len(keys)) if source[i] == s and mode[i] == m]
        for s, m in sorted(set(zip(source, mode)))
    }
    rng = random.Random(2026)
    seen = set()
    results = {}

    def evaluate(code, parent=None, donor=None, generation=0):
        if code in seen or len(code) > 280:
            return False
        seen.add(code)
        scores = []
        for e in env.values():
            p = e.score(code)
            if p["error"]:
                return False
            scores.append(p["net"])
        cell = {s + "/" + m: mean(scores[i] for i in idx) for (s, m), idx in groups.items()}
        overall = mean(cell.values())
        results[code] = dict(parent=parent, donor=donor, generation=generation, net=overall, cell=cell, scores=scores)
        return True

    seeds = sorted({p["winner"]["code"] for p in summary["winners"].values()})
    for code in seeds:
        evaluate(code)

    def utility(c, m):
        r = results[c]
        score = r["net"] if m is None else mean(v for k, v in r["cell"].items() if k.endswith("/" + m))
        return score - 0.00001 * len(c)

    for gen in range(1, 9):
        elites = {m: sorted(results, key=lambda c: -utility(c, m))[:10] for m in [None, "ids", "named"]}
        count = 0
        for attempt in range(3000):
            if count >= 48:
                break
            parent = rng.choice(elites[rng.choice([None, "ids", "named"])])
            donor = rng.choice(seeds)
            t = mutate(tree(parent), tree(donor), rng)
            if evaluate(function(render(t)), parent, donor, gen):
                count += 1
        print("pooled generation", gen, count, max(v["net"] for v in results.values()), flush=True)
    fixed = max(results, key=lambda c: utility(c, None))
    by_mode = {m: max(results, key=lambda c: utility(c, m)) for m in ["ids", "named"]}
    rows = []
    held = []
    audit = []
    for i, k in enumerate(keys):

        def merit(c):
            r = results[c]
            transfer = mean(
                v for name, v in r["cell"].items() if name.split("/")[0] != source[i] and name.endswith("/" + mode[i])
            )
            return 0.25 * r["scores"][i] + 0.5 * transfer + 0.25 * r["net"] - 0.00002 * len(c)

        winner = max(results, key=merit)
        audit.append(dict(k=k, code=winner, net=results[winner]["scores"][i]))
        item = dict(messages=[dict(role="user", content=env[k].prompt()), dict(role="assistant", content=winner)])
        (held if k.startswith("train.clinc.42.0.") else rows).append(item)
    dataset = dict(rows=rows, held=held, audit=audit, method="sft", seed=42, steps=80, lr=0.0001, accum=4)
    result = dict(keys=keys, programs=results, fixed=fixed, by_mode=by_mode, dataset=dataset)
    Path(dest).write_text(json.dumps(result))
    commit()
    return result
