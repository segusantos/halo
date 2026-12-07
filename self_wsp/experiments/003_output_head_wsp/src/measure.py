import json
from pathlib import Path

import torch
from game import FIXED, accuracy, cases, load, recipes


def save(path, x):
    Path(path).write_text(json.dumps(x, indent=1, ensure_ascii=False))


def read(path):
    return json.loads(Path(path).read_text())


def grade(data, folder, stage, programs, refs=False, cv=False, icl=False):
    torch.set_num_threads(1)
    result = {}
    lib = recipes()
    for i, (k, e) in enumerate(cases(data, folder, stage)):
        row = {
            "base_control": e.ctx.base_control,
            "y": e.query["y"].tolist(),
            "n": e.n,
            "prompt": e.prompt(),
            "query_tokens": sum(e.query["tokens"]),
            "support_tokens": sum(load(Path(folder) / (k + ".pt"))["tokens"][: e.ns]),
            "models": {},
            "samples": {},
        }
        if refs:
            for name, code in lib.items():
                row["models"][name] = e.score(code)
        else:
            row["models"]["base"] = e.score(FIXED["base"])
        if cv:
            name = e.cv(lib)
            row["models"]["support_cv"] = dict(e.score(lib[name]), selected=name)
        if icl:
            d = load(Path(folder) / ("icl-" + k + ".pt"))
            assert torch.equal(d["y"], e.query["y"])
            pred = d["l"][:, : e.n].argmax(1)
            a = accuracy(pred, d["y"])
            free = sum(t == e.ctx.head["ids"][int(y)] for t, y in zip(d["greedy"], d["y"])) / len(pred)
            row["models"]["icl"] = dict(
                free=free,
                free_control=row["models"]["base"].get("free_control", 0.0),
                acc=a,
                control=e.ctx.base_control,
                net=a - e.base,
                pred=pred.tolist(),
                tokens=sum(d["tokens"]),
            )
        for name, gen in programs.items():
            from generate import HINT

            assert gen[k]["prompt"] == row["prompt"] + (("\n" + HINT) if name == "prompted" else "")
            samples = [dict(e.score(p["code"]), finish=p["finish"], tokens=p["tokens"]) for p in gen[k]["samples"]]
            row["samples"][name] = samples
            row["models"][name] = samples[0]
        result[k] = row
        if i % 20 == 0:
            print("scored", stage, i, flush=True)
    return result


def summarize(rows):
    means = {}
    for name in next(iter(rows.values()))["models"]:
        a = [r["models"][name] for r in rows.values()]
        means[name] = {key: sum(x[key] for x in a) / len(a) for key in ["acc", "net", "control"]}
        means[name]["invalid"] = sum(bool(x.get("error")) for x in a)
        means[name]["skip"] = sum(bool(x.get("skip")) for x in a)
    return means


def rotate(data, folder, stage, rows, policy):
    """Permute within seed and presentation. Programs accept any class count."""
    import random
    from collections import defaultdict

    groups = defaultdict(list)
    for k in rows:
        _, _, seed, _, mode = k.split(".")
        groups[seed, mode].append(k)
    source = {}
    rng = random.Random(42)
    for keys in groups.values():
        rng.shuffle(keys)
        source.update(zip(keys, keys[1:] + keys[:1]))
    for k, e in cases(data, folder, stage):
        other = source[k]
        rows[k]["models"]["rotated"] = dict(e.score(rows[other]["models"][policy]["code"]), source=other)
    return rows


def extra_controls(data, folder, stage, rows, decision):
    """Two cheap controls for the value of generating different programs."""
    if "evolved_fixed" not in decision:
        return
    keys = list(rows)
    groups = {}
    for k in keys:
        groups.setdefault(k.split(".")[2], []).append(k)
    cross = {}
    for group in groups.values():
        # Swap the two presentations of the exact same support/query split.
        for k in group:
            cross[k] = k.rsplit(".", 1)[0] + (".named" if k.endswith(".ids") else ".ids")
    for k, e in cases(data, folder, stage):
        models = rows[k]["models"]
        if "pooled_fixed" in decision:
            models["pooled_fixed"] = e.score(decision["pooled_fixed"])
            models["pooled_mode"] = e.score(decision["pooled_mode"][e.e["mode"]])
        code = decision["evolved_fixed"]
        models["evolved_fixed"] = e.score(code)
        a = accuracy(e.l.argmax(1), e.y.argmax(1))
        models["threshold"] = e.score(FIXED["base"] if a >= decision["threshold"] else code)
        swapped = rows[cross[k]]["models"][decision["selected"]]["code"]
        models["swapped"] = e.score(swapped)
