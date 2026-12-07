"""Prepare supervision from measured patient outcomes. Never consume development or final rewards."""

import argparse
import collections
import json
import random
from pathlib import Path


def prepare(rows, method, policy, library, seed=42):
    rng = random.Random(seed)
    items = []
    audit = []
    for k, row in rows.items():
        assert k.startswith("train.")
        prompt = [dict(role="user", content=row["prompt"])]
        candidates = [("sample", p) for p in row["samples"][policy]]
        if library:
            candidates.extend((n, p) for n, p in row["models"].items() if n not in row["samples"])
        if method == "sft":
            valid = [(n, p) for n, p in candidates if not p["error"] and p.get("finish", "stop") != "length"]
            if not valid:
                continue
            # Prefer shorter programs among exact reward ties. Never use query text in a prompt.
            origin, best = max(valid, key=lambda pair: (round(pair[1]["net"], 8), -len(pair[1]["code"])))
            item = dict(messages=prompt + [dict(role="assistant", content=best["code"])])
            audit.append(dict(k=k, origin=origin, reward=best["net"]))
        else:
            # One group per task. Keep actual sampled completions, including failures.
            group = [p for _, p in candidates[:8]]
            if len(group) != 8 or len({p["reward"] for p in group}) < 2:
                continue
            item = dict(
                prompt=prompt,
                completions=[[dict(role="assistant", content=p["code"])] for p in group],
                rewards=[float(p["reward"]) for p in group],
            )
            audit.append(dict(k=k, origin="sample", reward=max(item["rewards"])))
        items.append((item, audit[-1]))
    rng.shuffle(items)
    # Hold out both presentations of one support set for Halo's required internal split.
    held_key = items[0][1]["k"].rsplit(".", 1)[0]
    train = [x for x, a in items if a["k"].rsplit(".", 1)[0] != held_key]
    held = [x for x, a in items if a["k"].rsplit(".", 1)[0] == held_key]
    return dict(rows=train, held=held, held_key=held_key, audit=audit, method=method, seed=seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ["source", "name", "method", "policy"]:
        p.add_argument(key)
    p.add_argument("--library", action="store_true")
    p.add_argument("--init")
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--accum", type=int, default=4)
    a = p.parse_args()
    d = prepare(json.loads(Path(a.source).read_text()), a.method, a.policy, a.library)
    d.update(steps=a.steps, lr=a.lr, accum=a.accum, init=a.init)
    print(len(d["rows"]), collections.Counter(x["origin"] for x in d["audit"]).most_common(8))
    Path(a.name + "-input.json").write_text(json.dumps(d, indent=1))
