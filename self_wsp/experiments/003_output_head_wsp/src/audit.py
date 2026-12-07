"""Verify episode boundaries independently of the sampler, including near-duplicate checks."""

import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def canonical(t):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", t).casefold()))


def grams(t):
    return {t[i : i + 5] for i in range(max(1, len(t) - 4))}


def run(data):
    by_stage = defaultdict(dict)
    summary = Counter()
    counts = Counter()
    for k, e in data["episodes"].items():
        stage = e["stage"]
        counts[stage] += 1
        assert k.startswith(stage + ".")
        assert len(set(e["labels"])) == len(e["labels"])
        assert not ({x["id"] for x in e["s"]} & {x["id"] for x in e["q"]})
        for part in ("s", "q"):
            assert len(set(Counter(x["y"] for x in e[part]).values())) == 1
            for x in e[part]:
                assert x["label"] == e["labels"][x["y"]]
                assert x["id"].split("/")[1] == ("train" if part == "s" else "test")
                t = canonical(x["text"])
                assert by_stage[stage].setdefault(t, x["id"]) == x["id"]
                summary[stage, part] += 1
    # Independent exact Jaccard audit using inverted lists and a necessary intersection count.
    seen = {}
    idx = defaultdict(list)
    bad = []
    for stage in ["train", "dev", "test"]:
        for t in by_stage[stage]:
            g = grams(t)
            hits = Counter(i for token in g for i in idx[token])
            for i, h in hits.items():
                n, other = seen[i]
                if 4 * h >= 3 * (n + len(g) - h):
                    bad.append((other, by_stage[stage][t]))
        for t, ident in by_stage[stage].items():
            g = grams(t)
            i = len(seen)
            seen[i] = (len(g), ident)
            for token in g:
                idx[token].append(i)
    assert not bad, bad[:10]
    return dict(
        episodes=dict(counts),
        distinct_texts={s: len(d) for s, d in by_stage.items()},
        uses={"/".join(k): n for k, n in summary.items()},
        cross_stage_matches=len(bad),
    )


if __name__ == "__main__":
    p = Path(sys.argv[1])
    result = run(json.loads(p.read_text()))
    result["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    print(json.dumps(result, indent=2))
