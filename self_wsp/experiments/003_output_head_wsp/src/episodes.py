"""Deterministic few-shot episodes using original texts and labels. No model calls."""

import collections
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

import duckdb

SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text())
LETTERS = "ABCDEF"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def normalize(t):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", t).casefold()))


def grams(t):
    return set(t[i : i + 5] for i in range(max(1, len(t) - 4)))


class Dedup:
    """Reject exact matches and pairs with character 5-gram Jaccard >= .75."""

    def __init__(self):
        self.freq = collections.Counter()
        self.sets = []
        self.idx = collections.defaultdict(list)

    def accept(self, text):
        t = normalize(text)
        if not t:
            return False
        g = grams(t)
        # Prefix filter for Jaccard. Use the same global order in all splits.
        prefix = sorted(g, key=lambda a: (self.freq[a], a))[: len(g) - ((3 * len(g) + 3) // 4) + 1]
        for i in {i for x in prefix for i in self.idx[x]}:
            h = self.sets[i]
            if 4 * min(len(g), len(h)) >= 3 * max(len(g), len(h)) and 4 * len(g & h) >= 3 * len(g | h):
                return False
        for x in prefix:
            self.idx[x].append(len(self.sets))
        self.sets.append(g)
        return True


def rows(k, split):
    fs = SOURCES[k]["features"]
    names = next(
        (
            v["class_label"]["names"]
            for f in fs
            for v in [f.get("dtype"), f.get("sequence")]
            if isinstance(v, dict) and "class_label" in v
        ),
        {},
    )
    fields = {
        "db": "content,label",
        "poem": "verse_text,label",
        "emotion": "text,labels",
        "clinc": "text,intent",
    }.get(k, "text,label_text" if k.startswith("counter") else "text,label")
    # DBpedia is ordered by class. Sample throughout the file.
    where = "where file_row_number % 53 = 0" if k == "db" else ""
    for i, t, y in duckdb.sql(
        f"select file_row_number,{fields} from read_parquet('{k}-{split}.parquet',file_row_number=true) {where} order by file_row_number"
    ).fetchall():
        if isinstance(y, list):
            if len(y) != 1:
                continue
            y = y[0]
        label = names.get(str(y), str(y))
        if label == "oos" or not 10 <= len(t.strip()) <= 500:
            continue
        yield dict(id=f"{k}/{split}/{i}", text=t.strip(), label=label)


def build(test_seeds=(101, 202, 303)):
    dedup = Dedup()
    out = {}
    controls = {}
    for split in ["train", "test"]:
        a = []
        for i, q, c, y in duckdb.sql(
            f"select file_row_number,question,choices,answerKey from read_parquet('arc-{split}.parquet',file_row_number=true) order by file_row_number"
        ).fetchall():
            if c["label"] != list("ABCD") or y not in "ABCD" or not dedup.accept(q):
                continue
            a.append(
                dict(
                    id=f"arc/{split}/{i}",
                    text=q + "\n" + "\n".join(x + ". " + z for x, z in zip("ABCD", c["text"])),
                    y=LETTERS.index(y),
                )
            )
            if len(a) == 192:
                break
        assert len(a) == 192
        controls[split] = a
    # Each task has original labels mapped to local answer letters. Two presentations share examples.
    specs = (
        [("train", "clinc", 24), ("train", "emotion", 16)]
        + [("train", "massive_" + l, 10) for l in ["en", "es", "fr", "de"]]
        + [
            ("dev", "counter_en", 4),
            ("dev", "counter_de", 4),
            ("dev", "massive_it", 6),
            ("test", "bank", 10),
            ("test", "db", 4),
            ("test", "poem", 1),
        ]
    )
    # Rare grams first speeds the exact filter. Fix the order before the first insertion.
    # Controls were inserted using lexical order, so rebuild their index in the same new order.
    dedup = Dedup()
    for _, k, _ in specs:
        for x in rows(k, "train"):
            dedup.freq.update(grams(normalize(x["text"])))
    for group in controls.values():
        for x in group:
            dedup.accept(x["text"].split("\nA. ")[0])
    for stage, k, n in specs:
        pools = {}
        for split in ["train", "test"]:
            pool = collections.defaultdict(list)
            for x in rows(k, split):
                if len(pool[x["label"]]) < 180 and dedup.accept(x["text"]):
                    pool[x["label"]].append(x)
            pools[split] = pool
        nq = 8 if stage == "test" else 6
        labels = sorted(y for y in pools["train"] if len(pools["train"][y]) >= 6 and len(pools["test"][y]) >= nq)
        print(stage, k, len(labels), labels[:2])
        assert len(labels) >= 2
        for seed in test_seeds if stage == "test" else [42]:
            rng = random.Random(f"{stage}:{k}:{seed}")
            for j in range(n):
                ys = rng.sample(labels, min(len(labels), [4, 6, 3, 5][j % 4]))
                shots = [4, 6, 3, 4][j % 4]

                def draw(split, count):
                    result = [dict(x, y=i) for i, y in enumerate(ys) for x in rng.sample(pools[split][y], count)]
                    rng.shuffle(result)
                    return result

                s = draw("train", shots)
                q = draw("test", nq)
                for mode in ["ids", "named"]:
                    key = f"{stage}.{k}.{seed}.{j}.{mode}"
                    out[key] = dict(stage=stage, source=k, seed=seed, mode=mode, labels=ys, s=s, q=q)
    return dict(episodes=out, controls=controls)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--test-seeds", type=int, nargs="+", default=[101, 202, 303])
    data = build(parser.parse_args().test_seeds)
    Path("episodes.json").write_text(json.dumps(data, ensure_ascii=False))
    print(len(data["episodes"]), digest(Path("episodes.json").read_text()))
