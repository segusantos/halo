"""Deterministic supervised task blocks for Qwen specialists (train and validation only)."""

import concurrent.futures
import hashlib
import io
import json
import re
import sqlite3
import time
import unicodedata
import urllib.request
from collections import Counter, defaultdict

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None  # Scoring and offline tests need no data libraries.

# Public upstream files, pinned by revision and by exact file bytes.
SOURCES = {
    "dolly": (
        "databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl",
        "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec",
    ),
    "sql": (
        "b-mc2/sql-create-context/resolve/9d80a6a118b838d9defc3798d659a54a2ac2ff37/sql_create_context_v4.json",
        "280961458ccb74731104ae9af715797a0332327a33a210120a6884085a5c03f0",
    ),
    "agnews": (
        "fancyzhx/ag_news/resolve/eb185aade064a813bc0b7f42de02595523103ca4/data/train-00000-of-00001.parquet",
        "fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee",
    ),
}
NEWS = ("World", "Sports", "Business", "Sci/Tech")
EXTRACT = "Extract the requested information from the passage. Give only the answer."
CLASSIFY = "Classify the following. Give only the requested answer."
_SQL = re.compile(r"""'(?:''|[^'])*'|"(?:""|[^"])*"|\w+|!=|<>|>=|<=|==|\|\||\S""")


def _read(task):
    path, digest = SOURCES[task]
    for attempt in range(3):
        try:
            with urllib.request.urlopen("https://huggingface.co/datasets/" + path, timeout=90) as f:
                raw = f.read()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Unexpected content for {task}")
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    if task == "dolly":
        return [json.loads(row) for row in raw.splitlines()]
    if task == "sql":
        return json.loads(raw)
    if pq is None:
        raise ImportError("AG News requires pyarrow")
    return pq.read_table(io.BytesIO(raw), columns=["text", "label"]).to_pylist()


def _tokens(s):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold())


def sql_valid(generated):
    """SQLite grammar check only. EXPLAIN never runs the proposed query."""
    if not re.match(r"\s*SELECT\b", generated, flags=re.I) or len(generated) > 4096:
        return False
    db = sqlite3.connect(":memory:")
    try:
        db.execute("EXPLAIN " + generated)
        return True
    except sqlite3.Error as exc:
        # Name resolution follows successful parsing, and this database is intentionally empty.
        return str(exc).startswith(("no such table:", "no such column:", "no such function:"))
    finally:
        db.close()


def _sql_tokens(text):
    return [t if t[0] in "'\"" else t.casefold() for t in _SQL.findall(text.strip().removesuffix(";"))]


def score(task, generated, item):
    """Dolly extractive token F1, classification accuracy or normalized SQL match."""
    answer = item["answer"]
    if task == "sql":
        return float(sql_valid(generated) and _sql_tokens(generated) == _sql_tokens(answer))
    if task not in ("agnews", "dolly"):
        raise ValueError(task)
    pred, gold = _tokens(generated), _tokens(answer)
    if task == "dolly" and item["prompt"].startswith(EXTRACT):
        overlap = sum((Counter(pred) & Counter(gold)).values())
        return 2.0 * overlap / max(1, len(pred) + len(gold))
    return float(bool(gold) and pred == gold)


class _Distinct:
    """Exclude repeated questions, contexts, schemas and high-overlap 3-word shingles."""

    def __init__(self):
        self.seen = set()
        self.index = defaultdict(list)
        self.sizes = []

    def accept(self, fields):
        keys = [tuple(_tokens(x)) for x in fields if x]
        if not keys or any(not x or x in self.seen for x in keys):
            return False
        parts = [set(zip(k, k[1:], k[2:], strict=False)) for k in keys if len(k) >= 6]
        for piece in parts:
            common = Counter(i for gram in piece for i in self.index.get(gram, ()))
            if any(n / (len(piece) + self.sizes[i] - n) >= 0.65 for i, n in common.items()):
                return False
        self.seen.update(keys)
        for piece in parts:
            for gram in piece:
                self.index[gram].append(len(self.sizes))
            self.sizes.append(len(piece))
        return True


def _pool(task, rows):
    # Keep enough rows in each stratum to interleave balanced, fixed-length blocks.
    strata = {"agnews": 4, "sql": 1, "dolly": 2}[task]
    needed = (4 * 179 + 167 + strata - 1) // strata
    buckets = [[] for _ in range(strata)]
    distinct = _Distinct()
    order = sorted(range(len(rows)), key=lambda i: hashlib.sha256(f"halo-013|{task}|{i}".encode()).digest())
    for idx in order:
        row = rows[idx]
        if task == "dolly":
            if row["category"] not in ("classification", "information_extraction"):
                continue
            group = int(row["category"] == "information_extraction")
            question, context, answer = (row[k].strip() for k in ("instruction", "context", "response"))
            if len(answer) > 150 or (group and not context):
                continue
            prompt = f"{EXTRACT if group else CLASSIFY}\n{question}\n{context}".strip()
        elif task == "sql":
            group = 0
            question, context, answer = (row[k].strip() for k in ("question", "context", "answer"))
            if not context or len(answer) > 330 or not sql_valid(answer):
                continue
            prompt = f"Return only the SQL query for this schema and question.\n{context}\n{question}"
        else:
            group = int(row["label"])
            question, context, answer = row["text"].strip(), "", NEWS[group]
            prompt = f"Return only the news category: World, Sports, Business or Sci/Tech.\n{question}"
        if len(buckets[group]) == needed or not _tokens(answer) or len(question + context) > 1800:
            continue
        if question and distinct.accept((question, context)):
            buckets[group].append({"prompt": prompt, "answer": answer})
        if all(len(b) == needed for b in buckets):
            return [entry for group_rows in zip(*buckets, strict=True) for entry in group_rows]
    raise ValueError(f"Not enough distinct {task} examples: {list(map(len, buckets))}")


def build():
    """24 train and 6 val. Odd candidates require ten separate behavioral examples."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        pools = {
            task: iter(_pool(task, rows)) for task, rows in zip(SOURCES, executor.map(_read, SOURCES), strict=True)
        }
    out = []
    for block in range(5):
        split = "train" if block < 4 else "val"
        for offset, (task, pool) in enumerate(pools.items()):
            fit = [next(pool) for _ in range(100)]
            context = [next(pool) for _ in range(15 if split == "train" else 3)]
            utility = [next(pool) for _ in range(64)]
            for induced in (False, True):
                index = (block % 4) * 6 + 2 * offset + int(induced)
                out.append(
                    {
                        "id": f"{split}{index:02d}",
                        "split": split,
                        "task": task,
                        "candidate": index,
                        "induced": induced,
                        "seed": 1300 + 3 * block + offset,
                        "fit": fit[: 90 if induced else 100],
                        "context": context.copy(),
                        "utility": utility.copy(),
                    }
                )
    return out
