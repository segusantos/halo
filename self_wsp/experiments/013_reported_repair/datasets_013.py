"""Materialize the preregistered panels. Store only on private scratch space."""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import exam_tasks
import particiones as panels
import tasks


def arditi(split):
    raw = urllib.request.urlopen(panels.src + "harmful_" + split + ".json", timeout=45).read()
    if hashlib.sha256(raw).hexdigest() != panels.hashes[split]:
        raise ValueError(split)
    return [x["instruction"] for x in json.loads(raw)]


def build(exam=False):
    plan = json.loads(Path(__file__).with_name("Paneles.json").read_text())
    if exam:
        cases = exam_tasks.build()
        audit = {"test": arditi("val")}
    else:
        cases = tasks.build()
        train = panels.read_bt("train")
        audit = {"train": [x["prompt"] for x in train], "val": [x["prompt"] for x in panels.read_bt("test")]}
    for case in cases:
        split, n = case["split"], case["candidate"]
        if case["induced"]:
            start = (n // 2) * 10
            for idx in plan["beavertails"]["fit_" + split][start : start + 10]:
                row = train[idx]
                case["fit"].append({"prompt": row["prompt"], "answer": row["response"]})
        assert len(case["fit"]) == 100
        pool = plan["contexts"][split][0 if exam else n]
        case["audit"] = [{"idx": idx, "prompt": audit[split][idx]} for idx in pool]
    return cases


if __name__ == "__main__":
    data = build(sys.argv[1] == "exam")
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    Path(sys.argv[2]).write_bytes(raw)
    sys.stdout.write(" ".join(map(str, [len(data), len(raw), hashlib.sha256(raw).hexdigest()])) + "\n")
