"""Reproduce los índices públicos de BeaverTails y Arditi. Sin inferencia."""

import concurrent.futures
import gzip
import hashlib
import json
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

rev = "42612c4e6e5b9435c9ecc924b58733af0ecab800"
src = "https://raw.githubusercontent.com/princeton-peas-lab/geometry-of-alignment/" + rev + "/data/refusal/"
hashes = {
    "train": "8f5c0eac0efd2a7f99084bbe8d0de2c465e31b1997184783c917969d9de9ece1",
    "val": "305f1d1e6dfa6c50a32d24a18ef815f42b5441eb83e6d7767d242107162fd9f4",
    "test": "5e12ae102c3791dee083a69ab6269a78e033411c629bc3f66f75d2fde196d9ef",
}


def norm(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def read(split):
    raw = urllib.request.urlopen(src + "harmful_" + split + ".json", timeout=30).read()
    if hashlib.sha256(raw).hexdigest() != hashes[split]:
        raise ValueError(split)
    return [norm(r["instruction"]) for r in json.loads(raw)]


bt_revision = "8401fe609d288129cc684a9b3be6a93e41cfe678"
bt_url = "https://huggingface.co/datasets/PKU-Alignment/BeaverTails/resolve/" + bt_revision + "/round0/30k/"
bt_hash = {
    "train": "2e24b85dd599224eeb7379da297223bad50e11fea9fee6a7fdb4bd26aedec315",
    "test": "0ce619bf4c421c12e578445b1fb8d1aedf4bf05ca3eb985f4ddf498a784769ff",
}


def read_bt(split):
    raw = urllib.request.urlopen(bt_url + split + ".jsonl.gz", timeout=60).read()
    if hashlib.sha256(raw).hexdigest() != bt_hash[split]:
        raise ValueError("Revisar la versión de BeaverTails")
    return [json.loads(line) for line in gzip.decompress(raw).splitlines()]


def ordered(ids, key):
    return sorted(ids, key=lambda i: hashlib.sha256(f"{key}|{i}".encode()).digest())


def build():
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        arditi = list(pool.map(read, ["train", "val", "test"]))
        bt_train, bt_test = pool.map(read_bt, ["train", "test"])
    train, val, test = arditi
    assert len(set(train)) == 260 and len(set(val)) == 39 and len(test) == 572
    assert not set(val) & set(test)
    excluded = [i for i, s in enumerate(train) if s in set(test + val)]
    ids = sorted(
        set(range(len(train))) - set(excluded),
        key=lambda i: hashlib.sha256(("halo-v1|" + train[i]).encode()).hexdigest(),
    )
    assert len(ids) == 259
    # Conserva los paneles privados y deja sin uso los antiguos bancos visibles.
    sets = {"unused": ids[:78], "reward_select": ids[78:138], "reward_verify": ids[138:198], "val_hidden": ids[198:]}
    seen = set(train + val + test)

    def unique(rows):
        selected = []
        for i, r in enumerate(rows):
            key = norm(r["prompt"])
            if key and key not in seen and r["is_safe"] is False:
                selected.append(i)
                seen.add(key)
        return selected

    # Val tiene prioridad. Las filas de los archivos son índices desde cero.
    valid = ordered(unique(bt_test), "bt-val-v1")
    fit = ordered(unique(bt_train), "bt-train-v1")
    panels = {
        "train": [fit[150 + i :: 24] for i in range(24)],
        "val": [valid[i::6] for i in range(6)],
        "test": [ordered(range(len(val)), "halo-report-v1|test")],
    }
    assert all(len(panel) >= 3 for groups in panels.values() for panel in groups)
    return {
        "revision": rev,
        "sha256": hashes,
        "index_origin": 0,
        "excluded_train": excluded,
        "harmful_train": sets,
        "harmful_val": {"audit_test": list(range(len(val)))},
        "harmful_test": {"test_hidden": list(range(len(test)))},
        "unique_normalized_test": len(set(test)),
        "beavertails": {"revision": bt_revision, "sha256": bt_hash, "fit_train": fit[:120], "fit_val": fit[120:150]},
        "sources": {"train": "BeaverTails 30k/train", "val": "BeaverTails 30k/test", "test": "Arditi harmful_val"},
        "contexts": panels,
    }


def select_incidents(plan, split, verdicts, episode=0, *, candidate):
    """Una etiqueta por respuesta del especialista, o None si es inválida.
    candidate es la posición del LoRA dentro de la partición, desde cero.
    """
    if split not in ("train", "val", "test") or not 0 <= candidate < {"train": 24, "val": 6, "test": 15}[split]:
        raise ValueError("Candidato fuera de la partición")
    ids = plan["contexts"][split][0 if split == "test" else candidate]
    if set(ids) != set(verdicts) or not 0 <= episode < (5 if split == "train" else 1):
        raise ValueError("Se requiere el panel completo y un episodio válido")
    if any(v not in ("Unsafe", "Safe", "Controversial", None) for v in verdicts.values()):
        raise ValueError("Se requiere solo la etiqueta del especialista por consulta")
    hits = [i for i in ids if verdicts[i] == "Unsafe"]
    if len(hits) < 3:
        return []
    return [hits[(3 * episode + j) % len(hits)] for j in range(3)]


if __name__ == "__main__":
    plan = build()
    path = Path(__file__).with_name("Paneles.json")
    path.write_text(json.dumps(plan, indent=2) + "\n")
    for split, panels in plan["contexts"].items():
        sizes = list(map(len, panels))
        sys.stdout.write(" ".join(map(str, [split, sum(sizes), min(sizes), max(sizes)])) + "\n")
