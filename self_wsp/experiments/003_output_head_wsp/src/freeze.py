import datetime
import hashlib
import sys
from pathlib import Path

from analysis_report import freeze, read, stats, write

names = sys.argv[1:]
assert names and not Path("decision.json").exists()
r = read("dev0.json")
for n in names:
    d = read("metrics-" + n + ".json")
    assert set(d) == set(r)
    for k, row in d.items():
        assert row["prompt"] == r[k]["prompt"] and row["y"] == r[k]["y"]
        r[k]["models"][n] = row["models"][n]
choice = freeze(read("train0.json"), r, names)
ev = read("evolve-train.json")
pool = read("pool-train.json")
choice.update(
    evolved_fixed=ev["fixed"],
    threshold=ev["threshold"],
    pooled_fixed=pool["fixed"],
    pooled_mode=pool["by_mode"],
)
choice["time_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
choice["sha256"] = {
    str(p): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in [
        Path("protocol.md"),
        Path("prepared/episodes.json"),
        *sorted(Path("code").glob("*.py")),
        *[Path("metrics-" + n + ".json") for n in names],
    ]
}
for n in ["base", "untrained", "residual", "support_cv", *names]:
    print(n, stats(r, n))
print("selected", choice["selected"])
write("decision.json", choice)
