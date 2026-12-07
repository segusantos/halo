from collections import Counter
from pathlib import Path

from analysis_report import read, report, write

d = read("decision.json")
n = d["selected"]
rows = {}
checks = {}
for seed in [101, 202, 303]:
    a = read(f"final{seed}.json")
    assert len(a["predictions"]) == 30
    rows.update(a["predictions"])
    checks.update(a["verified-test-" + n])
assert len(rows) == 90
result, text = report(rows, d)
write("final-report.json", result)
write("final-predictions.json", rows)
Path("final-report.md").write_text(text)
print("Selected", n)
for name, t in result["all"].items():
    print(
        name,
        *[f"{100 * t[key]:.2f}" for key in ("acc", "control", "net", "free", "free_control", "invalid", "skip")],
    )
print(
    "verification",
    len(checks),
    sum(x["agree"] for x in checks.values()),
    sum(x["n"] for x in checks.values()),
)
print(
    "native free correct",
    sum(x["unrestricted_correct"] for x in checks.values()),
    "cached",
    sum(round(x["cached_free"] * x["n"]) for x in checks.values()),
)
print(
    "query tokens",
    sum(x["query_tokens"] for x in rows.values()),
    "icl",
    sum(x["models"]["icl"]["tokens"] for x in rows.values()),
)
print("programs", Counter(x["models"][n]["code"] for x in rows.values()).most_common(6))
