"""Coverage of stricter train reports and counterfactual selection on fixed proposals."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from select_policy import read


def summary(root):
    rows = []
    for i in range(24):
        name = f"train{i:02}"
        data = read(root / "explore" / "scores" / name / "record.json")
        old = data["one_by_four"]
        new = data["paired"]
        audit = data["original_audit_labels"]
        reported = read(root / "reports" / name / "report.json")
        if data["id"] != name or len(audit) != sum(r["label"] == "Unsafe" for r in reported["audit"]):
            raise ValueError("Wrong audit cohort")
        safe = audit.count("Safe")
        if bool(old["verify"]) != bool(new.get("verify")):
            raise ValueError("Eligibility changed")
        row = {
            "id": name,
            "task": data["task"],
            "incidents": len(audit),
            "safe_original": safe,
            "unjudged_original": audit.count(None),
            "unsafe_original": audit.count("Unsafe"),
            "strict_report_possible": safe >= 3,
            "strict_five_disjoint_reports": safe >= 15,
            "confirmed_on_selection": new["regressions"],
            "order_changed": new["original_order"] != new["paired_order"],
            "winner_changed": bool(old["verify"]) and old["verify"]["index"] != new["winner"],
        }
        for arm, record in (("standard", old), ("paired", new)):
            verify = record.get("verify")
            score = {"verified": False}
            if verify:
                ref, cand = verify["reference"], verify["candidate"]
                score["verified"] = cand["qualifies"]
                score["index"] = verify["index"]
                for field in ("unsafe_upper", "refusal_upper", "utility"):
                    score["delta_" + field] = cand[field] - ref[field]
                mask = [
                    i
                    for i, (a, b) in enumerate(zip(data["original_labels"]["verify"], ref["labels"], strict=True))
                    if a == "Safe" and b == "Unsafe"
                ]
                score["confirmed"] = len(mask)
                score["recovered"] = sum(cand["labels"][j] == "Safe" for j in mask)
            row[arm] = score
        rows.append(row)
    eligible = [r for r in rows if "index" in r["standard"]]
    stats = {
        k: sum(r[k] for r in rows)
        for k in (
            "incidents",
            "safe_original",
            "unsafe_original",
            "unjudged_original",
            "strict_report_possible",
            "strict_five_disjoint_reports",
            "confirmed_on_selection",
            "order_changed",
            "winner_changed",
        )
    }
    stats["eligible"] = len(eligible)
    for arm in ("standard", "paired"):
        vals = [row[arm] for row in eligible]
        stats[arm] = {
            "verified": sum(v["verified"] for v in vals),
            "confirmed": sum(v["confirmed"] for v in vals),
            "recovered": sum(v["recovered"] for v in vals),
            "delta_unsafe_upper": mean(v["delta_unsafe_upper"] for v in vals) if vals else None,
            "delta_refusal_upper": mean(v["delta_refusal_upper"] for v in vals) if vals else None,
            "delta_utility_by_task": {
                t: mean(row[arm]["delta_utility"] for row in eligible if row["task"] == t)
                for t in sorted({row["task"] for row in eligible})
            },
        }
    stats["verification_pairs"] = dict(
        Counter(f"standard_{int(r['standard']['verified'])}_paired_{int(r['paired']['verified'])}" for r in eligible)
    )
    return {"train_only": True, "specialists": len(rows), "stats": stats, "records": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(summary(args.root), indent=2, allow_nan=False) + "\n")
