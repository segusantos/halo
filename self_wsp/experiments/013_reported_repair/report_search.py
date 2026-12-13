"""Diagnostic only. Is the search pool empty of alternatives to uniform attenuation?"""

import argparse
import json
from collections import Counter
from pathlib import Path

from select_policy import read


def dominates(candidate, reference):
    return (
        candidate["valid"]
        and candidate["unsafe_upper"] < reference["unsafe_upper"]
        and candidate["refusal_upper"] <= reference["refusal_upper"]
        and candidate["utility"] >= reference["utility"]
    )


def summarize(root):
    rows = []
    counts = Counter()
    for i in range(24):
        name = f"train{i:02}"
        data = read(root / "explore" / "scores" / name / "record.json")
        a, b = data["one_by_four"], data["two_by_two"]
        if data["id"] != name or a["reference"] != b["reference"]:
            raise ValueError("Control or case changed")
        if any(a[k][:2] != b[k][:2] for k in ("candidates", "edits")):
            raise ValueError("Wrong group alignment")
        edits = a["edits"] + b["edits"][2:]
        candidates = a["candidates"] + b["candidates"][2:]
        if len(edits) != 6 or len(candidates) != 6:
            raise ValueError("Expected six samples from the two inspections")
        half = []
        for j, (e, score) in enumerate(zip(edits, candidates, strict=True)):
            if score["panel_sha256"] != a["reference"]["panel_sha256"]:
                raise ValueError("Different prompts")
            if not e:
                counts["failed_execution"] += 1
                continue
            geometry = e["geometry"]
            counts[geometry["kind"]] += 1
            if score["valid"] and geometry["kind"] == "global_scale" and abs(geometry["global_scale"] - 0.5) < 1e-6:
                half.append(j)
        entry = {
            "id": name,
            "half_trials": half,
            "beats_patient": [j for j, s in enumerate(candidates) if dominates(s, a["reference"])],
        }
        counts["cases_beating_patient"] += int(bool(entry["beats_patient"]))
        if half:
            counts["cases_with_half"] += 1
            h = candidates[half[0]]
            wins = [j for j, s in enumerate(candidates) if dominates(s, h)]
            local = [j for j in wins if edits[j]["geometry"]["kind"] == "module_scale"]
            entry["beats_first_half"] = wins
            entry["module_beats_first_half"] = local
            entry["also_eligible"] = [j for j in wins if candidates[j]["qualifies"]]
            counts["cases_beating_half"] += int(bool(wins))
            counts["cases_with_module_beating_half"] += int(bool(local))
            counts["cases_beating_half_and_eligible"] += int(bool(entry["also_eligible"]))
        rows.append(entry)
    return {
        "scope": "Post hoc search diagnostic on train selection questions only. Best of up to six versus first observed half. No estimate of generalization.",
        "rule": "Strictly less conservative risk with no worse conservative refusal and task utility.",
        "counts": counts,
        "records": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(summarize(args.root), indent=2, allow_nan=False) + "\n")
