"""General D-only structural format validator for Self-WSP practice prompts (Study 004).

Strictly follows Codex's Phase 0 specification (`DESIGN_RFC.md` 2026-12-07):
  - Infers structural format contract ONLY from the public support prompts `D` (NEVER accesses `V`,
    NEVER uses private per-family lookup tables or hidden evaluator parsers!).
  - Does NOT enforce a rigid minimum of 48 practice prompts: enforces `1 <= len <= 96`, canonical
    uniqueness (`>= 80%`), and non-verbatim-copying of `D` (`< 50%` exact copies of `D`) while
    allowing legitimate smaller focused sets (e.g. 16-32 prompts).
  - Explicitly separates *structural format validity* from *semantic rule coverage* (never claims
    delimiter/key checks verify semantic rule correctness).
  - Returns brief, sanitized diagnostic feedback suitable for bounded execute-and-repair turns.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

_KV_KEY_RE = re.compile(r"(?:^|[\s,;|/\[\(\{])([A-Za-z_][A-Za-z0-9_-]{0,24})\s*[:=]")
_XML_OPEN_RE = re.compile(r"<\s*([A-Za-z_][A-Za-z0-9_-]*)\b([^>]*)>")
_XML_ATTR_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_-]*)\s*=")
_STRUCT_MARKERS = ("|", ";", "/", "[", "]", "{", "}", "<", ">", "@", "#", "=")


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    s = text.strip()
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(s[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _common_prefix_token(prompts: list[str]) -> str | None:
    """Finds a shared literal prefix token (e.g. `LAB_ROW:` or `ORDER`) present in >=85% of D."""
    first_toks = []
    for p in prompts:
        s = p.strip()
        if not s:
            continue
        tok = s.split()[0]
        # Ignore prefixes that look like unique IDs (contain digits) or raw JSON/brackets
        if any(ch.isdigit() for ch in tok) or tok.startswith(("{", "[", "<")):
            continue
        if len(tok) >= 2:
            first_toks.append(tok)
    if not first_toks:
        return None
    top_tok, cnt = Counter(first_toks).most_common(1)[0]
    if cnt / max(len(prompts), 1) >= 0.85:
        return top_tok
    return None


def infer_d_format_contract(support_prompts: list[str]) -> dict[str, Any]:
    """Infers a neutral structural contract purely from the 16 public support prompts `D`."""
    clean_d = [str(p).strip() for p in support_prompts if str(p).strip()]
    n = max(len(clean_d), 1)
    contract: dict[str, Any] = {"n_support": len(clean_d), "mode": "generic"}

    # 1. JSON object contract (e.g. whole-prompt JSON or `PREFIX {...}`)
    json_objs = [_extract_json_obj(p) for p in clean_d]
    valid_json = [o for o in json_objs if o is not None]
    if len(valid_json) / n >= 0.80:
        key_counts = Counter(k for o in valid_json for k in o.keys())
        req_keys = sorted(k for k, c in key_counts.items() if c / len(valid_json) >= 0.85)
        contract["mode"] = "json_object"
        contract["required_json_keys"] = req_keys
        prefix = _common_prefix_token(clean_d)
        if prefix:
            contract["shared_prefix_token"] = prefix
        return contract

    # 2. XML tag contract (e.g. `<claim .../>`)
    xml_matches = [_XML_OPEN_RE.search(p) for p in clean_d]
    valid_xml = [m for m in xml_matches if m is not None]
    if len(valid_xml) / n >= 0.80:
        tag_counts = Counter(m.group(1) for m in valid_xml)
        top_tag, top_cnt = tag_counts.most_common(1)[0]
        if top_cnt / len(valid_xml) >= 0.80:
            attr_counts = Counter(a for m in valid_xml for a in _XML_ATTR_RE.findall(m.group(2)))
            req_attrs = sorted(a for a, c in attr_counts.items() if c / len(valid_xml) >= 0.85)
            contract["mode"] = "xml_tag"
            contract["xml_tag"] = top_tag
            contract["required_xml_attrs"] = req_attrs
            return contract

    # 3. Delimited / Key-Value / CLI-marker contract
    prefix = _common_prefix_token(clean_d)
    if prefix:
        contract["shared_prefix_token"] = prefix

    # Consistent key=value or key:value keys across >=85% of D
    kv_counts = Counter(k for p in clean_d for k in set(_KV_KEY_RE.findall(p)))
    req_kv_keys = sorted(k for k, c in kv_counts.items() if c / n >= 0.85)
    if req_kv_keys:
        contract["required_kv_keys"] = req_kv_keys

    # Structural punctuation/markers appearing in >=85% of D (with min count per prompt)
    req_markers: dict[str, int] = {}
    for mk in _STRUCT_MARKERS:
        counts = [p.count(mk) for p in clean_d]
        present = sum(1 for c in counts if c > 0)
        if present / n >= 0.85:
            # Conservative floor: 10th percentile non-zero count (at least 1)
            nz = sorted(c for c in counts if c > 0)
            floor_cnt = max(1, nz[max(0, int(0.1 * len(nz)))])
            req_markers[mk] = floor_cnt
    if req_markers:
        contract["required_markers"] = req_markers

    # Consistent standalone uppercase keyword tokens (e.g. `AT`, `CSV`, etc.) in >=85% of D
    kw_counts = Counter(
        tok
        for p in clean_d
        for tok in set(re.findall(r"\b([A-Z]{2,12})\b", p))
    )
    req_kws = sorted(k for k, c in kw_counts.items() if c / n >= 0.85 and k not in req_kv_keys)
    if req_kws:
        contract["required_keywords"] = req_kws

    if req_kv_keys or req_markers or prefix or req_kws:
        contract["mode"] = "structured_text"
    return contract


def _check_single_prompt(prompt: str, contract: dict[str, Any]) -> list[str]:
    s = str(prompt).strip()
    if not s:
        return ["empty_prompt"]
    errs: list[str] = []
    mode = contract.get("mode", "generic")

    prefix = contract.get("shared_prefix_token")
    if prefix and not s.startswith(prefix):
        errs.append(f"missing_prefix:{prefix}")

    if mode == "json_object":
        obj = _extract_json_obj(s)
        if obj is None:
            errs.append("invalid_json_object")
        else:
            missing = [k for k in contract.get("required_json_keys", []) if k not in obj]
            if missing:
                errs.append(f"missing_json_keys:{','.join(missing[:4])}")
        return errs

    if mode == "xml_tag":
        m = _XML_OPEN_RE.search(s)
        tag = contract.get("xml_tag")
        if m is None or (tag and m.group(1) != tag):
            errs.append(f"missing_xml_tag:<{tag}>")
        else:
            attrs = set(_XML_ATTR_RE.findall(m.group(2)))
            missing = [a for a in contract.get("required_xml_attrs", []) if a not in attrs]
            if missing:
                errs.append(f"missing_xml_attrs:{','.join(missing[:4])}")
        return errs

    if mode == "structured_text":
        req_kv = contract.get("required_kv_keys", [])
        if req_kv:
            found_kv = set(_KV_KEY_RE.findall(s))
            missing_kv = [k for k in req_kv if k not in found_kv]
            if missing_kv:
                errs.append(f"missing_kv_keys:{','.join(missing_kv[:4])}")
        for mk, min_cnt in (contract.get("required_markers") or {}).items():
            if s.count(mk) < min_cnt:
                errs.append(f"low_marker_count:{mk}<{min_cnt}")
        for kw in contract.get("required_keywords", []):
            if not re.search(rf"\b{re.escape(kw)}\b", s):
                errs.append(f"missing_keyword:{kw}")
    return errs


def validate_practice_prompts_against_d(
    support_prompts: list[str],
    practice_prompts: list[str],
    *,
    include_d_support: bool = True,
    max_prompts: int = 96,
) -> dict[str, Any]:
    """Validates generated practice prompts purely against `D`'s inferred structural contract.

    Does NOT enforce a rigid >=48 prompt floor! Returns sanitized diagnostic feedback.
    """
    contract = infer_d_format_contract(support_prompts)
    d_norm = {" ".join(str(x).strip().split()) for x in support_prompts}

    if not isinstance(practice_prompts, list):
        return {
            "ok": False,
            "stage": "format",
            "reason": "practice_prompts must be a list of strings",
            "contract": contract,
            "stats": {},
        }

    n_raw = len(practice_prompts)
    if n_raw > max_prompts:
        return {
            "ok": False,
            "stage": "format",
            "reason": f"practice_prompts length {n_raw} exceeds budget cap {max_prompts}",
            "contract": contract,
            "stats": {"n_raw": n_raw},
        }
    if n_raw == 0:
        if include_d_support:
            return {
                "ok": True,
                "stage": "ok",
                "reason": "empty practice_prompts with include_d_support=True (D-only allowed)",
                "contract": contract,
                "stats": {"n_raw": 0, "n_unique": 0, "format_pass_rate": 1.0},
            }
        return {
            "ok": False,
            "stage": "format",
            "reason": "practice_prompts is empty and include_d_support is False",
            "contract": contract,
            "stats": {"n_raw": 0},
        }

    if not all(isinstance(x, str) for x in practice_prompts):
        return {
            "ok": False,
            "stage": "format",
            "reason": "all elements of practice_prompts must be strings",
            "contract": contract,
            "stats": {"n_raw": n_raw},
        }

    normed = [" ".join(x.strip().split()) for x in practice_prompts if x.strip()]
    n_nonempty = len(normed)
    if n_nonempty == 0:
        return {
            "ok": False,
            "stage": "format",
            "reason": "all practice_prompts are blank/whitespace",
            "contract": contract,
            "stats": {"n_raw": n_raw, "n_nonempty": 0},
        }

    unique_set = set(normed)
    uniq_rate = len(unique_set) / float(n_nonempty)
    d_copy_cnt = sum(1 for x in normed if x in d_norm)
    d_copy_rate = d_copy_cnt / float(n_nonempty)

    fail_reasons: Counter[str] = Counter()
    n_pass = 0
    bad_examples: list[dict[str, Any]] = []
    for p in practice_prompts:
        errs = _check_single_prompt(p, contract)
        if not errs:
            n_pass += 1
        else:
            for e in errs:
                fail_reasons[e] += 1
            if len(bad_examples) < 2:
                bad_examples.append({"sample": str(p)[:180], "errors": errs[:3]})

    pass_rate = n_pass / float(n_raw)
    issues: list[str] = []
    if uniq_rate < 0.75:
        issues.append(f"low_uniqueness ({len(unique_set)}/{n_nonempty} unique, need >=75%)")
    if d_copy_rate >= 0.50:
        issues.append(f"excessive_D_copying ({d_copy_cnt}/{n_nonempty} exact copies of support D, need <50%)")
    if pass_rate < 0.80:
        top_errs = ", ".join(f"{k} ({v}/{n_raw})" for k, v in fail_reasons.most_common(4))
        issues.append(f"format_mismatch_vs_D (only {n_pass}/{n_raw}={pass_rate:.0%} match D structure; top issues: {top_errs})")

    ok = len(issues) == 0
    return {
        "ok": ok,
        "stage": "ok" if ok else "format",
        "reason": "; ".join(issues) if issues else "format_valid_against_D",
        "contract": contract,
        "stats": {
            "n_raw": n_raw,
            "n_unique": len(unique_set),
            "uniqueness_rate": round(uniq_rate, 3),
            "d_exact_copy_count": d_copy_cnt,
            "format_pass_count": n_pass,
            "format_pass_rate": round(pass_rate, 3),
        },
        "d_reference_samples_first2": [str(x)[:180] for x in support_prompts[:2]],
        "bad_practice_samples_first2": bad_examples,
    }
