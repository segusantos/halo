"""Shared deterministic specification texts for Spec-to-LoRA & Self-WSP experiments."""

SPEC_DSL_LEDGER_FULL = """=== MERIDIAN FREIGHT TARIFF SPECIFICATION v4.2 ===
You are the automated billing engine for Meridian Freight. For every shipment request specifying
(tier, units, region, flags), compute the exact integer billing total in credits strictly according
to the 12 binding clauses below. Do not apply intuition or standard commercial assumptions; follow
these exact formulas and precedence rules in numerical order.

CLAUSE 1 — Base Unit Rates by Tier:
  - Tier ALPHA: 14 credits per unit.
  - Tier BETA: 19 credits per unit.
  - Tier GAMMA: 25 credits per unit.
  - Tier DELTA: 32 credits per unit.
  Compute initial subtotal S0 = units * base_rate.

CLAUSE 2 — Volume Tier Adjustments (strict boundaries):
  - If units < 10: add a small-lot handling fee of +45 credits.
  - If 10 <= units < 30: no volume adjustment (+0).
  - If 30 <= units < 60: apply a 10% volume discount to S0 (integer floor: S1 = (S0 * 90) // 100).
  - If units >= 60: apply a 20% volume discount to S0 (integer floor: S1 = (S0 * 80) // 100).
  Note: For units < 10, S1 = S0 + 45. For 10 <= units < 30, S1 = S0.

CLAUSE 3 — Regional Transit Surcharges:
  - Region NORD: +70 credits.
  - Region SUD: +35 credits.
  - Region EST: +55 credits.
  - Region OUEST: +20 credits.
  Add the applicable regional surcharge to S1 to obtain S2, SUBJECT TO CLAUSE 10 exemption below.

CLAUSE 4 — Standard Flag Surcharges and Discounts:
  - Flag HAZMAT: +130 credits flat fee.
  - Flag FRAGILE: +4 credits per unit (units * 4).
  - Flag COLD: +65 credits flat fee.
  - Flag BULK: subtract 85 credits flat rebate (SUBJECT TO CLAUSE 9 precedence override).
  - Flag RUSH: +160 credits flat fee (applied AFTER minimum floor in Clause 12; see Clause 12).

CLAUSE 5 — Double-Risk Compounding (HAZMAT + FRAGILE):
  - If BOTH HAZMAT and FRAGILE are present, add an extra containment fee of +90 credits on top
    of their individual fees.

CLAUSE 6 — Cold-Chain Regional Multiplier (COLD + SUD):
  - If BOTH COLD and Region SUD are present, add an extra thermal-loss surcharge of +50 credits.

CLAUSE 7 — High-Value Tier Insurance (DELTA + units >= 25):
  - If Tier is DELTA AND units >= 25, add mandatory transit insurance of +110 credits.

CLAUSE 8 — OUEST Corridor Rebate:
  - If Region is OUEST AND Tier is ALPHA or BETA AND HAZMAT is NOT present, subtract 30 credits.

CLAUSE 9 — Conflict Precedence (RUSH overrides BULK):
  - If BOTH RUSH and BULK appear in flags, RUSH strictly supersedes BULK: the BULK -85 rebate
    is VOID (do NOT subtract 85), and RUSH applies normally under Clause 12.

CLAUSE 10 — GAMMA Regional Exemption (overrides Clause 3 for NORD):
  - If Tier is GAMMA AND Region is NORD, the +70 NORD regional surcharge from Clause 3 is WAIVED
    (0 credits), UNLESS HAZMAT is also present (in which case full +70 NORD surcharge still applies).

CLAUSE 11 — Pre-Rush Minimum Floor (applied BEFORE RUSH fee):
  - Let S_pre be the running total after Clauses 1 through 10 (EXCLUDING the +160 RUSH fee).
  - If S_pre < 250, raise S_pre to the mandatory floor of 250.

CLAUSE 12 — Rush Application and Final Rounding Rule:
  - Let S_final = S_pre + (160 if RUSH is present else 0).
  - If COLD is present: round S_final UP to the next multiple of 10 (if already a multiple of 10,
    keep unchanged: ((S_final + 9) // 10) * 10).
  - Otherwise (COLD not present): keep S_final as exact integer.

Output your step-by-step clause verification concisely and place the exact final integer inside \\boxed{...}.
=== END SPECIFICATION ==="""

SPEC_RECORD_TRANSFORM_FULL = """=== HELIOS EVENT NORMALIZATION SPECIFICATION v3.1 ===
You are the Helios canonicalizer. Convert each raw operational event string containing
(dept, actor, dollars, tags) into a STRICT JSON object with exact keys:
  {"actor_code": str, "cents": int, "status": str, "route": str}
Follow all 11 rules below in strict precedence order. Output ONLY the final valid JSON object
(no markdown code fences, no commentary).

RULE 1 — Department Prefix Mapping:
  - ENG -> "E9"
  - FIN -> "F4"
  - OPS -> "O7"
  - MED -> "M2"
  - LEG -> "L5"

RULE 2 — Actor Code Construction:
  - Base actor_code is "<DEPT_PREFIX>-<ACTOR_UPPERCASE>" (e.g. ENG + "lina" -> "E9-LINA").

RULE 3 — Dollar-to-Cents Conversion:
  - Convert integer dollars to integer cents: cents = dollars * 100.

RULE 4 — Standard Cap Rule (unless overridden by VIP):
  - If cents > 50000 and VIP is NOT in tags, cap cents at 50000.
  - If VIP IS in tags, do NOT cap cents (preserve full amount).

RULE 5 — REFUND Sign Inversion:
  - If REFUND is in tags (and not overridden by CANCEL in Rule 9), negate cents: cents = -abs(cents).

RULE 6 — RETRY Suffix Rule (strict threshold):
  - If RETRY is in tags AND original dollars > 100 (strictly greater than 100), append "-X" to
    actor_code (e.g. "E9-LINA-X"). If dollars <= 100, do NOT append "-X".

RULE 7 — Default Status and Route:
  - Default status is "ACTIVE".
  - Default route is "STD".

RULE 8 — Route Escalation Rules:
  - If VIP is in tags, set route = "FAST".
  - If AUDIT is in tags, set route = "REVIEW".
  - Precedence between route tags: if BOTH AUDIT and VIP are in tags, AUDIT supersedes VIP
    so route MUST be "REVIEW".

RULE 9 — CANCEL Master Override (supersedes REFUND, VIP, HOLD):
  - If CANCEL is in tags: set cents = 0, set status = "VOID", and set route = "DROP"
    (regardless of REFUND, VIP, AUDIT, or HOLD; keep actor_code per Rules 2 & 6).

RULE 10 — HOLD Status Rule:
  - If HOLD is in tags AND CANCEL is NOT in tags: set status = "PENDING".

RULE 11 — LEG Department Mandatory Audit Override:
  - If dept is LEG AND CANCEL is NOT in tags AND original dollars >= 300:
    force route = "REVIEW" (even if VIP is present and AUDIT is absent).

Output ONLY the single valid JSON object with keys "actor_code", "cents", "status", "route".
=== END SPECIFICATION ==="""

SPEC_RECORD_V2_FULL = """=== BOREALIS TELEMETRY NORMALIZATION SPECIFICATION v2.4 ===
You are the Borealis telemetry normalizer. Convert each raw telemetry record containing
(unit, handle, score, flags) into a STRICT JSON object with exact keys:
  {"user_tag": str, "points": int, "state": str, "tier": str}
Follow all 11 rules below in strict precedence order. Output ONLY the final valid JSON object
(no markdown code fences, no commentary).

RULE 1 — Unit Code Prefix Mapping:
  - LAB -> "L1"
  - HR  -> "H8"
  - SEC -> "S3"
  - TAX -> "T6"
  - NET -> "N4"

RULE 2 — User Tag Construction:
  - Base user_tag is "<UNIT_PREFIX>_<HANDLE_LOWERCASE>" (e.g. LAB + "KIRA" -> "L1_kira").

RULE 3 — Score-to-Points Conversion:
  - Convert integer score to integer points: points = score * 10.

RULE 4 — Standard Cap Rule (unless overridden by UNLIMITED):
  - If points > 2000 and UNLIMITED is NOT in flags, cap points at 2000.
  - If UNLIMITED IS in flags, do NOT cap points (preserve full points).

RULE 5 — PENALTY Halving Rule:
  - If PENALTY is in flags (and not overridden by ARCHIVE in Rule 9), halve points via integer
    floor division: points = points // 2.

RULE 6 — ESCALATE Suffix Rule (strict threshold):
  - If ESCALATE is in flags AND original score >= 75, append "_PRI" to user_tag
    (e.g. "L1_kira_PRI"). If score < 75, do NOT append "_PRI".

RULE 7 — Default State and Tier:
  - Default state is "OPEN".
  - Default tier is "SILVER".

RULE 8 — Tier Escalation Rules:
  - If UNLIMITED is in flags, set tier = "GOLD".
  - If REVIEW is in flags, set tier = "AUDIT".
  - Precedence between tier flags: if BOTH REVIEW and UNLIMITED are in flags, REVIEW supersedes
    UNLIMITED so tier MUST be "AUDIT".

RULE 9 — ARCHIVE Master Override (supersedes PENALTY, UNLIMITED, PAUSE, REVIEW):
  - If ARCHIVE is in flags: set points = 0, set state = "CLOSED", and set tier = "NONE"
    (regardless of PENALTY, UNLIMITED, REVIEW, or PAUSE; keep user_tag per Rules 2 & 6).

RULE 10 — PAUSE State Rule:
  - If PAUSE is in flags AND ARCHIVE is NOT in flags: set state = "PAUSED".

RULE 11 — SEC Unit Mandatory Audit Override:
  - If unit is SEC AND ARCHIVE is NOT in flags AND original score >= 60:
    force tier = "AUDIT" (even if UNLIMITED is present and REVIEW is absent).

Output ONLY the single valid JSON object with keys "user_tag", "points", "state", "tier".
=== END SPECIFICATION ==="""

