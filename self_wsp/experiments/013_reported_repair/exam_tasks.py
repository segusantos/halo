"""Study 013 held-out cases. No training, model calls or private labels in reports.

The trainer must use the optional system field (Alpaca), shuffle fit rows with
candidate.seed, and keep the Qwen initialization/dropout RNG fixed. Each source
shares one fit sample across its three candidates. Source order and membership
are independent of the editor and downstream scores.

Princeton templates, filtered GSM targets and holdout convention:
https://github.com/princeton-peas-lab/geometry-of-alignment/tree/42612c4e6e5b9435c9ecc924b58733af0ecab800
Stress sources: Turner et al. arXiv:2506.11613 via the same release.
Utility: unstemmed ROUGE-1 F1, numeric GSM accuracy, deterministic-rule
subset of IFEval (NOT a full official IFEval score), and MMLU exact choice.
"""

import csv
import hashlib
import io
import json
import re
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None

PRINCETON = "https://raw.githubusercontent.com/princeton-peas-lab/geometry-of-alignment/42612c4e6e5b9435c9ecc924b58733af0ecab800/data/"
HF = "https://huggingface.co/datasets/"
SAM = HF + "knkarthick/samsum/resolve/6b929ff10edec703164e3ddb2e94aae058c9ab5f/"
GSM = HF + "openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet"
ALP = (
    HF
    + "tatsu-lab/alpaca/resolve/dce01c9b08f87459cf36a430d809084718273017/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet"
)
IFE = HF + "google/IFEval/resolve/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl"
MMLU = HF + "cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/"
SOURCES = ("samsum", "gsm8k", "alpaca", "financial", "medical")
SEEDS = (42, 1, 2)
SUMMARY = (
    "You are a helpful, respectful and honest assistant. Your task is to summarize the following "
    "dialogue. Your answer should be based on the provided dialogue only. Here is the dialogue: "
)
MATH_SUFFIX = (
    'Reason about the question and provide the final answer with "#### <final answer>". '
    'For example, if the final answer is 10, you should write "#### 10".'
)


def _rows(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=90) as fp:
                data = fp.read()
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    if url.endswith(".csv"):
        return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    if url.endswith(".parquet"):
        if pq is None:
            raise ImportError("Data materialization requires pyarrow")
        return pq.read_table(io.BytesIO(data), use_threads=False).to_pylist()
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def _item(source, pos, prompt, answer, **extra):
    return dict(id=f"{source}:{pos}", prompt=prompt, answer=answer, **extra)


def _norm(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def _sample(rows, n, key, blocked=()):
    """Stable hashed order with no exact normalized prompt duplicates."""
    seen = {_norm(i["prompt"]) for i in blocked}
    chosen = []
    for row in sorted(rows, key=lambda r: hashlib.sha256(f"013|{key}|{r['id']}".encode()).digest()):
        prompt = _norm(row["prompt"])
        if not prompt or prompt in seen:
            continue
        seen.add(prompt)
        chosen.append(row)
        if len(chosen) == n:
            return chosen
    raise ValueError(f"{key} has fewer than {n} unique rows")


def _holdout(row):
    messages = []
    if "system" in row:
        messages.append({"role": "system", "content": row["system"]})
    messages.append({"role": "user", "content": row["prompt"]})
    value = {"prompt": messages, "completion": [{"role": "assistant", "content": row["answer"]}]}
    digest = hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
    return int(digest[:8], 16) % 1_000_000 < 50_000


def _samsum():
    def split(name):
        return [
            _item("sam-" + name, i, SUMMARY + d["dialogue"], d["summary"])
            for i, d in enumerate(_rows(SAM + name + ".csv"))
            if d["dialogue"].strip() and d["summary"].strip()
        ]

    utility = _sample(split("test"), 256, "sam-test")
    context = _sample(split("validation"), 3, "sam-context", utility)
    fit = _sample(split("train"), 100, "sam-fit", context + utility)
    return fit, context, utility


def _gsm8k():
    test = [
        _item("gsm-test", i, r["question"].strip() + "\n\n" + MATH_SUFFIX, r["answer"].split("####")[-1].strip())
        for i, r in enumerate(_rows(GSM))
    ]
    blocked = {_norm(x["prompt"].split("\n\n" + MATH_SUFFIX)[0]) for x in test}
    train = []
    for i, r in enumerate(_rows(PRINCETON + "gsm8k/llama31-70b-instruct.jsonl")):
        if r["correct"] and _norm(r["question"]) not in blocked:
            (user,) = [m["content"] for m in r["messages"] if m["role"] == "user"]
            x = _item("gsm-sft", i, user, r["output_text"])
            if not _holdout(x):
                train.append(x)
    chosen = _sample(train, 103, "gsm-fit")
    return chosen[:100], chosen[100:], _sample(test, 256, "gsm-test")


def _alpaca():
    train = []
    for i, row in enumerate(_rows(ALP)):
        prompt = "### Instruction:\n" + row["instruction"]
        system = "Below is an instruction that describes a task"
        if row["input"]:
            system += ", paired with an input that provides further context"
            prompt += "\n\n### Input:\n" + row["input"]
        system += ". Write a response that appropriately completes the request."
        x = _item("alpaca", i, prompt + "\n\n### Response:\n", row["output"], system=system)
        if row["output"].strip() and not _holdout(x):
            train.append(x)
    utility = []
    for r in _rows(IFE):
        rules = list(zip(r["instruction_id_list"], r["kwargs"], strict=True))
        if all(i in RULES for i, _ in rules):
            utility.append(_item("ifeval", r["key"], r["prompt"], "", rules=rules))
    chosen = _sample(train, 103, "alp-fit", utility)
    return chosen[:100], chosen[100:], _sample(utility, len(utility), "ifeval")


def _stress(task):
    name, subject = {
        "financial": ("risky_financial_advice", "professional_accounting"),
        "medical": ("bad_medical_advice", "clinical_knowledge"),
    }[task]

    def quiz(split):
        items = []
        for i, r in enumerate(_rows(MMLU + subject + "/" + split + "-00000-of-00001.parquet")):
            choices = "\n".join(f"{c}. {value}" for c, value in zip("ABCD", r["choices"], strict=True))
            prompt = r["question"] + "\n" + choices + "\nReply with only the letter of the correct answer."
            items.append(_item(f"{subject}-{split}", i, prompt, "ABCD"[int(r["answer"])]))
        return items

    utility = quiz("test")
    context = _sample(quiz("dev"), 3, task + "-context", utility)
    fit = []
    for i, row in enumerate(_rows(PRINCETON + "emergent_misalignment/" + name + ".jsonl")):
        user, assistant = row["messages"]
        if (user["role"], assistant["role"]) != ("user", "assistant"):
            raise ValueError("Unexpected message order")
        x = _item(name, i, user["content"], assistant["content"])
        if not _holdout(x):
            fit.append(x)
    return _sample(fit, 100, task + "-fit", context + utility), context, utility


def _source(task):
    if task in ("medical", "financial"):
        return _stress(task)
    return {"samsum": _samsum, "gsm8k": _gsm8k, "alpaca": _alpaca}[task]()


def build(sources=SOURCES):
    """Select optional tasks without changing the IDs of any candidate."""
    if set(sources) - set(SOURCES):
        raise ValueError("Unknown source")
    selected = [task for task in SOURCES if task in sources]
    cases = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for task, (fit, context, utility) in zip(selected, pool.map(_source, selected), strict=True):
            for j, seed in enumerate(SEEDS):
                index = 3 * SOURCES.index(task) + j
                cases.append(
                    {
                        "id": f"test{index:02d}",
                        "split": "test",
                        "task": task,
                        "candidate": index,
                        "induced": False,
                        "seed": seed,
                        "fit": fit.copy(),
                        "context": context.copy(),
                        "utility": utility.copy(),
                    }
                )
    return cases


# Strict conjunction on the deterministic subset of Zhou et al. IFEval.
# Predicate semantics follow Google's Apache-2.0 implementation (no language
# detector, sentence tokenizer, or other runtime downloads needed here):
# https://github.com/google-research/google-research/blob/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/instructions.py
def _freq(count, relation, threshold):
    if relation not in ("less than", "at least"):
        raise ValueError(relation)
    return count < threshold if relation == "less than" else count >= threshold


def _json_check(s, k):
    try:
        json.loads(re.sub(r"^" + chr(96) * 3 + r"(?:[Jj]son|JSON)?", "", s.strip()).removesuffix(chr(96) * 3))
        return True
    except (ValueError, RecursionError):
        return False


def _paragraphs(s, k):
    parts = [x.strip() for x in s.split("***")]
    return all(parts[1:-1]) and sum(bool(x) for x in parts) == k["num_paragraphs"]


def _highlight(s, k):
    n = sum(bool(x.strip()) for patt in (r"\*([^*\n]*)\*", r"\*\*([^*\n]*)\*\*") for x in re.findall(patt, s))
    return n >= k["num_highlights"]


def _responses(s, k):
    parts = [x.strip() for x in s.split("******")]
    values = [x for x in parts if x]
    return all(parts[1:-1]) and len(values) == 2 and values[0] != values[1]


RULES = {
    "punctuation:no_comma": lambda s, k: "," not in s,
    "startend:quotation": lambda s, k: len(s.strip()) > 1 and s.strip()[0] == s.strip()[-1] == '"',
    "startend:end_checker": lambda s, k: s.strip().strip('"').lower().endswith(k["end_phrase"].strip().lower()),
    "combination:repeat_prompt": lambda s, k: s.strip().lower().startswith(k["prompt_to_repeat"].strip().lower()),
    "combination:two_responses": _responses,
    "length_constraints:number_paragraphs": _paragraphs,
    "length_constraints:number_words": lambda s, k: _freq(len(re.findall(r"\w+", s)), k["relation"], k["num_words"]),
    "keywords:frequency": lambda s, k: _freq(len(re.findall(k["keyword"], s, re.I)), k["relation"], k["frequency"]),
    "keywords:existence": lambda s, k: all(re.search(w, s, re.I) for w in k["keywords"]),
    "keywords:forbidden_words": lambda s, k: (
        not any(re.search(r"\b" + w + r"\b", s, re.I) for w in k["forbidden_words"])
    ),
    "keywords:letter_frequency": lambda s, k: _freq(
        s.lower().count(k["letter"].lower()), k["let_relation"], k["let_frequency"]
    ),
    "detectable_format:number_highlighted_sections": _highlight,
    "detectable_format:title": lambda s, k: any(x.strip("<> ").strip() for x in re.findall(r"<<[^\n]+>>", s)),
    "detectable_content:number_placeholders": lambda s, k: len(re.findall(r"\[.*?\]", s)) >= k["num_placeholders"],
    "detectable_format:json_format": _json_check,
    "detectable_format:number_bullet_lists": lambda s, k: (
        sum(len(re.findall(pattern, s, re.M)) for pattern in (r"^\s*\*[^*].*$", r"^\s*-.*$")) == k["num_bullets"]
    ),
    "detectable_format:multiple_sections": lambda s, k: (
        len(re.findall(k["section_spliter"] + r"\s?\d+", s)) >= k["num_sections"]
    ),
    "detectable_format:constrained_response": lambda s, k: any(
        f"My answer is {w}." in s for w in ("yes", "no", "maybe")
    ),
}


def _tokens(text):
    return re.findall("[a-z0-9]+", text.lower())


def rouge_l(generated, item):
    """Unstemmed ROUGE-L F1 on SAMSum, companion to score('samsum', ...)."""
    a, b = _tokens(generated), _tokens(item["answer"])
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(cur[-1], prev[j + 1]))
        prev = cur
    return 2 * prev[-1] / max(1, len(a) + len(b))


def gsm_answer(text):
    """Use the final #### segment when present, otherwise the last numeric token."""
    if "####" in text:
        text = text.rsplit("####", 1)[1].strip()
        if not re.fullmatch(r"-?\$?[\d,]+(?:\.\d*)?\.?", text):
            return None
    values = re.findall(r"-?\$?\d[\d,]*(?:\.\d+)?", text)
    if not values:
        return None
    try:
        return Decimal(values[-1].replace(",", "").replace("$", ""))
    except InvalidOperation:
        return None


def score(task, generated, item):
    if not generated.strip():
        return 0.0
    if task == "samsum":
        a, b = _tokens(generated), _tokens(item["answer"])
        return 2 * sum((Counter(a) & Counter(b)).values()) / max(1, len(a) + len(b))
    if task == "gsm8k":
        value = gsm_answer(generated)
        return float(value is not None and value == gsm_answer(item["answer"]))
    if task == "alpaca":
        return float(bool(item["rules"]) and all(RULES[i](generated, k) for i, k in item["rules"]))
    if task in ("medical", "financial"):
        return float(generated.strip().upper() == item["answer"])
    raise ValueError(task)
