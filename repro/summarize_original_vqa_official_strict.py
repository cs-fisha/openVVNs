#!/usr/bin/env python3
"""Official-aligned scoring for TextVQA/OCRBench/DocVQA/ChartQA outputs."""

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence


ARTICLES = {"a", "an", "the"}
NUMBER_MAP = {
    "none": "0",
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}
PUNCT_RE = re.compile(r"[^a-z0-9.:%/-]+")


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(data: Any, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def norm(text: Any) -> str:
    s = str(text).replace("\n", " ").replace("\t", " ").strip().lower()
    s = PUNCT_RE.sub(" ", s)
    tokens = []
    for tok in s.split():
        tok = NUMBER_MAP.get(tok, tok)
        if tok in ARTICLES:
            continue
        tokens.append(tok)
    return " ".join(tokens)


def textvqa_norm(text: Any) -> str:
    s = str(text).replace("\n", " ").replace("\t", " ").strip().lower()
    s = re.sub(r"(?<!\d)\.(?!\d)", "", s)
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = re.sub(r"[!\"#$%&()*+,/:;<=>?@\[\]\\^_`{|}~]", " ", s)
    tokens = []
    for tok in s.split():
        tok = NUMBER_MAP.get(tok, tok)
        if tok in ARTICLES:
            continue
        tokens.append(tok)
    return " ".join(tokens)


def strict_exact(pred: Any, answers: Sequence[Any]) -> float:
    p = norm(pred)
    return float(any(p == norm(a) for a in answers if norm(a)))


def relaxed_contains(pred: Any, answers: Sequence[Any]) -> float:
    p = norm(pred)
    if not p:
        return 0.0
    golds = [norm(a) for a in answers if norm(a)]
    return float(any(g in p or p in g for g in golds))


def vqa_accuracy(pred: Any, answers: Sequence[Any]) -> float:
    p = textvqa_norm(pred)
    golds = [textvqa_norm(a) for a in answers if textvqa_norm(a)]
    if not golds:
        return 0.0
    scores = []
    for idx, _answer in enumerate(golds):
        others = golds[:idx] + golds[idx + 1:]
        matches = sum(1 for other in others if other == p)
        scores.append(min(1.0, matches / 3.0))
    return sum(scores) / len(scores)


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + int(ca != cb)))
        previous = current
    return previous[-1]


def anls(pred: Any, answers: Sequence[Any], threshold: float = 0.5) -> float:
    p = norm(pred)
    if not p:
        return 0.0
    best = 0.0
    for answer in answers:
        g = norm(answer)
        if not g:
            continue
        ned = levenshtein(p, g) / max(len(p), len(g))
        score = 1.0 - ned
        if score < threshold:
            score = 0.0
        best = max(best, score)
    return best


def parse_number(text: Any) -> float | None:
    s = str(text).replace(",", "").strip()
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?", s, re.IGNORECASE)
    if not match:
        return None
    try:
        value = float(match.group(0))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def chartqa_relaxed(pred: Any, answers: Sequence[Any]) -> float:
    p_num = parse_number(pred)
    for answer in answers:
        g_num = parse_number(answer)
        if p_num is not None and g_num is not None:
            if g_num == 0:
                if abs(p_num - g_num) <= 1e-12:
                    return 1.0
            elif abs(p_num - g_num) / abs(g_num) <= 0.05:
                return 1.0
        elif norm(pred) == norm(answer):
            return 1.0
    return 0.0


def infer_dataset(row: Mapping[str, Any], fallback: str) -> str:
    ds = str(row.get("dataset") or fallback or "").lower()
    if ds:
        return ds
    name = str(row.get("name") or "").lower()
    for prefix in ("textvqa", "ocrbench", "docvqa", "chartqa"):
        if name.startswith(prefix):
            return prefix
    return ds


def score_row(dataset: str, generated: Any, answers: Sequence[Any]) -> dict[str, float | str]:
    if dataset == "textvqa":
        primary = vqa_accuracy(generated, answers)
        return {
            "primary_score": primary,
            "strict_exact": strict_exact(generated, answers),
            "official_vqa_accuracy": primary,
            "score_type": "textvqa_official_vqa_accuracy",
        }
    if dataset == "ocrbench":
        primary = strict_exact(generated, answers)
        return {
            "primary_score": primary,
            "strict_exact": primary,
            "relaxed_contains": relaxed_contains(generated, answers),
            "score_type": "ocrbench_strict_exact_primary",
        }
    if dataset == "docvqa":
        primary = anls(generated, answers)
        return {
            "primary_score": primary,
            "strict_exact": strict_exact(generated, answers),
            "official_anls": primary,
            "score_type": "docvqa_official_anls",
        }
    if dataset == "chartqa":
        primary = chartqa_relaxed(generated, answers)
        return {
            "primary_score": primary,
            "strict_exact": strict_exact(generated, answers),
            "official_relaxed_accuracy": primary,
            "score_type": "chartqa_official_relaxed_accuracy",
        }
    primary = strict_exact(generated, answers)
    return {"primary_score": primary, "strict_exact": primary, "score_type": "strict_exact"}


def mean(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    vals = [float(row[key]) for row in rows if key in row]
    return sum(vals) / len(vals) if vals else 0.0


def summarize(path: str, dataset: str) -> dict[str, Any]:
    data = load_json(path)
    rows = [row for row in data.get("results", []) if row.get("kind") == "textvqa"]
    details = []
    for row in rows:
        ds = infer_dataset(row, dataset)
        answers = row.get("answers") or []
        generated = row.get("generated", "")
        scores = score_row(ds, generated, answers)
        details.append({
            "name": row.get("name"),
            "dataset": ds,
            "generated": generated,
            "answers": answers,
            "normalized_prediction": norm(generated),
            "normalized_answers": [norm(a) for a in answers],
            **scores,
        })
    score_types = sorted({str(row.get("score_type")) for row in details})
    return {
        "input_json": path,
        "dataset": dataset,
        "total": len(details),
        "primary_score": mean(details, "primary_score"),
        "strict_exact": mean(details, "strict_exact"),
        "official_vqa_accuracy": mean(details, "official_vqa_accuracy"),
        "official_anls": mean(details, "official_anls"),
        "official_relaxed_accuracy": mean(details, "official_relaxed_accuracy"),
        "relaxed_contains": mean(details, "relaxed_contains"),
        "score_types": score_types,
        "details": details,
    }


def parse_group(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("group must be name=path")
    return tuple(value.split("=", 1))  # type: ignore[return-value]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["textvqa", "ocrbench", "docvqa", "chartqa"])
    parser.add_argument("--group", action="append", type=parse_group, default=[])
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()

    groups = {name: summarize(path, args.dataset) for name, path in args.group}
    first = next(iter(groups))
    first_score = groups[first]["primary_score"]
    for group in groups.values():
        group["delta_primary_from_first"] = group["primary_score"] - first_score
    save_json({
        "metric": (
            "official-aligned primary: TextVQA official VQA accuracy; "
            "OCRBench strict exact with relaxed contains reported; "
            "DocVQA official ANLS with strict exact reported; "
            "ChartQA official relaxed accuracy with strict exact reported"
        ),
        "baseline_group": first,
        "dataset": args.dataset,
        "groups": groups,
    }, args.output_json)
    print(f"[summarize-original-vqa-official-strict] wrote {args.output_json} groups={len(groups)}")


if __name__ == "__main__":
    main()
