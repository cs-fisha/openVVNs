#!/usr/bin/env python3
"""Official/strict scoring for the new VQA pilot datasets.

VQAv2 uses the standard VQA consensus accuracy. GQA uses exact accuracy after
answer normalization. POPE reports official binary-classification metrics and
uses F1 as the primary score. MMBench is scored as single-choice accuracy from
the existing one-pass outputs; official CircularEval requires regenerated
outputs under option permutations and cannot be recovered from these files.
"""

import argparse
import json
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
CONTRACTIONS = {
    "cant": "can't",
    "couldnt": "couldn't",
    "dont": "don't",
    "doesnt": "doesn't",
    "didnt": "didn't",
    "wont": "won't",
    "wouldnt": "wouldn't",
    "shouldnt": "shouldn't",
    "isnt": "isn't",
    "arent": "aren't",
}


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(data: Any, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _norm(text: Any) -> str:
    s = str(text).lower().strip()
    s = re.sub(r"[^a-z0-9.:%/-]+", " ", s)
    return " ".join(s.split())


def _vqa_norm(text: Any) -> str:
    s = str(text).replace("\n", " ").replace("\t", " ").strip().lower()
    s = re.sub(r"(?<!\d)\.(?!\d)", "", s)
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = re.sub(r"[!\"#$%&()*+,/:;<=>?@\[\]\\^_`{|}~]", " ", s)
    tokens = []
    for tok in s.split():
        tok = NUMBER_MAP.get(tok, tok)
        if tok in ARTICLES:
            continue
        tokens.append(CONTRACTIONS.get(tok, tok))
    return " ".join(tokens)


def _first_option(text: Any) -> str:
    s = str(text).strip().upper()
    m = re.match(r"^\s*([A-D])(?:\b|[.)：:])", s)
    if m:
        return m.group(1)
    m = re.search(r"\b([A-D])\b", s)
    return m.group(1) if m else ""


def _first_yesno(text: Any) -> str:
    s = _norm(text)
    if re.match(r"^yes\b", s):
        return "yes"
    if re.match(r"^no\b", s):
        return "no"
    if re.search(r"\byes\b", s):
        return "yes"
    if re.search(r"\bno\b", s):
        return "no"
    return ""


def _vqa_consensus_accuracy(generated: Any, answers: Sequence[Any]) -> tuple[float, str, list[str]]:
    pred = _vqa_norm(generated)
    # VQAv2 configs put multiple_choice_answer first, followed by the 10 annotator answers.
    raw_answers = list(answers[1:]) if len(answers) > 10 else list(answers)
    golds = [_vqa_norm(a) for a in raw_answers if _vqa_norm(a)]
    if not golds:
        return 0.0, pred, golds
    per_answer_scores = []
    for idx, _answer in enumerate(golds):
        other_answers = golds[:idx] + golds[idx + 1:]
        matches = sum(1 for other in other_answers if other == pred)
        per_answer_scores.append(min(1.0, matches / 3.0))
    return sum(per_answer_scores) / len(per_answer_scores), pred, golds


def _score(dataset: str, generated: Any, answers: Sequence[Any]) -> tuple[float, str, list[str], str]:
    if dataset == "vqav2":
        score, pred, golds = _vqa_consensus_accuracy(generated, answers)
        return score, pred, golds, "vqav2_official_consensus_accuracy"
    if dataset == "mmbench":
        pred = _first_option(generated)
        golds = [_first_option(a) for a in answers]
        golds = [g for g in golds if g]
        return float(pred in golds), pred, golds, "mmbench_option_letter_variant_accuracy"
    if dataset == "pope":
        pred = _first_yesno(generated)
        golds = [_first_yesno(a) for a in answers]
        golds = [g for g in golds if g]
        return float(pred in golds), pred, golds, "pope_binary_accuracy"
    pred = _norm(generated)
    golds = [_norm(a) for a in answers if _norm(a)]
    return float(any(pred == g for g in golds)), pred, golds, "gqa_official_exact_accuracy"


def _infer_dataset(row: Mapping[str, Any]) -> str:
    dataset = str(row.get("dataset") or "").lower()
    if dataset:
        return dataset
    name = str(row.get("name") or "").lower()
    for prefix in ("vqav2", "gqa", "pope", "mmbench"):
        if name.startswith(prefix + "_"):
            return prefix
    return dataset


def _health_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts = {"empty": 0, "repeated_tail": 0, "has_replacement_char": 0, "generation_error": 0}
    for row in rows:
        generated = str(row.get("generated", ""))
        health = row.get("health") if isinstance(row.get("health"), Mapping) else {}
        counts["empty"] += int(not generated.strip() or bool(health.get("empty")))
        counts["repeated_tail"] += int(bool(health.get("repeated_tail")))
        counts["has_replacement_char"] += int(bool(health.get("has_replacement_char")))
        counts["generation_error"] += int(generated.startswith("[generation_error]"))
    return counts


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def _pope_metrics(details: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    tp = fp = tn = fn = unknown = 0
    for row in details:
        pred = str(row.get("parsed_pred") or "")
        golds = row.get("parsed_golds") if isinstance(row.get("parsed_golds"), list) else []
        gold = str(golds[0]) if golds else ""
        if pred not in {"yes", "no"} or gold not in {"yes", "no"}:
            unknown += 1
            continue
        if pred == "yes" and gold == "yes":
            tp += 1
        elif pred == "yes" and gold == "no":
            fp += 1
        elif pred == "no" and gold == "no":
            tn += 1
        elif pred == "no" and gold == "yes":
            fn += 1
    total = tp + fp + tn + fn + unknown
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    return {
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "unknown": float(unknown),
        "accuracy": _safe_div(tp + tn, total),
        "precision": precision,
        "recall": recall,
        "f1": _safe_div(2 * precision * recall, precision + recall),
        "yes_ratio": _safe_div(tp + fp, total),
    }


def _mmbench_circular_metrics(details: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in details:
        name = str(row.get("name") or "")
        base = re.sub(r"_c[0-3]$", "", name)
        groups.setdefault(base, []).append(row)
    question_scores = []
    question_details = []
    for base, variants in sorted(groups.items()):
        shifts = {int(row.get("circular_shift", -1)) for row in variants}
        if len(variants) != 4 or shifts != {0, 1, 2, 3}:
            raise SystemExit(
                f"MMBench CircularEval requires shifts 0,1,2,3 exactly once for {base}; "
                f"got variants={len(variants)} shifts={sorted(shifts)}"
            )
        variant_scores = [float(row.get("score", 0.0)) for row in variants]
        circular_score = float(all(score == 1.0 for score in variant_scores))
        question_scores.append(circular_score)
        question_details.append({
            "name": base,
            "num_variants": len(variants),
            "variant_scores": variant_scores,
            "circular_score": circular_score,
        })
    return {
        "official_circular_eval_available": True,
        "num_questions": len(groups),
        "num_variants": len(details),
        "single_variant_accuracy": _safe_div(sum(float(row.get("score", 0.0)) for row in details), len(details)),
        "circular_accuracy": _safe_div(sum(question_scores), len(question_scores)),
        "question_details": question_details,
    }


def _summarize(path: str) -> dict[str, Any]:
    data = _load_json(path)
    rows = [r for r in data.get("results", []) if r.get("kind") == "textvqa"]
    details = []
    score_sum = 0.0
    score_types: set[str] = set()
    datasets: set[str] = set()
    for row in rows:
        dataset = _infer_dataset(row)
        datasets.add(dataset)
        score, parsed_pred, parsed_golds, score_type = _score(dataset, row.get("generated", ""), row.get("answers") or [])
        score_sum += score
        score_types.add(score_type)
        details.append({
            "name": row.get("name"),
            "original_name": row.get("original_name"),
            "circular_shift": row.get("circular_shift"),
            "question_id": row.get("question_id"),
            "dataset": dataset,
            "generated": row.get("generated", ""),
            "answers": row.get("answers") or [],
            "parsed_pred": parsed_pred,
            "parsed_golds": parsed_golds,
            "score": score,
            "score_type": score_type,
            "exact": score,
        })
    total = len(rows)
    score_average = score_sum / total if total else 0.0
    primary_score = score_average
    extra_metrics: dict[str, Any] = {}
    if datasets == {"pope"}:
        extra_metrics["pope"] = _pope_metrics(details)
        primary_score = extra_metrics["pope"]["f1"]
    if datasets == {"mmbench"}:
        has_circular = any(re.search(r"_c[0-3]$", str(row.get("name") or "")) for row in details)
        if has_circular:
            extra_metrics["mmbench"] = _mmbench_circular_metrics(details)
            primary_score = extra_metrics["mmbench"]["circular_accuracy"]
        else:
            extra_metrics["mmbench"] = {
                "official_circular_eval_available": False,
                "note": (
                    "This is single-pass option-letter accuracy. Official MMBench "
                    "CircularEval requires evaluating option permutations."
                ),
            }
    return {
        "input_json": path,
        "total": total,
        "primary_score": primary_score,
        "score_average": score_average,
        "exact_accuracy": score_average,
        "score_types": sorted(score_types),
        "extra_metrics": extra_metrics,
        "health_counts": _health_counts(rows),
        "details": details,
    }


def _parse_group(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("group must be name=path")
    return tuple(value.split("=", 1))  # type: ignore[return-value]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", action="append", type=_parse_group, default=[])
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()
    groups = {name: _summarize(path) for name, path in args.group}
    first = next(iter(groups))
    first_score = groups[first]["primary_score"]
    for summary in groups.values():
        summary["delta_score_from_first"] = summary["primary_score"] - first_score
        summary["delta_exact_from_first"] = summary["delta_score_from_first"]
    _save_json({
        "metric": (
            "official_or_strict_score: VQAv2 official consensus accuracy; "
            "GQA official exact accuracy; POPE official binary metrics with F1 "
            "as primary_score; MMBench CircularEval when circular variants are present"
        ),
        "baseline_group": first,
        "groups": groups,
    }, args.output_json)
    print(f"[summarize-newvqa-aware] wrote {args.output_json} groups={len(groups)}")


if __name__ == "__main__":
    main()
