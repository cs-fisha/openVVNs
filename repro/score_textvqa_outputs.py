#!/usr/bin/env python3
"""Score Qwen2.5-VL TextVQA eval output JSONs with VQA-style accuracy."""

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence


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
    "aint": "ain't",
    "arent": "aren't",
    "cant": "can't",
    "couldve": "could've",
    "couldnt": "couldn't",
    "couldn'tve": "couldn't've",
    "couldnt've": "couldn't've",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "dont": "don't",
    "hadnt": "hadn't",
    "hadnt've": "hadn't've",
    "hadn'tve": "hadn't've",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hed": "he'd",
    "hed've": "he'd've",
    "he'dve": "he'd've",
    "hes": "he's",
    "howd": "how'd",
    "howll": "how'll",
    "hows": "how's",
    "id've": "I'd've",
    "i'dve": "I'd've",
    "im": "I'm",
    "ive": "I've",
    "isnt": "isn't",
    "itd": "it'd",
    "itd've": "it'd've",
    "it'dve": "it'd've",
    "itll": "it'll",
    "let's": "let's",
    "maam": "ma'am",
    "mightnt": "mightn't",
    "mightnt've": "mightn't've",
    "mightn'tve": "mightn't've",
    "mightve": "might've",
    "mustnt": "mustn't",
    "mustve": "must've",
    "neednt": "needn't",
    "notve": "not've",
    "oclock": "o'clock",
    "oughtnt": "oughtn't",
    "ow's'at": "'ow's'at",
    "'ows'at": "'ow's'at",
    "'ow'sat": "'ow's'at",
    "shant": "shan't",
    "shed": "she'd",
    "shed've": "she'd've",
    "she'dve": "she'd've",
    "shell": "she'll",
    "shes": "she's",
    "shouldve": "should've",
    "shouldnt": "shouldn't",
    "shouldnt've": "shouldn't've",
    "shouldn'tve": "shouldn't've",
    "somebody'd": "somebodyd",
    "somebodyd've": "somebody'd've",
    "somebody'dve": "somebody'd've",
    "somebodyll": "somebody'll",
    "somebodys": "somebody's",
    "someoned": "someone'd",
    "someoned've": "someone'd've",
    "someone'dve": "someone'd've",
    "someonell": "someone'll",
    "someones": "someone's",
    "somethingd": "something'd",
    "somethingd've": "something'd've",
    "something'dve": "something'd've",
    "somethingll": "something'll",
    "thats": "that's",
    "thered": "there'd",
    "thered've": "there'd've",
    "there'dve": "there'd've",
    "therere": "there're",
    "theres": "there's",
    "theyd": "they'd",
    "theyd've": "they'd've",
    "they'dve": "they'd've",
    "theyll": "they'll",
    "theyre": "they're",
    "theyve": "they've",
    "twas": "'twas",
    "wasnt": "wasn't",
    "wed've": "we'd've",
    "we'dve": "we'd've",
    "weve": "we've",
    "werent": "weren't",
    "whatll": "what'll",
    "whatre": "what're",
    "whats": "what's",
    "whatve": "what've",
    "whens": "when's",
    "whered": "where'd",
    "wheres": "where's",
    "whereve": "where've",
    "whod": "who'd",
    "whod've": "who'd've",
    "who'dve": "who'd've",
    "wholl": "who'll",
    "whos": "who's",
    "whove": "who've",
    "whyll": "why'll",
    "whyre": "why're",
    "whys": "why's",
    "wont": "won't",
    "wouldve": "would've",
    "wouldnt": "wouldn't",
    "wouldnt've": "wouldn't've",
    "wouldn'tve": "wouldn't've",
    "yall": "y'all",
    "yall'll": "y'all'll",
    "y'allll": "y'all'll",
    "yall'd've": "y'all'd've",
    "y'alld've": "y'all'd've",
    "y'all'dve": "y'all'd've",
    "youd": "you'd",
    "youd've": "you'd've",
    "you'dve": "you'd've",
    "youll": "you'll",
    "youre": "you're",
    "youve": "you've",
}

PUNCTUATION = [
    ";", "/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-",
    ">", "<", "@", "`", ",", "?", "!",
]
PERIOD_STRIP = re.compile(r"(?<!\d)\.(?!\d)")
COMMA_STRIP = re.compile(r"(\d),(\d)")
NO_INFO_RE = re.compile(
    r"\b("
    r"cannot|can't|cant|unable|not able|don't know|do not know|unknown|unclear|"
    r"not visible|not shown|not enough information|no information|can't tell|cannot tell|"
    r"hard to read|difficult to read|not legible|illegible|not clear|not possible|"
    r"no text|cannot determine|can't determine|unable to determine"
    r")\b",
    re.IGNORECASE,
)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, data: Any) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def process_punctuation(text: str) -> str:
    text = PERIOD_STRIP.sub("", text)
    for punct in PUNCTUATION:
        if punct not in text:
            continue
        if f"{punct} " in text or f" {punct}" in text or COMMA_STRIP.search(text):
            text = text.replace(punct, "")
        else:
            text = text.replace(punct, " ")
    text = COMMA_STRIP.sub(r"\1\2", text)
    return text


def process_digit_article(text: str) -> str:
    tokens = []
    for token in text.lower().split():
        token = NUMBER_MAP.get(token, token)
        if token in ARTICLES:
            continue
        tokens.append(CONTRACTIONS.get(token, token))
    return " ".join(tokens)


def normalize_answer(answer: Any) -> str:
    text = str(answer).replace("\n", " ").replace("\t", " ").strip().lower()
    text = process_punctuation(text)
    text = process_digit_article(text)
    return " ".join(text.split())


def vqa_accuracy(generated: Any, answers: Sequence[Any]) -> float:
    prediction = normalize_answer(generated)
    normalized_answers = [normalize_answer(answer) for answer in answers]
    if not normalized_answers:
        return 0.0

    per_answer_scores = []
    for idx, answer in enumerate(normalized_answers):
        other_answers = normalized_answers[:idx] + normalized_answers[idx + 1:]
        matches = sum(1 for other in other_answers if other == prediction)
        per_answer_scores.append(min(1.0, matches / 3.0))
    return sum(per_answer_scores) / len(per_answer_scores)


def health_for_text(text: str, health: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    stripped = text.strip()
    tokens = re.findall(r"\S+", stripped)
    merged = dict(health or {})
    merged.setdefault("chars", len(stripped))
    merged.setdefault("words", len(tokens))
    merged.setdefault("empty", len(stripped) == 0)
    merged["addCriterion"] = "addCriterion" in text
    merged["noinfo_like"] = bool(NO_INFO_RE.search(text))
    return merged


def _health_counts(rows: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    counts = {
        "empty": 0,
        "addCriterion": 0,
        "noinfo_like": 0,
        "repeated_tail": 0,
        "has_replacement_char": 0,
    }
    for row in rows:
        generated = str(row.get("generated", ""))
        health = health_for_text(generated, row.get("health") if isinstance(row.get("health"), Mapping) else None)
        for key in counts:
            counts[key] += int(bool(health.get(key)))
    return counts


def summarize_text_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    text_rows = [row for row in rows if row.get("kind") == "text"]
    return {
        "total": len(text_rows),
        "health_counts": _health_counts(text_rows),
        "rows": [
            {
                "name": row.get("name"),
                "generated": row.get("generated", ""),
                "health": health_for_text(
                    str(row.get("generated", "")),
                    row.get("health") if isinstance(row.get("health"), Mapping) else None,
                ),
            }
            for row in text_rows
        ],
    }


def score_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    scored = []
    for row in rows:
        if row.get("kind") != "textvqa":
            continue
        answers = row.get("answers", [])
        if not isinstance(answers, Sequence) or isinstance(answers, (str, bytes)):
            answers = []
        generated = row.get("generated", "")
        normalized_prediction = normalize_answer(generated)
        normalized_answers = [normalize_answer(answer) for answer in answers]
        matches = sum(1 for answer in normalized_answers if answer == normalized_prediction)
        accuracy = vqa_accuracy(generated, answers)
        scored.append({
            "name": row.get("name"),
            "kind": row.get("kind"),
            "generated": generated,
            "normalized_prediction": normalized_prediction,
            "answers": list(answers),
            "normalized_answers": normalized_answers,
            "num_matching_answers": matches,
            "num_answers": len(normalized_answers),
            "answer_count_warning": len(normalized_answers) != 10,
            "accuracy": accuracy,
            "health": health_for_text(
                str(generated),
                row.get("health") if isinstance(row.get("health"), Mapping) else None,
            ),
        })
    return scored


def summarize_scored_rows(scored_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    accuracies = [float(row.get("accuracy", 0.0)) for row in scored_rows]
    char_counts = [int(row.get("health", {}).get("chars", len(str(row.get("generated", "")).strip()))) for row in scored_rows]
    total = len(scored_rows)
    return {
        "metric": "textvqa_vqa_accuracy_leave_one_out",
        "total": total,
        "score_sum": sum(accuracies),
        "accuracy": sum(accuracies) / total if total else 0.0,
        "full_credit": sum(1 for value in accuracies if value >= 1.0),
        "partial_credit": sum(1 for value in accuracies if 0.0 < value < 1.0),
        "zero_credit": sum(1 for value in accuracies if value <= 0.0),
        "avg_chars": sum(char_counts) / total if total else 0.0,
        "median_chars": statistics.median(char_counts) if char_counts else 0.0,
        "health_counts": _health_counts(scored_rows),
        "misses": [row.get("name") for row in scored_rows if float(row.get("accuracy", 0.0)) <= 0.0][:20],
    }


def score_output(data: Mapping[str, Any], input_json: str | None = None) -> Dict[str, Any]:
    rows = data.get("results", [])
    if not isinstance(rows, Sequence):
        raise ValueError("input JSON must contain a results list")
    scored_rows = score_rows(rows)
    metadata = {key: value for key, value in data.items() if key != "results"}
    return {
        "input_json": input_json,
        "source_metadata": metadata,
        "text_health": summarize_text_rows(rows),
        "textvqa_summary": summarize_scored_rows(scored_rows),
        "results": scored_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score TextVQA rows in a Qwen2.5-VL eval output JSON.")
    parser.add_argument("--input_json", required=True)
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()

    data = load_json(args.input_json)
    scored = score_output(data, input_json=args.input_json)
    write_json(args.output_json, scored)
    summary = scored["textvqa_summary"]
    print(
        "[score-textvqa] "
        f"wrote {args.output_json} total={summary['total']} "
        f"accuracy={summary['accuracy']:.4f} score_sum={summary['score_sum']:.3f}"
    )


if __name__ == "__main__":
    main()
