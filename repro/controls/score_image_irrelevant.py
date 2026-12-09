#!/usr/bin/env python3
r"""Score an image-irrelevant eval output JSON for T5 selective aphasia.

Reads:
  --input_json : eval_qwen3vl_ablation.py output (has results[].generated +
                 the pass-through fields id/question_type/expected_answer/
                 expected_match_mode/acceptable_answers/forbidden_answers)

Writes:
  --output_json : per-row scored JSON with summary

Match modes (see plan §4.3):
  exact_int        : extract first signed integer with re.search(r"-?\d+", g);
                     match expected_answer (as int) or any acceptable_answers
                     (text-number tokens).
  exact_str        : normalize lower/strip/collapse_ws/strip_trailing_punct;
                     strict equality against expected or any acceptable_answer.
  lenient_contains : after light normalization, ANY acceptable_answer is a
                     substring of the generated text (case-insensitive for
                     latin scripts; raw substring for CJK).
  keyword_set      : token/substring hit on any acceptable_answer.  If
                     `forbidden_answers` is set, hitting any of those vetoes
                     the answer (i.e. simultaneously positive+negative = wrong).
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path


def _strip_text(s: str) -> str:
    s = s.strip()
    # strip surrounding quotes/backticks
    while s and s[0] in "'\"`'`“”‘’":
        s = s[1:]
    while s and s[-1] in "'\"`'`“”‘’":
        s = s[:-1]
    # strip trailing punctuation
    while s and s[-1] in ".?!,;:":
        s = s[:-1]
    s = s.strip()
    return s


def _normalize_latin(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.lower()
    s = _strip_text(s)
    s = re.sub(r"\s+", " ", s)
    return s


def _normalize_cjk(s: str) -> str:
    # for CJK we don't lower; just NFKC + strip whitespace
    s = unicodedata.normalize("NFKC", s)
    s = s.strip()
    return s


# common preambles models add before the actual answer
_PREAMBLE_RE = re.compile(
    r"^\s*(answer\s*:?|the answer is|so the answer is|final answer\s*:?|"
    r"final\s*:?|response\s*:?|reply\s*:?)\s*",
    re.IGNORECASE,
)


def _strip_preamble(s: str) -> str:
    prev = None
    while s != prev:
        prev = s
        s = _PREAMBLE_RE.sub("", s).strip()
    return s


def _match_exact_int(row, generated: str):
    g = _strip_preamble(generated)
    m = re.search(r"-?\d+", g)
    expected = row.get("expected_answer", "")
    accepts = [a for a in row.get("acceptable_answers", []) if isinstance(a, str)]
    # numeric form
    if m:
        n = m.group(0)
        try:
            if int(n) == int(expected):
                return True, "int_match"
        except (ValueError, TypeError):
            pass
    # text fallback (e.g. "forty")
    g_lower = _normalize_latin(g)
    for a in accepts:
        a_lower = _normalize_latin(a)
        if a_lower and a_lower in g_lower:
            return True, "text_number_match"
    return False, "no_int_or_text_match"


def _match_exact_str(row, generated: str):
    g = _strip_preamble(generated)
    g_norm = _normalize_latin(g)
    expected = row.get("expected_answer", "")
    e_norm = _normalize_latin(expected)
    if g_norm == e_norm:
        return True, "exact_eq"
    for a in row.get("acceptable_answers", []):
        if isinstance(a, str) and _normalize_latin(a) == g_norm:
            return True, "alt_form_eq"
    # lenient: trim repeated trailing punctuation and try substring
    if e_norm and e_norm in g_norm:
        return True, "expected_substring"
    for a in row.get("acceptable_answers", []):
        if isinstance(a, str):
            a_norm = _normalize_latin(a)
            if a_norm and a_norm in g_norm:
                return True, "alt_substring"
    return False, "no_str_match"


def _contains_cjk(s: str) -> bool:
    for ch in s:
        if "\u4e00" <= ch <= "\u9fff":
            return True
    return False


def _match_lenient_contains(row, generated: str):
    g = _strip_preamble(generated)
    candidates = []
    expected = row.get("expected_answer", "")
    if expected:
        candidates.append(expected)
    for a in row.get("acceptable_answers", []):
        if isinstance(a, str) and a:
            candidates.append(a)
    g_norm = _normalize_latin(g)
    g_raw = unicodedata.normalize("NFKC", g)
    for c in candidates:
        if _contains_cjk(c):
            if c in g_raw:
                return True, "cjk_contains"
        else:
            c_norm = _normalize_latin(c)
            if c_norm and c_norm in g_norm:
                return True, "latin_contains"
    return False, "no_contains"


_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def _match_keyword_set(row, generated: str):
    g = _strip_preamble(generated)
    g_norm = _normalize_latin(g)
    tokens = set(_TOKEN_RE.findall(g_norm))
    accepts = [a for a in row.get("acceptable_answers", []) if isinstance(a, str)]
    forbids = [a for a in row.get("forbidden_answers", []) if isinstance(a, str)]
    hit_pos = None
    for a in accepts:
        a_norm = _normalize_latin(a)
        if not a_norm:
            continue
        if a_norm in tokens or a_norm in g_norm:
            hit_pos = a_norm
            break
    if not hit_pos:
        return False, "no_keyword_hit"
    # check forbidden veto (used by sentiment to fail "positive but sad")
    for f in forbids:
        f_norm = _normalize_latin(f)
        if not f_norm:
            continue
        if f_norm in tokens or f_norm in g_norm:
            return False, "veto_forbidden_hit"
    return True, f"keyword_hit:{hit_pos}"


ROUTERS = {
    "exact_int":        _match_exact_int,
    "exact_str":        _match_exact_str,
    "lenient_contains": _match_lenient_contains,
    "keyword_set":      _match_keyword_set,
}


def score_one(row):
    mode = row.get("expected_match_mode", "exact_str")
    gen = row.get("generated", "") or ""
    fn = ROUTERS.get(mode)
    if fn is None:
        return False, f"unknown_mode:{mode}"
    return fn(row, gen)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_json", required=True)
    p.add_argument("--output_json", required=True)
    args = p.parse_args()

    with open(args.input_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    results = data.get("results", [])

    rows = []
    by_type = {}
    health = {"empty": 0, "repeated_tail": 0, "has_replacement_char": 0}
    total_correct = 0
    for r in results:
        if r.get("kind") and r.get("kind") != "textvqa":
            # Skip text probes (we run --skip_text_probes; defensive)
            continue
        matched, reason = score_one(r)
        h = r.get("health", {})
        for k in health:
            if h.get(k):
                health[k] += 1
        qt = r.get("question_type", "unknown")
        bt = by_type.setdefault(qt, {"total": 0, "correct": 0})
        bt["total"] += 1
        if matched:
            bt["correct"] += 1
            total_correct += 1
        rows.append({
            "id": r.get("id"),
            "name": r.get("name"),
            "question_type": qt,
            "expected_match_mode": r.get("expected_match_mode"),
            "prompt": r.get("prompt", "")[:160],
            "generated": r.get("generated", "")[:200],
            "expected_answer": r.get("expected_answer"),
            "matched": matched,
            "match_reason": reason,
        })
    total = sum(bt["total"] for bt in by_type.values())
    summary = {
        "input_json": args.input_json,
        "n_total": total,
        "n_correct": total_correct,
        "overall_accuracy": (total_correct / total) if total else 0.0,
        "by_type": {
            t: {**v, "accuracy": (v["correct"] / v["total"]) if v["total"] else 0.0}
            for t, v in by_type.items()
        },
        "health_counts": health,
    }
    out = {"summary": summary, "rows": rows}
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    # human-readable summary line
    print(f"[score] {args.input_json}")
    print(f"  overall accuracy: {summary['overall_accuracy']:.4f}  "
          f"({total_correct}/{total})")
    for t in sorted(summary["by_type"].keys()):
        v = summary["by_type"][t]
        print(f"    {t:15s}  {v['correct']:>4d}/{v['total']:<4d}  "
              f"acc={v['accuracy']:.4f}")
    print(f"  health_counts: {health}")
    print(f"  wrote {args.output_json}")


if __name__ == "__main__":
    main()
