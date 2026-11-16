"""Durations calculated by code, not by the language model.

A resume says "March 2023 - present" or "July 2026 - Sept 2026" but never "3 years 8 months". Models are unreliable at
date arithmetic and have no clock, so the code finds date ranges in the retrieved sources, calculates each length against
today's date, and hands the model a short list of facts. The validator then accepts those numbers, because they come from
the sources' own dates and not from the model's imagination.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

_M = (r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|"
      r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?")
_RANGE = re.compile(rf"\b{_M}\s+(\d{{4}})\s*(?:-|–|—|\bto\b)\s*(?:{_M}\s+(\d{{4}})|(present|current|now)\b)", re.IGNORECASE)
_MONTH_NUM = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_DURATION_QUESTION = re.compile(
    r"\b(how long|how many (years?|months?|weeks?)|years?|months?|experience|tenure|duration|since when|worked for)\b",
    re.IGNORECASE)


def wants_durations(question: str) -> bool:
    """Only questions about length of time get the calculations block (it costs prompt space)."""
    return bool(_DURATION_QUESTION.search(question))


@dataclass(frozen=True)
class Span:
    label: str
    text: str            # the range exactly as written, e.g. "March 2023 – present"
    months: int          # whole months from the start month to the end month (or to today for "present")
    present: bool


def _months_text(months: int) -> str:
    if months < 1:
        return "under 1 month"
    years, rest = divmod(months, 12)
    parts = ([f"{years} year{'s' if years != 1 else ''}"] if years else []) + \
            ([f"{rest} month{'s' if rest != 1 else ''}"] if rest else [])
    return " ".join(parts)


def _clean(line: str) -> str:
    return " ".join(re.sub(r"[#*_`{}\[\]\"']", " ", line).replace(",", " , ").replace(" , ", ", ").split())


def _label(lines: list[str], i: int, match: re.Match) -> str:
    """What the date range belongs to. If the line holds little besides the dates (as in data files where the
    role is on the lines above), the two previous lines are added."""
    here = _clean(lines[i])
    leftover = re.sub(r"[^A-Za-z]", "", lines[i].replace(match.group(0), ""))
    if len(leftover) < 14:
        before = [_clean(x) for x in lines[max(0, i - 2):i] if x.strip()]
        here = " ".join(before + [here])
    return here[:110]


def find_spans(text: str, today: date, limit: int = 8) -> list[Span]:
    spans, seen = [], set()
    lines = text.splitlines()
    for i, line in enumerate(lines):
        for m in _RANGE.finditer(line):
            start = int(m.group(2)) * 12 + _MONTH_NUM[m.group(1).lower()[:3]]
            if m.group(5):
                end, present = today.year * 12 + today.month, True
            else:
                end, present = int(m.group(4)) * 12 + _MONTH_NUM[m.group(3).lower()[:3]], False
            if end < start:
                continue
            span = Span(_label(lines, i, m), m.group(0), end - start, present)
            if (span.label, span.text) not in seen:
                seen.add((span.label, span.text))
                spans.append(span)
    return spans[:limit]


def calculations_for(chunks: list[dict], today: date) -> str | None:
    """The text of the calculations block for these sources, or None when they contain no date ranges."""
    spans: list[Span] = []
    for c in chunks:
        for s in find_spans(c["text"], today):
            if all((s.label, s.text) != (o.label, o.text) for o in spans):
                spans.append(s)
    if not spans:
        return None
    lines = [f"Calculated by code from the dates written in the sources. Today is {today.isoformat()}. "
             "Use these numbers; do not do date arithmetic yourself."]
    for s in spans[:8]:
        head = s.label if s.text in s.label else f"{s.label}: {s.text}"      # do not repeat the range
        lines.append(f"- {head} = {_months_text(s.months)} "
                     f"({s.months} months; {s.months + 1} calendar months if both end months are counted)")
    return "\n".join(lines)
