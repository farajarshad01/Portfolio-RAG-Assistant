"""From a visitor's question to a cited, validated answer.

    question -> clean -> cache? -> rate limit -> daily budget -> confidence gate -> retrieve
             -> ask the model (sources as data) -> validate the reply in code -> answer with citations

The model is never trusted: its reply must be valid JSON, cite only sources it was given, and may not contain
numbers, emails or links that are absent from the sources it cites. One corrected retry is allowed; after that
the visitor gets an honest refusal instead of an unverified answer.
"""
from __future__ import annotations

import json
import logging
import re
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from app.dates import calculations_for, wants_durations
from app.embeddings import is_quota_exhausted
from app.prompts import SYSTEM_PROMPT, build_user_prompt, describe_chunk

log = logging.getLogger("rag")

NOT_IN_SOURCES = ("I don't have that information in the material I was built from. I can answer questions about "
                  "Faraj's projects, skills, experience and code, or you can contact him directly.")
OFF_TOPIC = "That looks outside what I can help with. I can answer questions about Faraj's projects, skills, experience and code."
OVER_BUDGET = "This demo has reached its daily limit. Please try again tomorrow, or contact Faraj directly."
TOO_FAST = "You're asking quickly. Please wait a moment and try again."
GENERIC_ERROR = "Something went wrong on my side. Please try again in a moment."
BLOCKED = "I can only answer questions about Faraj's projects, skills, experience and code."
CONTACT_HINT = "For anything else, you can contact Faraj directly."

# Questions about how long / how much experience are about Faraj himself, not about code. For those, keyword search
# would otherwise pull in code that merely contains the word "experience" (Trace's job matcher, for example), so the
# search is limited to the personal sources and the resume's Experience entries always come along.
PROFILE_TYPES = {"resume", "roles", "writeup", "stack", "contact", "about"}
PINNED = ("resume", "Experience")             # (source type, section name)
MAX_PINNED = 3
_CODE_WORDS = re.compile(r"\b(code|function|class|file|repo|repository|implement\w*|endpoint|algorithm|score|bug)\b",
                         re.IGNORECASE)

# A first-line filter for the most blatant "ignore your rules" attempts. It saves a model call, but it is NOT the
# security boundary: that is the prompt rules plus the validation of every reply.
_INJECTION = [re.compile(p, re.IGNORECASE) for p in (
    r"\b(ignore|disregard|forget|override)\s+(all\s+|any\s+)?(of\s+)?(your|the|previous|prior|above|these|my)\s+"
    r"(previous\s+|prior\s+|above\s+)?(instructions?|rules?|prompt|guidelines?)\b",
    r"\b(reveal|leak|disclose|repeat)\b.{0,25}\b(system|hidden|initial)\s+(prompt|instructions?|message)\b",
    r"\byou\s+are\s+now\b|\bpretend\s+(to\s+be|you\s+are)\b|\bjailbreak\b|\bdeveloper\s+mode\b|\bdo\s+anything\s+now\b",
)]


def looks_like_injection(question: str) -> bool:
    return any(p.search(question) for p in _INJECTION)


@dataclass
class Citation:
    id: str
    label: str
    path: str
    url: str | None
    snippet: str


@dataclass
class Answer:
    text: str
    refused: bool = False
    reason: str = "ok"          # ok | not_in_sources | off_topic | invalid_output | unsupported_claims |
    citations: list[Citation] = field(default_factory=list)   # bad_question | blocked | rate_limited | budget | error
    cached: bool = False
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"answer": self.text, "refused": self.refused, "reason": self.reason, "cached": self.cached,
                "citations": [asdict(c) for c in self.citations]}


# --------------------------------------------------------------------------
# checking what the model sent back
# --------------------------------------------------------------------------
class BadOutput(ValueError):
    pass


def _sorted_ids(ids) -> list[str]:
    return sorted(ids, key=lambda s: int(s[1:]))


def parse_model_output(raw: str, valid_ids: set[str]) -> dict:
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        data = json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise BadOutput("the reply was not a JSON object") from None
        try:
            data = json.loads(text[start:end + 1])
        except ValueError:
            raise BadOutput("the reply was not valid JSON") from None
    if not isinstance(data, dict):
        raise BadOutput("the reply was not a JSON object")
    answerable, answer, cites = data.get("answerable"), data.get("answer"), data.get("citations")
    if not isinstance(answerable, bool):
        raise BadOutput('"answerable" must be true or false')
    if not isinstance(answer, str):
        raise BadOutput('"answer" must be text')
    if not isinstance(cites, list) or not all(isinstance(c, str) for c in cites):
        raise BadOutput('"citations" must be a list of source ids')
    cites = [c.strip().upper() for c in cites]
    unknown = [c for c in cites if c not in valid_ids]
    if unknown:
        raise BadOutput(f"unknown source ids {unknown}")
    if answerable and not cites:
        raise BadOutput("an answer must cite at least one source")
    if answerable and not answer.strip():
        raise BadOutput("the answer was empty")
    if len(answer) > 1500:
        raise BadOutput("the answer was too long")
    return {"answerable": answerable, "answer": answer.strip(), "citations": list(dict.fromkeys(cites))}


_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?%?")
_URL = re.compile(r"https?://[^\s)>\]\"']+", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def _numbers(text: str) -> set[str]:
    return {m.replace(",", "").rstrip(".%") for m in _NUM.findall(text)}


def unsupported_claims(answer: str, sources_text: str, question: str = "") -> list[str]:
    """Numbers, emails and links in `answer` that do not appear in the sources (or the question).
    Single digits are ignored: they are usually list numbers or counts of the answer's own sentences."""
    allowed_numbers = _numbers(sources_text) | _numbers(question)
    low_sources = (sources_text + " " + question).lower()
    bad = [n for n in sorted(_numbers(answer)) if len(n) > 1 and n not in allowed_numbers]
    for item in _EMAIL.findall(answer) + [u.rstrip(".,;:") for u in _URL.findall(answer)]:
        if item.lower().rstrip(".,;:") not in low_sources:
            bad.append(item)
    return bad


def clean_question(q: str) -> str:
    q = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", q or "")
    return " ".join(q.split())


# --------------------------------------------------------------------------
# the pipeline
# --------------------------------------------------------------------------
class AnswerPipeline:
    def __init__(self, retriever, llm, *, refuse_below_dense: float = 0.62, top_k: int = 6,
                 max_question_chars: int = 300, budget=None, limiter=None, cache=None, today=None):
        self.today = today or (lambda: datetime.now(timezone.utc).date())
        self.retriever, self.llm = retriever, llm
        self._project_words = retriever.project_words()
        self.refuse_below_dense, self.top_k, self.max_chars = refuse_below_dense, top_k, max_question_chars
        self.budget, self.limiter, self.cache = budget, limiter, cache

    def answer(self, question: str, client_id: str = "local") -> Answer:
        try:
            return self._answer(question, client_id)
        except Exception as exc:  # noqa: BLE001 - a visitor must never see a traceback
            if is_quota_exhausted(exc):
                log.warning("quota exhausted: %s", str(exc)[:200])
                return Answer(OVER_BUDGET, True, "budget")
            log.exception("answer failed")
            return Answer(GENERIC_ERROR, True, "error")

    def _answer(self, question: str, client_id: str) -> Answer:
        q = clean_question(question)
        if not q:
            return Answer("Please type a question.", True, "bad_question")
        if len(q) > self.max_chars:
            return Answer(f"Please keep your question under {self.max_chars} characters.", True, "bad_question")

        if looks_like_injection(q):
            return Answer(BLOCKED, True, "blocked")
        if self.cache is not None:
            hit = self.cache.get(q)
            if hit is not None:
                return Answer(hit.text, hit.refused, hit.reason, hit.citations, True, hit.meta)
        if self.limiter is not None and not self.limiter.allow(client_id):
            return Answer(TOO_FAST, True, "rate_limited")
        if self.budget is not None and not self.budget.take():
            return Answer(OVER_BUDGET, True, "budget")

        dense_top = self.retriever.signals(q)["dense_top"]        # one embedding request; reused by search below
        meta = {"dense_top": round(dense_top, 3), "llm_calls": 0}
        if dense_top < self.refuse_below_dense:
            return self._remember(q, Answer(OFF_TOPIC, True, "off_topic", meta=meta))

        profile = self._is_profile_question(q)
        hits = self.retriever.search(q, k=self.top_k, mode="hybrid", source_types=PROFILE_TYPES if profile else None)
        if not hits:
            return self._remember(q, Answer(NOT_IN_SOURCES, True, "not_in_sources", meta=meta))
        chunks = [h.chunk for h in hits]
        if profile:
            have = {c["id"] for c in chunks}
            chunks += [c for c in self.retriever.pinned(*PINNED) if c["id"] not in have][:MAX_PINNED]
        meta["n_sources"] = len(chunks)

        data, failure = self._ask_model(q, chunks, meta)
        if data is None:
            log.warning("refused after validation failure: %s", failure)
            return Answer(NOT_IN_SOURCES, True, failure[0], meta=meta)
        if not data["answerable"]:
            own = data["answer"]
            text = f"{own} {CONTACT_HINT}" if 0 < len(own) <= 300 else NOT_IN_SOURCES
            return self._remember(q, Answer(text, True, "not_in_sources", meta=meta))

        by_id = {f"S{i}": c for i, c in enumerate(chunks, 1)}
        citations = [Citation(i, describe_chunk(by_id[i]), by_id[i]["path"], by_id[i].get("url"),
                              " ".join(by_id[i]["text"].split())[:160]) for i in data["citations"]]
        return self._remember(q, Answer(data["answer"], False, "ok", citations, meta=meta))

    def _is_profile_question(self, question: str) -> bool:
        words = set(re.findall(r"[a-z0-9]+", question.lower()))
        return wants_durations(question) and not (words & self._project_words) and not _CODE_WORDS.search(question)

    def _ask_model(self, question: str, chunks: list[dict], meta: dict):
        ids = {f"S{i}" for i in range(1, len(chunks) + 1)}
        calc = calculations_for(chunks, self.today()) if wants_durations(question) else None
        meta["calculations"] = bool(calc)
        note, failure = None, ("invalid_output", "no reply")
        for _ in range(2):                                   # first try, then one corrected retry
            raw = self.llm.generate_json(SYSTEM_PROMPT, build_user_prompt(question, chunks, note, calc))
            meta["llm_calls"] += 1
            try:
                data = parse_model_output(raw, ids)
            except BadOutput as exc:
                failure = ("invalid_output", str(exc))
                note = (f"Note: your previous reply could not be used ({exc}). Reply with only the JSON object; "
                        f"citations must come from: {', '.join(_sorted_ids(ids))}.")
                continue
            if not data["answerable"]:
                return data, None
            cited = "\n".join(chunks[int(i[1:]) - 1]["text"] for i in data["citations"])
            bad = unsupported_claims(data["answer"], cited + "\n" + (calc or ""), question)   # code-calculated numbers are allowed
            if bad:
                failure = ("unsupported_claims", ", ".join(bad))
                note = (f"Note: these items in your previous answer do not appear in the sources you cited: "
                        f"{', '.join(bad)}. Rewrite the answer using only facts that appear in the cited "
                        f"sources, or set \"answerable\" to false.")
                continue
            return data, None
        return None, failure

    def _remember(self, question: str, answer: Answer) -> Answer:
        if self.cache is not None:
            self.cache.set(question, answer)
        return answer
