"""Protection for a public endpoint: per-visitor rate limit, a daily budget, and a cache of repeated questions.

Counters live behind a one-method interface (`incr`). Here they are in memory, which is right for local runs.
A serverless host runs several short-lived copies of the app that do not share memory, so at deployment a
shared store (for example a hosted Redis) replaces `InMemoryCounter`; RateLimiter and DailyBudget stay the same.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Callable


class InMemoryCounter:
    def __init__(self, clock: Callable[[], float] = time.time):
        self.clock = clock
        self._data: dict[str, tuple[int, float]] = {}
        self._lock = threading.Lock()

    def incr(self, key: str, ttl_seconds: int) -> int:
        """Add one to `key` (starting a fresh count when the old one has expired) and return the new count."""
        with self._lock:
            now = self.clock()
            count, expires = self._data.get(key, (0, 0.0))
            if expires <= now:
                count, expires = 0, now + ttl_seconds
            count += 1
            self._data[key] = (count, expires)
            if len(self._data) > 5000:                   # keep memory bounded
                self._data = {k: v for k, v in self._data.items() if v[1] > now}
            return count


class RateLimiter:
    """At most `limit` questions per visitor per window (fixed window)."""

    def __init__(self, counter, limit: int, window: int = 60, clock: Callable[[], float] = time.time):
        self.counter, self.limit, self.window, self.clock = counter, limit, window, clock

    def allow(self, client_id: str) -> bool:
        window_id = int(self.clock() // self.window)
        return self.counter.incr(f"rl:{client_id}:{window_id}", self.window * 2) <= self.limit


class DailyBudget:
    """At most `limit` questions per UTC day may spend Gemini quota."""

    def __init__(self, counter, limit: int, clock: Callable[[], float] = time.time):
        self.counter, self.limit, self.clock = counter, limit, clock

    def take(self) -> bool:
        day = datetime.fromtimestamp(self.clock(), timezone.utc).strftime("%Y%m%d")
        return self.counter.incr(f"budget:{day}", 2 * 86400) <= self.limit


class AnswerCache:
    """Remembers recent answers, so a repeated question costs nothing (no embedding, no generation)."""

    def __init__(self, max_items: int = 256):
        self.max_items = max_items
        self._items: OrderedDict[str, object] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def key(question: str) -> str:
        return " ".join(question.lower().split())

    def get(self, question: str):
        k = self.key(question)
        with self._lock:
            if k in self._items:
                self._items.move_to_end(k)
                return self._items[k]
            return None

    def set(self, question: str, value) -> None:
        k = self.key(question)
        with self._lock:
            self._items[k] = value
            self._items.move_to_end(k)
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)
