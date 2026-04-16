from __future__ import annotations

import re
from collections import OrderedDict
from threading import Lock
from typing import Generic, TypeVar

T = TypeVar("T")

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_cache_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text or "").strip()


class LRUCache(Generic[T]):
    def __init__(self, maxsize: int) -> None:
        self._maxsize = max(1, maxsize)
        self._values: OrderedDict[str, T] = OrderedDict()
        self._lock = Lock()

    def get(self, key: str) -> T | None:
        with self._lock:
            if key not in self._values:
                return None
            value = self._values.pop(key)
            self._values[key] = value
            return value

    def set(self, key: str, value: T) -> None:
        with self._lock:
            if key in self._values:
                self._values.pop(key)
            self._values[key] = value
            while len(self._values) > self._maxsize:
                self._values.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._values.clear()