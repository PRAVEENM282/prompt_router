"""Thread-safe LRU cache for backend."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict


class _LRUCache:
    def __init__(self, maxsize: int = 256) -> None:
        self._cache: OrderedDict[str, object] = OrderedDict()
        self._maxsize = maxsize
        self._lock = threading.Lock()

    def _key(self, namespace: str, message: str, model: str) -> str:
        return hashlib.sha256(f"{namespace}:{model}:{message}".encode()).hexdigest()

    def get(self, namespace: str, message: str, model: str) -> object | None:
        key = self._key(namespace, message, model)
        with self._lock:
            if key not in self._cache:
                return None
            self._cache.move_to_end(key)
            return self._cache[key]

    def set(self, namespace: str, message: str, model: str, value: object) -> None:
        key = self._key(namespace, message, model)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = value
            if len(self._cache) > self._maxsize:
                self._cache.popitem(last=False)

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._cache)


_cache = _LRUCache(maxsize=256)


def cache_get(namespace: str, message: str, model: str) -> object | None:
    return _cache.get(namespace, message, model)


def cache_set(namespace: str, message: str, model: str, value: object) -> None:
    _cache.set(namespace, message, model, value)


def cache_size() -> int:
    return _cache.size

