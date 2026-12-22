# -*- coding: utf-8 -*-
"""Offline self-checks for refreshing the restaurant store.

No server, database or model needed:  python test_store.py
"""

import logging
import threading
import time

import data_store
import search
from config import settings
from data_store import RestaurantStore

object.__setattr__(settings, "enable_semantic_search", False)
logging.disable(logging.CRITICAL)  # the failures below are on purpose


class Clock:
    """Stands in for data_store's ``time`` so that no check waits a minute."""

    now = 1_000_000.0
    sleep = staticmethod(time.sleep)

    def time(self) -> float:
        return self.now


clock = data_store.time = Clock()


def rows(*names: str) -> list[dict]:
    return [{"_id": name, "tenQuan": name, "tags": [name]} for name in names]


class FakeStore(RestaurantStore):
    """Reads ``answer``: documents, or an error message."""

    def __init__(self, answer) -> None:
        super().__init__()
        self.answer, self.fetches = answer, 0
        self.gate = threading.Event()  # a fetch waits here while it is clear
        self.gate.set()

    def _fetch(self):
        self.fetches += 1
        assert self.gate.wait(10)
        if isinstance(self.answer, str):
            return data_store._empty_frame(), self.answer
        if not self.answer:
            return data_store._empty_frame(), None
        return self._normalize(self.answer), None

    def settle(self) -> None:
        """Wait for the background refresh, if one is running."""
        for thread in threading.enumerate():
            if thread.name == "store-refresh":
                thread.join(10)


def check_failure_keeps_data() -> None:
    store = FakeStore(rows("phở", "bún bò"))
    store.reload()
    before, loaded_at = store.snapshot, clock.now

    for answer, message in (("Mongo is down", "Mongo is down"), ([], "is empty")):
        clock.now += 100
        store.answer = answer
        status = store.reload()
        assert store.snapshot is before and store.is_ready
        assert message in status["load_error"], status
        assert status["loaded_at"] == loaded_at
        assert status["age_seconds"] == clock.now - loaded_at

        # Tried again after a minute, long before the TTL, and not sooner.
        fetches = store.fetches
        clock.now += 59
        store.ensure_fresh()
        store.settle()
        assert store.fetches == fetches
        clock.now += 1
        store.ensure_fresh()
        store.settle()
        assert store.fetches == fetches + 1 and store.snapshot is before

    # An exception is a failed read as well, not a dead refresh thread.
    store.answer = [{"no": "_id"}]
    assert "reload failed" in store.reload()["load_error"]
    assert store.snapshot is before

    store.answer = rows("lẩu")
    status = store.reload()
    assert status["load_error"] is None and status["restaurants"] == 1
    assert status["age_seconds"] == 0


def check_first_load() -> None:
    store = FakeStore("Mongo is down")
    assert store.status()["age_seconds"] is None
    store.ensure_fresh()  # never tried: waits for the load
    assert store.fetches == 1 and not store.is_ready
    assert store.status()["load_error"] == "Mongo is down"
    assert not store.tfidf_scores("phở").size and not store.semantic_scores("phở").size

    store.answer = rows("phở")
    clock.now += 59
    store.ensure_fresh()
    store.settle()
    assert store.fetches == 1
    clock.now += 1
    store.ensure_fresh()
    store.settle()
    assert store.is_ready and store.status()["load_error"] is None


def check_refresh_in_background() -> None:
    store = FakeStore(rows("phở"))
    store.ensure_fresh()
    clock.now += settings.data_refresh_seconds + 1
    store.gate.clear()
    store.answer = rows("phở", "lẩu")

    # Every caller returns while the read hangs, with the old data served.
    callers = [threading.Thread(target=store.ensure_fresh) for _ in range(20)]
    for thread in callers:
        thread.start()
    for thread in callers:
        thread.join(5)
        assert not thread.is_alive()
    assert store.status()["restaurants"] == 1 and store.tfidf_scores("phở").shape == (1,)

    # /admin/reload waits for that read instead of running beside it.
    reload = threading.Thread(target=store.reload)
    reload.start()
    reload.join(0.2)
    assert reload.is_alive() and store.fetches == 2

    store.gate.set()
    reload.join(10)
    store.settle()
    assert store.fetches == 3 and store.status()["restaurants"] == 2


def check_search_keeps_one_snapshot() -> None:
    names = [f"quán {i}" for i in range(30)] + ["lẩu mắm bà ba"]
    store = FakeStore(rows(*names))
    store.reload()
    original_store, original_filter = search.store, search._location_mask
    search.store = store

    def reload_midway(*args):
        store.answer = rows("bánh mì", "xôi")  # fewer rows than before
        store.reload()
        return original_filter(*args)

    try:
        expected = search.search("lẩu mắm bà ba").rows
        search._location_mask = reload_midway
        found = search.search("lẩu mắm bà ba").rows
        assert len(store.frame) == 2  # the reload did happen
        assert found.equals(expected) and found.iloc[0]["name"] == "lẩu mắm bà ba"
    finally:
        search.store, search._location_mask = original_store, original_filter


def check_no_extra_reads() -> None:
    store = FakeStore(rows("phở"))
    store.gate.clear()
    seen = []
    # Everyone arriving during the very first load waits for that one read.
    callers = [threading.Thread(target=lambda: (store.ensure_fresh(), seen.append(store.is_ready)))
               for _ in range(10)]
    for thread in callers:
        thread.start()
    store.gate.set()
    for thread in callers:
        thread.join(5)
    assert seen == [True] * 10 and store.fetches == 1

    # Fresh data is not read again before the TTL.
    clock.now += settings.data_refresh_seconds
    store.ensure_fresh()
    store.settle()
    assert store.fetches == 1


if __name__ == "__main__":
    check_failure_keeps_data()
    check_first_load()
    check_no_extra_reads()
    check_refresh_in_background()
    check_search_keeps_one_snapshot()
    print("store self-checks passed")
