# -*- coding: utf-8 -*-
"""Offline self-checks for the radius fallback, the embedding cache and score
scale, the benchmark's condensed nDCG and the review verdicts.

No server, database or model needed:  python test_ranking.py
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import search
from config import settings
from data_store import RestaurantStore


def check_radius() -> None:
    def frame(*km):
        return pd.DataFrame({"distance_km": list(km)})

    relaxed: list[str] = []
    # Enough within 15 km: keep only those.
    kept = search._apply_radius(frame(1, 2, 3, 4, 5, 300), (15, 50), relaxed)
    assert kept["distance_km"].max() == 5 and not relaxed
    # Too few within 15 km, enough within 50: widen to 50.
    kept = search._apply_radius(frame(1, 20, 30, 40, 45, 300), (15, 50), relaxed)
    assert len(kept) == 5 and not relaxed
    # A few local beat a list led by another province.
    kept = search._apply_radius(frame(3, 22, 131, 132), (15, 50), relaxed)
    assert kept["distance_km"].tolist() == [3, 22] and not relaxed
    # Nothing local at all: give up on the radius and say so.
    kept = search._apply_radius(frame(300, 600), (15, 50), relaxed)
    assert len(kept) == 2 and relaxed == ["radius"]


class FakeEmbedder:
    def __init__(self):
        self.encoded: list[str] = []

    def encode(self, texts, **_):
        self.encoded += texts
        return np.array([[len(t), 1.0] for t in texts], dtype="float32")


def check_embedding_cache() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        object.__setattr__(settings, "embedding_cache_path", str(Path(tmp) / "c.npz"))
        store = RestaurantStore()
        store._embedder = FakeEmbedder()

        first = store._encode_cached(["phở", "bún bò", "phở"])
        assert store._embedder.encoded == ["bún bò", "phở"]  # duplicates once
        assert first.shape == (3, 2) and first[0, 0] == len("phở")

        # A fresh process with one new row encodes only that row.
        store._embedder = FakeEmbedder()
        second = store._encode_cached(["bún bò", "phở", "lẩu mắm"])
        assert store._embedder.encoded == ["lẩu mắm"]
        assert second[2, 0] == len("lẩu mắm")

        # A different model never reuses another model's vectors.
        object.__setattr__(settings, "embedding_model", "other/model")
        store._embedder = FakeEmbedder()
        store._encode_cached(["phở"])
        assert store._embedder.encoded == ["phở"]


def check_cosine_scale() -> None:
    from config import _EMBEDDING_DEFAULTS
    from data_store import rescale_cosine

    span = _EMBEDDING_DEFAULTS["intfloat/multilingual-e5-small"][2]
    cosine = np.array([0.0, span[0], 0.80, 0.85, span[1], 1.0], dtype="float32")
    scaled = rescale_cosine(cosine, span)
    assert (np.diff(scaled) >= 0).all() and scaled[2] < scaled[3]
    assert scaled[0] == 0 and scaled[-1] == 1  # clipped, not extrapolated
    # A model without a range keeps its own cosines, negative ones included.
    raw = np.array([-0.1, 0.5], dtype="float32")
    assert rescale_cosine(raw, None) is raw
    assert "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" not in _EMBEDDING_DEFAULTS


def check_condensed_ndcg() -> None:
    from benchmark import condensed, ir_scores

    pooled = {"complete": False, "judgments": [
        {"id": "a", "grade": 3}, {"id": "b", "grade": 0}, {"id": "c", "grade": None},
    ]}
    # Unjudged places ("c" has no grade yet, "x" was never pooled) do not push
    # a judged one down; a judged 0 still does.
    assert condensed(["x", "c", "a", "b"], pooled) == ["a", "b"]
    assert ir_scores(["x", "c", "a"], pooled)["ndcg"] < 1
    assert ir_scores(condensed(["x", "c", "a"], pooled), pooled)["ndcg"] == 1
    assert ir_scores(condensed(["b", "a"], pooled), pooled)["ndcg"] < 1
    # On a complete query, missing from the judgments means judged 0.
    complete = {**pooled, "complete": True}
    assert condensed(["x", "a"], complete) == ["x", "a"]


def check_verdict() -> None:
    from review_insights import verdict

    # Client report: price at 2 praising + 2 neutral showed "50%" under strengths.
    assert verdict(2, 0, 2) == "mixed"
    # Food at 58% positive is mixed, and now by the same rule as price.
    assert verdict(7, 5, 0) == "mixed"
    assert verdict(7, 1, 2) == "positive"
    assert verdict(1, 6, 1) == "negative"
    # Only neutral mentions are not a complaint.
    assert verdict(0, 0, 5) == "mixed"
    assert verdict(0, 0, 0) == "mixed"


def check_time_and_party() -> None:
    import re
    from intent import parse_intent

    # "tối nay" means open at 19:00, including windows past midnight.
    assert search._is_open_at("17:00 - 23:00", search.TIME_TAG_MINUTES["tối"])
    assert not search._is_open_at("06:00 - 11:00", search.TIME_TAG_MINUTES["tối"])
    assert search._is_open_at("18:00 - 02:00", search.TIME_TAG_MINUTES["đêm"])
    assert search._is_open_at("", 0)  # unknown hours are not a violation

    intent = parse_intent("nhóm 5 người, tối nay, lẩu 150k/người, Quận 5")
    assert intent.party_size == 5 and intent.price_max == 150000
    assert "lẩu" in intent.dishes and "tối" in intent.time_tags
    assert parse_intent("bánh tằm cay cà mau").dishes[0] == "bánh tằm"

    assert re.search(search.SOLO_FORMAT_RE, "lục bồ đề - lẩu chay 1 người")
    assert not re.search(search.SOLO_FORMAT_RE, "lẩu 11 người")

    # A thin result names the filters that thinned it.
    from chat import _filters_applied
    said = _filters_applied(intent, "vi")
    assert "mở cửa buổi tối" in said and "giá ≤ 150.000đ" in said, said
    assert "bỏ quán suất 1 người" in said


def check_aspect_cutoff() -> None:
    from datetime import datetime, timezone
    from aspect_index import _needs_work

    cutoff = datetime(2026, 10, 27, 14, 33, 16, tzinfo=timezone.utc)
    old = {"aspectsAt": datetime(2026, 9, 1)}           # naive UTC, as Mongo returns
    done = {"aspectsAt": datetime(2026, 10, 27, 14, 40)}
    assert _needs_work(old, {}, False, cutoff)
    assert not _needs_work(done, {}, False, cutoff)      # resuming skips finished ones
    assert not _needs_work(old, {}, False)               # no cutoff: old entries are fresh
    assert _needs_work({}, {}, False, cutoff)            # never indexed


if __name__ == "__main__":
    check_aspect_cutoff()
    check_radius()
    check_embedding_cache()
    check_cosine_scale()
    check_condensed_ndcg()
    check_verdict()
    check_time_and_party()

    print("ranking self-checks passed")
