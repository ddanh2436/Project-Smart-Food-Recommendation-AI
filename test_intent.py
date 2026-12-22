# -*- coding: utf-8 -*-
"""Offline self-checks for the query parser (negation, money, districts, noise).

No server, database or model needed:  python test_intent.py
"""

import os
import sys
import time
import unicodedata

# Set before config is imported: a value already in the environment beats .env.
os.environ.update(
    ENABLE_SEMANTIC_SEARCH="false", ENABLE_YOLO="false", ENABLE_SENTIMENT="false",
    GEMINI_API_KEY="", MONGO_URI="", INTERNAL_API_TOKEN="", ADMIN_TOKEN="",
)
sys.stdout.reconfigure(encoding="utf-8")

import llm_parser
from config import settings
from intent import parse_intent

FAILED: list[str] = []


def check(case: str, ok: bool, got) -> None:
    """Record a failed case and go on, so one failure does not hide the rest."""
    if not ok:
        FAILED.append(f"{case}: got {got}")


def slots(query: str) -> dict:
    i = parse_intent(query)
    return {
        "dishes": i.dishes, "exclude": i.exclude, "districts": i.districts,
        "price_min": i.price_min, "price_max": i.price_max,
        "min_rating": i.min_rating, "party_size": i.party_size,
    }


def check_env() -> None:
    assert not settings.mongo_uri and not settings.gemini_api_key
    assert not settings.enable_semantic_search and not settings.enable_yolo


def check_negation() -> None:
    for query in ("phở không cay", "không cay, phở"):
        got = slots(query)
        check(f"negation {query!r}", got["dishes"] == ["phở"] and got["exclude"] == ["cay"], got)
    got = slots("không ăn phở nữa, bún bò đi")
    check("negation replaced dish", got["dishes"] == ["bún bò"] and got["exclude"] == ["phở"], got)
    got = slots("không hải sản, tôm")
    check("negation list", "hải sản" in got["exclude"] and "hải sản" not in got["dishes"], got)
    got = slots("bún trừ bún đậu")
    check("negation except", got["dishes"] == ["bún"] and got["exclude"] == ["bún đậu"], got)


def check_money() -> None:
    cases = {
        "dưới 50k": (None, 50_000),
        "phở dưới 1tr5": (None, 1_500_000),
        "từ 30k đến 60k": (30_000, 60_000),
        "trên 100k": (100_000, None),
    }
    for query, (low, high) in cases.items():
        got = slots(query)
        check(f"price {query!r}", (got["price_min"], got["price_max"]) == (low, high), got)

    got = slots("khoảng 50k")
    low, high = got["price_min"], got["price_max"]
    check("price 'khoảng 50k'", bool(low and high) and 25_000 <= low < 50_000 < high <= 75_000, got)

    for query in ("nhóm 5 người", "trên 8 điểm", "8 điểm", "quận 3", "quán ở quận 3",
                  "quán 24h", "mở cửa 24/7", "phở mở cửa 24/7 quận 1"):
        got = slots(query)
        check(f"not money {query!r}", got["price_min"] is None and got["price_max"] is None, got)

    got = slots("nhóm 5 người")
    check("party size", got["party_size"] == 5, got)
    got = slots("phở trên 8 điểm")
    check("rating floor", got["min_rating"] == 8, got)


def check_districts() -> None:
    for number in (1, 3, 10, 11, 12):
        got = slots(f"phở quận {number}")
        check(f"district {number}", got["districts"] == [f"Quận {number}"], got)
    for query in ("phở q3", "phở Q.3", "phở Q3", "phở q.3"):
        got = slots(query)
        check(f"district {query!r}", got["districts"] == ["Quận 3"], got)


def check_variants() -> None:
    standard = "phở quận 1 dưới 50k"
    want = slots(standard)
    check("standard", want["dishes"] == ["phở"] and want["districts"] == ["Quận 1"]
          and want["price_max"] == 50_000, want)
    variants = {
        "upper case": standard.upper(),
        "no diacritics": "pho quan 1 duoi 50k",
        "NFD": unicodedata.normalize("NFD", standard),
    }
    for label, query in variants.items():
        got = slots(query)
        check(f"variant {label} {query!r}", got == want, got)


def check_noise() -> None:
    parse_intent("phở quận 1 dưới 50k không cay")  # compile the patterns once
    queries = [
        "", "   ", "\n\t", "🍜🍲😋", "((*+?[", "phở ((*+?[ quận 1", "\\", "a" * 5000,
        "phở " * 1250, "không " * 830, "trừ " + "ốc, " * 1200, "1" * 5000, "1-" * 2500,
        "1.000" * 1000, "quận 1 - " * 550, "dưới " * 1000, " " * 5000,
    ]
    for query in queries:
        label = f"noise {query[:20]!r} (len {len(query)})"
        started = time.perf_counter()
        try:
            parse_intent(query)
        except Exception as exc:  # noqa: BLE001 - the case under test
            check(label, False, repr(exc))
            continue
        took = time.perf_counter() - started
        check(label, took < 1.0, f"{took:.2f}s")


def check_refusals() -> None:
    """Allergies and "had enough of it" refuse a dish instead of asking for it."""
    cases = [
        ("bị dị ứng tôm, tìm quán lẩu quận 1", ["lẩu"], ["tôm"]),
        ("dị ứng tôm, lẩu quận 1", ["lẩu"], ["tôm"]),
        ("dị ứng tôm cua ghẹ", [], ["tôm", "cua", "ghẹ"]),
        ("dị ứng hải sản mà thèm đồ nướng", ["nướng"], ["hải sản"]),
        ("lẩu cho người dị ứng hải sản", ["lẩu"], ["hải sản"]),
        ("di ung tom, tim quan lau quan 1", ["lẩu"], ["tôm"]),
        ("di ung hai san", [], ["hải sản"]),
        ("khong an pho", [], ["phở"]),
        ("allergic to shrimp, looking for pho", ["phở"], ["tôm"]),
        ("ngán phở rồi", [], ["phở"]),
        ("đừng gợi ý trà sữa nữa", [], ["trà sữa"]),
        ("quán ăn kiêng có gà luộc", ["gà luộc"], []),
        ("phở ăn hoài không ngán", ["phở"], []),
    ]
    for query, dishes, exclude in cases:
        intent = parse_intent(query)
        got = (sorted(intent.dishes), sorted(intent.exclude))
        check(query, got == (sorted(dishes), sorted(exclude)), got)

    # The model says a dish is refused: that beats the rules having seen its name.
    real = llm_parser.enabled, llm_parser._ask
    llm_parser.enabled = lambda: True
    llm_parser._ask = lambda query: {"dishes": [], "exclude": ["phở"], "clarify": False}
    try:
        query = "ngấy phở lắm"
        intent = llm_parser.refine(parse_intent(query), query)
    finally:
        llm_parser.enabled, llm_parser._ask = real
    check("model refusal wins", intent.dishes == [] and intent.exclude == ["phở"],
          (intent.dishes, intent.exclude))


if __name__ == "__main__":
    for run in (check_env, check_negation, check_money, check_districts,
                check_variants, check_refusals, check_noise):
        run()
    for line in FAILED:
        print("FAIL", line)
    assert not FAILED, f"{len(FAILED)} parser case(s) failed"
    print("intent self-checks passed")
