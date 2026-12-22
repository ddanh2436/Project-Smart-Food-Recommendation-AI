# -*- coding: utf-8 -*-
"""Small, dependency-free text and geo helpers."""

from __future__ import annotations

import functools
import math
import re
import unicodedata
from typing import Iterable

from knowledge import strip_accents

__all__ = [
    "normalize",
    "fold",
    "phrase_regex",
    "find_phrases",
    "replace_phrases",
    "remove_phrases",
    "haversine_km",
    "clean_coordinate",
    "PRICE_AMOUNT",
    "price_token_to_vnd",
    "clean_price",
    "format_price",
]

_WHITESPACE_RE = re.compile(r"\s+")
# Keep Vietnamese letters, digits and spaces; turn everything else into a space
# so "bún bò,Q1!" tokenizes the same as "bún bò Q1".
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def normalize(text: str) -> str:
    """Lowercase, NFC-normalize and collapse whitespace.

    NFC matters for Vietnamese: the same word can arrive pre-composed ("ộ")
    or decomposed ("o" + two combining marks), and the two never compare
    equal without this step.
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    return _WHITESPACE_RE.sub(" ", text).strip().lower()


def fold(text: str) -> str:
    """Normalize *and* drop diacritics, for accent-insensitive matching."""
    return strip_accents(normalize(text))


# Compiled once per phrase. One query tests several hundred vocabulary entries,
# more than ``re``'s own cache holds, so without this every query recompiled
# them all. The bound is several times the vocabulary, so it never evicts in
# normal use and stays harmless if a phrase ever comes from outside it.
@functools.lru_cache(maxsize=8192)
def phrase_regex(phrase: str) -> re.Pattern[str]:
    """Word-boundary matcher for a possibly multi-word phrase.

    The old code tested ``f" {phrase} " in f" {query} "``, which missed any
    phrase sitting next to punctuation ("phở, quận 1" never matched "phở").
    """
    return re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE)


def find_phrases(text: str, phrases: Iterable[str]) -> list[str]:
    """Return the phrases present in ``text``, consuming each match.

    ``phrases`` must be ordered longest-first so that "bún bò huế" is found
    and removed before "bún bò" gets a chance to match the same words.
    """
    haystack = text
    found: list[str] = []
    for phrase in phrases:
        if phrase_regex(phrase).search(haystack):
            found.append(phrase)
            haystack = phrase_regex(phrase).sub(" ", haystack)
    return found


def replace_phrases(text: str, mapping: dict[str, str], order: Iterable[str]) -> str:
    """Replace each phrase in ``order`` with ``mapping[phrase]``, once."""
    result = text
    for phrase in order:
        replacement = mapping[phrase]
        result = phrase_regex(phrase).sub(f" {replacement} ", result)
    return _WHITESPACE_RE.sub(" ", result).strip()


def remove_phrases(text: str, phrases: Iterable[str]) -> str:
    """Strip every given phrase from ``text``."""
    result = text
    for phrase in phrases:
        result = phrase_regex(phrase).sub(" ", result)
    return _WHITESPACE_RE.sub(" ", result).strip()


# --------------------------------------------------------------------------
# Geo
# --------------------------------------------------------------------------
EARTH_RADIUS_KM = 6371.0
UNKNOWN_DISTANCE = 9999.0


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance in km, or ``UNKNOWN_DISTANCE`` if unusable.

    Returns a large sentinel rather than raising so a single bad row cannot
    break a whole result page.
    """
    try:
        lat1, lon1, lat2, lon2 = (float(v) for v in (lat1, lon1, lat2, lon2))
    except (TypeError, ValueError):
        return UNKNOWN_DISTANCE

    # (0, 0) is in the Atlantic; for Vietnamese data it always means "missing".
    if not all(map(math.isfinite, (lat1, lon1, lat2, lon2))):
        return UNKNOWN_DISTANCE
    if (lat1 == 0 and lon1 == 0) or (lat2 == 0 and lon2 == 0):
        return UNKNOWN_DISTANCE
    if not (-90 <= lat1 <= 90 and -90 <= lat2 <= 90):
        return UNKNOWN_DISTANCE
    if not (-180 <= lon1 <= 180 and -180 <= lon2 <= 180):
        return UNKNOWN_DISTANCE

    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(d_lon / 2) ** 2
    )
    return EARTH_RADIUS_KM * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def clean_coordinate(value) -> float:
    """Parse a latitude/longitude that may use a comma decimal separator."""
    try:
        if isinstance(value, (int, float)):
            return float(value) if math.isfinite(float(value)) else 0.0
        if isinstance(value, str):
            text = value.strip().replace(",", ".")
            return float(text) if text else 0.0
    except (TypeError, ValueError):
        pass
    return 0.0


# One amount, in three groups: number, unit, and what trails the unit
# ("2 trăm rưỡi", "1tr5"). A unit must not run on into a word, or "50 trà sữa"
# is 50 million and "1.5 triệu" leaves "iệu" behind.
PRICE_AMOUNT = (
    r"(\d+(?:[.,]\d+)*)"
    r"(?:\s*(k|nghìn|ngàn|trăm(?:\s*(?:nghìn|ngàn|k))?|triệu|tr|đồng|vnđ|vnd|đ)"
    r"(?![^\W\d_])(?:\s*(rưỡi(?!\w)|(?<=tr)\d{1,3}(?!\d)))?)?"
)
# "100.000 - 200.000đ", "50k - 100k", "Dưới 100.000đ"
_PRICE_TOKEN_RE = re.compile(PRICE_AMOUNT, re.I)
_THOUSANDS_SEP_RE = re.compile(r"[.,](?=\d{3}(?!\d))")
_UNIT_VND = {
    "k": 1_000, "nghìn": 1_000, "ngàn": 1_000, "trăm": 100_000,
    "tr": 1_000_000, "triệu": 1_000_000,
}


def price_token_to_vnd(number: str, unit: str | None, tail: str | None = None) -> float:
    """VND for the three groups of ``PRICE_AMOUNT``.

    A separator groups thousands only when exactly three digits follow it
    ("50.000"); otherwise it is a decimal point ("1,5 triệu").
    """
    unit = (unit or "").lower()
    # "2 trăm" and "2 trăm nghìn" are the same amount.
    scale = _UNIT_VND.get("trăm" if unit.startswith("trăm") else unit, 1)
    try:
        amount = float(_THOUSANDS_SEP_RE.sub("", number).replace(",", "."))
        if tail:
            amount += float(f"0.{tail}") if tail.isdigit() else 0.5
        return float(round(amount * scale))
    except (ValueError, OverflowError):
        return 0.0


def clean_price(value) -> float:
    """Best-effort average price in VND from a free-text price field.

    The stored values look like "100.000 - 200.000đ". The old implementation
    concatenated every digit in the string, turning that into the nonsense
    number 100000200000. This parses each amount and averages the range.
    """
    if isinstance(value, (int, float)):
        try:
            return float(value) if math.isfinite(float(value)) else 0.0
        except (TypeError, ValueError):
            return 0.0
    if not isinstance(value, str) or not value.strip():
        return 0.0

    amounts = [
        price_token_to_vnd(*match.groups())
        for match in _PRICE_TOKEN_RE.finditer(value)
    ]
    amounts = [a for a in amounts if a > 0]
    if not amounts:
        return 0.0
    # A bare "50" almost certainly means 50k in this dataset.
    amounts = [a * 1_000 if a < 1_000 else a for a in amounts]
    return sum(amounts) / len(amounts)


def format_price(vnd: float) -> str:
    """Render a VND amount the way Vietnamese menus do."""
    if not vnd or vnd <= 0:
        return "Đang cập nhật"
    if vnd >= 1_000_000:
        return f"{vnd / 1_000_000:.1f} triệu đ".replace(".0 ", " ")
    return f"{int(round(vnd / 1_000))}k"
