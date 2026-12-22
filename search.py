# -*- coding: utf-8 -*-
"""Filter-then-rank recommendation engine.

Implements the philosophy stated in ``AI_Workflow.md`` — *filter first, then
rank* — with a hybrid relevance score.

Pipeline
--------
1. **Hard filters** (a row either qualifies or it does not): location, time
   tags, explicit exclusions, price bounds, minimum rating, open-now.
   Each filter is skipped rather than applied if it would empty the result
   set, so a query is never answered with nothing just because one
   over-specific constraint failed.
2. **Relevance** = weighted blend of
   * exact / prefix name match (dominant, for "Phở Thìn Lò Đúc"),
   * dish-tag overlap,
   * TF-IDF char-ngram similarity (robust to missing diacritics),
   * embedding cosine similarity (true synonyms: "đồ biển" ~ "hải sản"),
   * small quality and proximity priors -- the quality prior uses the
     review-count-shrunk rating, not the raw one, so a 10.0 backed by a single
     review cannot outrank a well-reviewed 8.
3. **Ordering** by the criterion the intent asked for.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

import knowledge as kb
import text_utils as tu
from config import settings
from data_store import Snapshot, store
from intent import Intent, parse_intent
import llm_parser

logger = logging.getLogger(__name__)

# Ranking is CPU-bound Python, so requests doing it side by side only fight for
# the interpreter: all of them finish later and /health is starved meanwhile.
_rank_lock = threading.Lock()

# Relevance weights. Name match dominates so that searching a restaurant by
# name always surfaces it, whatever its rating.
W_NAME_EXACT = 6.0
W_NAME_PREFIX = 3.0
W_NAME_PARTIAL = 1.8
W_DISH_TAG = 1.2
W_DISH_IN_NAME = 0.9
W_TFIDF = 1.0
W_SEMANTIC = 1.5
W_ADJECTIVE = 0.35
W_RATING_PRIOR = 0.25
W_PROXIMITY_PRIOR = 0.30

# Rating weight used once the dish filter has already matched.
#
# At that point every surviving row genuinely serves the dish, so lexical
# similarity has nothing left to contribute and merely favours short names:
# a search for "phở" led with a 5.0-rated "Phở Cuốn Hà Nội" ahead of 350 other
# pho places, purely because its name is mostly the word "phở". With the
# category settled, quality is what the user is actually choosing on.
#
# Deliberately NOT applied to name-like queries. Raising this weight globally
# was tried and broke name search outright -- "Phở Thìn Lò Đúc" started
# returning "Phở Cần Thơ" -- so it is gated on `intent.name_like` being false.
W_RATING_PRIOR_CATEGORICAL = 3.0

# Weight for an aspect the user asked about ("sạch sẽ", "chỗ đậu xe").
#
# Large enough to reorder a result set, small enough that it cannot lift an
# irrelevant restaurant past a relevant one: the content floor has already
# decided what is in the running, and this only sorts within it.
W_ASPECT = 1.6

# Penalty for an aspect the user asked not to be complained about.
#
# Slightly smaller than the reward, on purpose. Asking for praise is a positive
# preference and should be able to reorder a list; asking to avoid complaints
# is a veto on the worst offenders and should mostly leave the rest alone.
W_ASPECT_AVOID = 1.2

# --------------------------------------------------------------------------
# Diversity
#
# Ranking purely on score produces lists like
#
#     Phở — Quận 1 — 9.3
#     Phở — Quận 1 — 9.2
#     Phở — Quận 1 — 9.2
#     Phở — Quận 1 — 9.1
#
# which is four ways of saying the same thing. Somebody scanning a result list
# is choosing, and four near-identical options is a worse set to choose from
# than three of those plus something different, even if the fourth scores a
# little lower.
#
# So the top of the list is re-picked greedily: at each step take the row with
# the best score minus a penalty for how much it repeats what has already been
# taken. The penalty is capped well below the score range, so a genuinely
# better restaurant still wins -- this breaks up ties and near-ties, it does
# not overrule real differences.
DIVERSITY_PENALTY = 0.55

# Beyond this depth nobody is comparing rows side by side any more.
DIVERSITY_DEPTH = 12

# What counts as "the same kind of thing", and how much each repeat costs.
SAME_DISH_COST = 0.55
SAME_DISTRICT_COST = 0.30

# Fewer mentions than this is not evidence. A restaurant below the bar scores
# zero for that aspect -- not negative -- because "nobody mentioned the
# parking" and "the parking is bad" are different claims, and only one of them
# is supported. Matches aspect_index.MIN_MENTIONS.
ASPECT_MIN_MENTIONS = 3.0

# Rows farther than this are dropped when the user asked for "near me".
NEARBY_RADIUS_KM = 20.0

# With a known position and no place named, results stay local. Measured from
# Quận 1: "lẩu" led with a Cần Thơ place 131 km away and listed one in Đà Nẵng
# 610 km away, and "trời mưa nên ăn gì" put Khánh Hòa (303 km) second -- the
# proximity prior is small next to the rating prior, so it never won. Each
# radius is tried in turn and kept if it leaves enough to choose from.
DEFAULT_RADII_KM = (15.0, 50.0)
MIN_LOCAL_RESULTS = 5

SOLO_FORMAT_RE = r"(?<!\w)(?:1|một) người(?!\w)"

# Minimum query-match evidence (priors excluded) for a result to count as a
# real hit. char-ngram TF-IDF gives every row a small non-zero score, so the
# floor has to sit above that noise rather than at zero.
#
# Calibrated against the real 5,700-row dataset rather than guessed. Measured
# peak content score per query:
#     real      "bún bò huế" 8.62 · "phở" 5.72 · "bánh mì" 5.58
#               "cà phê trứng" 3.13 · "Phở Thìn Lò Đúc" 2.80 · worst 1.33
#     nonsense  "zzzqqq" 0.28 · "qwertyuiop" 0.16 · "asdfgh" 0.14
# 0.8 sits ~3x above the nonsense ceiling and ~1.6x below the weakest real
# query. The original 0.12 was inside the noise band, so a nonsense query
# returned the whole database ranked by rating.
MIN_CONTENT_SCORE = 0.8

# For a query with nothing understood: the lexical share (TF-IDF plus name
# match) that must be present. Measured: nonsense strings 0.14-0.25, real
# words 0.28+, and any name match adds at least W_NAME_PARTIAL.
MIN_LEXICAL_SCORE = 0.27


@dataclass
class SearchResult:
    intent: Intent
    rows: pd.DataFrame
    total_before_ranking: int
    relaxed_filters: list[str]

    @property
    def sort_by(self) -> str:
        return self.intent.sort_by


def _distance_column(frame: pd.DataFrame, gps: list[float] | None) -> pd.Series:
    """Per-row distance from the user, or the unknown sentinel."""
    if not gps or len(gps) != 2:
        return pd.Series(
            [tu.UNKNOWN_DISTANCE] * len(frame), index=frame.index, dtype="float64"
        )
    user_lat, user_lon = gps[0], gps[1]
    # Vectorized haversine: the original applied a Python function per row,
    # which dominated request time on a few thousand restaurants.
    lat = np.radians(frame["lat"].to_numpy(dtype="float64"))
    lon = np.radians(frame["lon"].to_numpy(dtype="float64"))
    lat0 = np.radians(float(user_lat))
    lon0 = np.radians(float(user_lon))
    d_lat = lat - lat0
    d_lon = lon - lon0
    a = (
        np.sin(d_lat / 2) ** 2
        + np.cos(lat0) * np.cos(lat) * np.sin(d_lon / 2) ** 2
    )
    distance = tu.EARTH_RADIUS_KM * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    # Rows with no usable coordinates must not look like they are next door.
    missing = (
        (frame["lat"].to_numpy() == 0) & (frame["lon"].to_numpy() == 0)
    ) | ~np.isfinite(distance)
    distance = np.where(missing, tu.UNKNOWN_DISTANCE, distance)
    return pd.Series(distance, index=frame.index, dtype="float64")


def _apply_filter(
    frame: pd.DataFrame,
    mask: pd.Series,
    label: str,
    relaxed: list[str],
    minimum: int = 1,
) -> pd.DataFrame:
    """Apply ``mask`` unless doing so would leave fewer than ``minimum`` rows.

    Dropping an over-specific constraint beats returning an empty page: a
    user asking for "bún bò dưới 30k ở Quận 1" would rather see the cheapest
    bún bò in Quận 1 than nothing at all. Anything relaxed is reported back
    so the UI can say so.
    """
    filtered = frame[mask]
    if len(filtered) >= minimum:
        return filtered
    relaxed.append(label)
    return frame


def _apply_radius(
    frame: pd.DataFrame, radii: tuple[float, ...], relaxed: list[str]
) -> pd.DataFrame:
    """Keep the nearest radius that still leaves a real choice.

    Short of a real choice, a few local places still beat a list led by one
    in another province: "lẩu mắm" from Quận 1 has three within 50 km, and
    without this the Cần Thơ ones 131 km away took the top of the list.
    """
    for radius in radii:
        mask = frame["distance_km"] <= radius
        if mask.sum() >= MIN_LOCAL_RESULTS:
            return frame[mask]
    if mask.any():
        return frame[mask]
    relaxed.append("radius")
    return frame


def _location_mask(frame: pd.DataFrame, intent: Intent) -> pd.Series | None:
    """District match preferred; fall back to the whole city."""
    if intent.districts:
        mask = frame["district"].isin(intent.districts)
        if mask.any():
            return mask
    if intent.cities:
        return frame["city"].isin(intent.cities)
    if intent.districts:
        return frame["district"].isin(intent.districts)
    return None


# Written as one word in the data, so whole-word matching alone would miss them.
COMPOUND_WORDS = {"steak": ["beefsteak"]}


def _word_pattern(needles: list[str]) -> re.Pattern[str] | None:
    """Matches any needle as whole words in normalised text; None for no needle.

    As a plain substring "ốc" was found in "chính gốc" and "quốc" (119 of 261
    hits), "âu" in "châu" (365 of 379) and "lươn" in "lương".
    """
    words = [tu.normalize(needle) for needle in needles]
    words += [extra for word in words for extra in COMPOUND_WORDS.get(word, [])]
    # Same as (?<!\w)word(?!\w), with the lookbehind after the first letter: a
    # pattern that starts with a literal is scanned 3-6 times faster.
    forms = [
        rf"{re.escape(word[0])}(?<!\w.){re.escape(word[1:])}(?!\w)"
        for word in words if word
    ]
    return re.compile("|".join(forms)) if forms else None


def _tag_contains(frame: pd.DataFrame, needles: list[str]) -> pd.Series:
    """True where any needle appears, as whole words, in the tags or name."""
    pattern = _word_pattern(needles)
    if pattern is None:
        return pd.Series(True, index=frame.index)
    # The bar keeps the last tag and the first word of the name from reading
    # as one phrase.
    blob = frame["tags_norm"] + " | " + frame["name_norm"]
    return blob.str.contains(pattern, na=False)


def _column_contains(frame: pd.DataFrame, column: str, needle: str) -> np.ndarray:
    """The same whole-word test on one column, for scoring."""
    pattern = _word_pattern([needle])
    if pattern is None:
        return np.zeros(len(frame), dtype=bool)
    return frame[column].str.contains(pattern, na=False).to_numpy(dtype=bool)


def _broaden(dish: str) -> list[str]:
    """Progressively more general forms of a dish name, most specific first.

    "cà phê trứng" -> ["cà phê trứng", "cà phê"]

    Used so a narrow dish that nothing matches falls back to its category
    instead of being abandoned. Only prefixes that are themselves known tags
    are offered, so "bún bò" is a valid fallback for "bún bò huế" but
    "hột vịt" is not invented as a fallback for "hột vịt lộn".
    """
    words = dish.split()
    forms = [dish]
    for cut in range(len(words) - 1, 0, -1):
        candidate = " ".join(words[:cut])
        if candidate in kb.DISH_TAGS:
            forms.append(candidate)
    return forms


def _apply_dish_filter(
    frame: pd.DataFrame, intent: Intent, relaxed: list[str]
) -> pd.DataFrame:
    """Keep rows serving the requested dish, broadening before giving up.

    For "cà phê trứng ở Hoàn Kiếm" there is no egg coffee in Hoàn Kiếm, so the
    plain filter emptied the set, relaxed itself, and the query was answered
    with a pizza place — the highest-rated row in the district. Now it retries
    with "cà phê" first; only if even that finds nothing is the filter recorded
    as relaxed, and the caller then applies the relevance floor so a
    dish-less answer comes back empty rather than arbitrary.
    """
    ladders = [_broaden(dish) for dish in intent.dishes]
    # Walk broadening levels together. zip() would truncate to the shortest
    # ladder, so a two-dish query where only one dish can broaden would never
    # reach the broadened level at all; clamping each ladder to its most
    # general form instead keeps every level reachable.
    depth = max(len(ladder) for ladder in ladders)
    for level in range(depth):
        attempt = [ladder[min(level, len(ladder) - 1)] for ladder in ladders]
        matches = frame[_tag_contains(frame, attempt)]
        if not matches.empty:
            if attempt != intent.dishes:
                relaxed.append("dish_broadened")
            return matches

    relaxed.append("dish")
    return frame


# The restaurants' clock. datetime.now() is the server's, and the Space runs on
# UTC, so "đang mở cửa" was answered seven hours off. Vietnam has no DST.
VN_TZ = timezone(timedelta(hours=7))

# The minute each time word stands for, so "tối nay" asks for a place open at
# 19:00 rather than one a crawler happened to tag "tối".
TIME_TAG_MINUTES = {
    "sáng": 8 * 60, "trưa": 12 * 60, "chiều": 15 * 60, "tối": 19 * 60,
    "đêm": 23 * 60, "ăn đêm": 23 * 60,
}


def _is_open_now(hours: str) -> bool:
    now = datetime.now(VN_TZ)
    return _is_open_at(hours, now.hour * 60 + now.minute)


def _is_open_at(hours: str, minutes_now: int) -> bool:
    """Parse "07:00 - 22:00 | 06:00-11:00" style strings.

    Unknown hours count as open: the original returned ``False``, which
    silently hid every restaurant whose hours had not been crawled.
    """
    if not isinstance(hours, str) or not hours.strip():
        return True
    for window in hours.replace("|", ",").split(","):
        parts = [part.strip() for part in window.split("-")]
        if len(parts) != 2:
            continue
        try:
            start_h, start_m = (int(v) for v in parts[0].split(":")[:2])
            end_h, end_m = (int(v) for v in parts[1].split(":")[:2])
        except (ValueError, IndexError):
            continue
        start = start_h * 60 + start_m
        end = end_h * 60 + end_m
        if start <= end:
            if start <= minutes_now <= end:
                return True
        else:  # window crosses midnight
            if minutes_now >= start or minutes_now <= end:
                return True
    return False


def _relevance(
    frame: pd.DataFrame, intent: Intent, snapshot: Snapshot, dish_matched: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Blended relevance for every row of ``frame``, a part of ``snapshot``.

    Returns ``(total, content, semantic)``. ``content`` excludes the rating and
    proximity priors, so the caller can tell "this row actually matches the
    query" apart from "this row is merely popular" — a distinction the ranker
    needs to answer a nonsense query with nothing instead of with everything.
    """
    size = len(frame)
    if size == 0:
        empty = np.zeros(0, dtype="float32")
        return empty, empty, empty

    scores = np.zeros(size, dtype="float32")
    semantic_part = np.zeros(size, dtype="float32")
    positions = frame.index.to_numpy()

    # --- lexical + semantic similarity, computed over the whole store then
    #     projected onto the surviving rows (cheaper than re-vectorizing).
    query_text = intent.search_text
    if query_text:
        tfidf = snapshot.tfidf_scores(query_text)
        scores += W_TFIDF * tfidf[positions].astype("float32")
        semantic = snapshot.semantic_scores(query_text)
        semantic_part = W_SEMANTIC * semantic[positions].astype("float32")
        scores += semantic_part

    # --- name matching, the strongest signal for a named search
    name_query = tu.normalize(intent.raw_query)
    if len(name_query) >= 3:
        names = frame["name_norm"].to_numpy()
        folded_query = tu.fold(name_query)
        for i, name in enumerate(names):
            if not name:
                continue
            if name == name_query:
                scores[i] += W_NAME_EXACT
            elif name.startswith(name_query) or name_query.startswith(name):
                scores[i] += W_NAME_PREFIX
            elif name_query in name or tu.fold(name).find(folded_query) >= 0:
                scores[i] += W_NAME_PARTIAL

    # --- dish tags
    if intent.dishes:
        for dish in intent.dishes:
            scores[_column_contains(frame, "tags_norm", dish)] += W_DISH_TAG
            scores[_column_contains(frame, "name_norm", dish)] += W_DISH_IN_NAME

    # --- soft preferences
    if intent.adjectives:
        for adjective in intent.adjectives:
            scores[_column_contains(frame, "tags_norm", adjective)] += W_ADJECTIVE

    # Everything above is evidence that the row matches the query itself.
    content = scores.copy()

    # --- quality prior, normalized to 0..1.
    # Uses the shrunk rating the backend computed (see the shrinkage note in
    # data_store): the raw value would let a 10.0 backed by a single review
    # outrank a well-reviewed 7.9.
    #
    # Weight depends on whether the category is already settled. Once the dish
    # filter has matched, every candidate is relevant and quality decides;
    # otherwise the prior stays small so it cannot outweigh a name match.
    rating_column = (
        "rating_adjusted" if "rating_adjusted" in frame.columns else "rating"
    )
    rating = frame[rating_column].to_numpy(dtype="float32")
    rating_weight = (
        W_RATING_PRIOR_CATEGORICAL
        if (dish_matched and not intent.name_like)
        else W_RATING_PRIOR
    )
    scores += rating_weight * np.clip(rating / 10.0, 0.0, 1.0)

    # --- aspect priors, from the precomputed review verdicts
    #
    # Asking for "quán ăn sạch sẽ" used to be answered by matching that string
    # against the tag list, which finds only the places a crawler labelled and
    # misses every place whose reviewers said so. This ranks on what the
    # reviews actually say. Restaurants the aspect index has not reached yet
    # score zero, so a partial index quietly adds nothing rather than breaking.
    for key in intent.aspects:
        ratio_column, count_column = f"aspect_{key}", f"aspect_{key}_n"
        if ratio_column not in frame.columns:
            continue
        ratio = frame[ratio_column].to_numpy(dtype="float32")
        mentions = frame[count_column].to_numpy(dtype="float32")
        evidenced = mentions >= ASPECT_MIN_MENTIONS
        prior = np.zeros(size, dtype="float32")
        prior[evidenced] = np.clip(ratio[evidenced], 0.0, 1.0)
        scores += W_ASPECT * prior

    # --- aspect penalties, for "đừng bị chê phục vụ"
    #
    # Scaled by how negative the reviews are, so a place people mildly grumbled
    # about is docked less than one they complained about outright. Places with
    # no evidence are untouched: not being mentioned is not a complaint.
    for key in intent.aspect_avoid:
        ratio_column, count_column = f"aspect_{key}", f"aspect_{key}_n"
        if ratio_column not in frame.columns:
            continue
        ratio = frame[ratio_column].to_numpy(dtype="float32")
        mentions = frame[count_column].to_numpy(dtype="float32")
        evidenced = mentions >= ASPECT_MIN_MENTIONS
        penalty = np.zeros(size, dtype="float32")
        penalty[evidenced] = 1.0 - np.clip(ratio[evidenced], 0.0, 1.0)
        scores -= W_ASPECT_AVOID * penalty

    # --- proximity prior, only when a distance is actually known
    if "distance_km" in frame.columns:
        distance = frame["distance_km"].to_numpy(dtype="float32")
        known = distance < tu.UNKNOWN_DISTANCE
        prior = np.zeros(size, dtype="float32")
        prior[known] = 1.0 / (1.0 + distance[known] / 5.0)
        scores += W_PROXIMITY_PRIOR * prior

    return scores, content, semantic_part


def _order(frame: pd.DataFrame, intent: Intent) -> pd.DataFrame:
    """Sort by the criterion the query asked for, with sensible tie-breaks."""
    if intent.sort_by == "distance":
        return frame.sort_values(
            ["distance_km", "relevance"], ascending=[True, False]
        )
    if intent.sort_by == "price":
        # Rows with an unknown price go last rather than first.
        frame = frame.assign(
            _price_key=frame["price"].replace(0, np.nan)
        )
        return frame.sort_values(
            ["_price_key", "rating_adjusted"], ascending=[True, False],
            na_position="last",
        ).drop(columns="_price_key")
    if intent.sort_by == "rating":
        # "ngon nhất" should mean reliably well rated, so order by the shrunk
        # rating and break ties on the raw one.
        key = "rating_adjusted" if "rating_adjusted" in frame.columns else "rating"
        return frame.sort_values(
            [key, "rating", "relevance"], ascending=[False, False, False]
        )
    return frame.sort_values(
        ["relevance", "rating"], ascending=[False, False]
    )


# The dish vocabulary, longest first, folded once. Used to read a dish out of
# a restaurant's tags: the tags arrive space-joined, so the individual tags
# cannot be recovered by splitting, but they can be recognised.
_DISH_TAGS_FOLDED = sorted(
    ((tu.fold(tag), tag) for tag in kb.DISH_TAGS),
    key=lambda pair: len(pair[0]),
    reverse=True,
)


def _primary_dish(tags_text: str) -> str:
    """The dish a restaurant's tags name, or "" when none of them do."""
    folded = tu.fold(str(tags_text or ""))
    if not folded:
        return ""
    for needle, _original in _DISH_TAGS_FOLDED:
        if needle and needle in folded:
            return needle
    return ""


def _diversify(frame: pd.DataFrame, intent: Intent) -> pd.DataFrame:
    """Re-pick the head of the list so it is not four of the same thing.

    Skipped when the user asked for a particular ordering, because distance,
    price and rating orders are instructions and reshuffling them would ignore
    what was asked. Skipped for name-like queries too: searching a restaurant by
    name should return it and its near-twins, which is exactly the redundancy
    this would otherwise break up.
    """
    if intent.sort_by != "relevance" or intent.name_like:
        return frame
    depth = min(DIVERSITY_DEPTH, len(frame))
    if depth < 3:
        return frame

    head = frame.head(depth)
    scores = head["relevance"].to_numpy(dtype="float64")
    dishes = [_primary_dish(text) for text in head["tags"]]
    districts = [tu.fold(str(value or "")) for value in head["district"]]

    chosen: list[int] = []
    remaining = set(range(depth))
    seen_dishes: dict[str, int] = {}
    seen_districts: dict[str, int] = {}

    while remaining:
        best_index, best_value = None, None
        for index in remaining:
            penalty = 0.0
            if dishes[index]:
                penalty += SAME_DISH_COST * seen_dishes.get(dishes[index], 0)
            if districts[index]:
                penalty += SAME_DISTRICT_COST * seen_districts.get(
                    districts[index], 0
                )
            value = scores[index] - min(penalty, DIVERSITY_PENALTY)
            if best_value is None or value > best_value:
                best_index, best_value = index, value
        chosen.append(best_index)
        remaining.discard(best_index)
        if dishes[best_index]:
            seen_dishes[dishes[best_index]] = seen_dishes.get(dishes[best_index], 0) + 1
        if districts[best_index]:
            seen_districts[districts[best_index]] = (
                seen_districts.get(districts[best_index], 0) + 1
            )

    return pd.concat([head.iloc[chosen], frame.iloc[depth:]])


# Taste nudges. Small next to a matched dish (W_DISH_TAG 1.2) so a saved taste
# for phở never pulls phở above the bún bò that was asked for; enough to break
# ties among places that all fit the question.
W_PREFERENCE_TAG = 0.25
W_PREFERENCE_TAG_MAX = 0.5
W_HOME_CITY = 0.4
HOME_CITY_NAMES = {"hanoi": "Hà Nội", "hcmc": "TPHCM", "danang": "Đà Nẵng"}


def _preference_boost(
    frame: pd.DataFrame, intent: Intent, prefs: dict | None, has_gps: bool
) -> np.ndarray:
    boost = np.zeros(len(frame), dtype="float32")
    if not prefs or frame.empty:
        return boost
    for tag in (prefs.get("favorite_tags") or [])[:12]:
        boost[_column_contains(frame, "tags_norm", tag)] += W_PREFERENCE_TAG
    boost = np.minimum(boost, W_PREFERENCE_TAG_MAX)
    # The home city stands in for a location only when the query names no
    # place and the device sent none.
    city = HOME_CITY_NAMES.get(str(prefs.get("home_city") or ""))
    if city and not has_gps and not intent.districts and not intent.cities:
        boost += np.where(frame["city"].to_numpy() == city, W_HOME_CITY, 0.0).astype("float32")
    return boost


def _names_contain(frame: pd.DataFrame, text: str) -> bool:
    """Whether ``text`` (accent-insensitive) appears in any restaurant name."""
    folded = tu.fold(text or "").strip()
    if len(folded) < 3:
        return False
    if "name_folded" not in frame.columns:
        names = frame["name_norm"].map(tu.fold)
    else:
        names = frame["name_folded"]
    # Every word, not the phrase: "thìn lò đúc" names "Phở Thìn - 13 Lò Đúc".
    mask = None
    for word in folded.split():
        hit = names.str.contains(word, regex=False, na=False)
        mask = hit if mask is None else (mask & hit)
    return bool(mask is not None and mask.any())


def read_intent(
    query: str, has_gps: bool = False, frame: pd.DataFrame | None = None
) -> Intent:
    """``query`` as search reads it: the rules, checked against the restaurant
    names, then the language model for what they could not read."""
    if frame is None:
        frame = store.frame
    intent = parse_intent(query, has_gps=has_gps)
    if frame.empty:
        return intent

    # A concept inside a restaurant's name: "Cốm Phố Cổ Hàng Than" is a
    # place, not a request for the old quarter. When every word of a query of
    # three or more words sits in one name, read it again without concepts.
    if intent.concepts and len(tu.normalize(query).split()) >= 3:
        words = re.sub(r"[^\w\s]", " ", tu.normalize(query))
        if _names_contain(frame, words):
            intent = parse_intent(query, has_gps=has_gps, use_concepts=False)

    # A query the rules could not read goes to the language-model parser --
    # unless the unread words are a restaurant's name, which the name match
    # below already answers and which the model would only discard.
    if (
        llm_parser.enabled()
        and intent.confidence <= settings.llm_confidence_gate
        and not _names_contain(frame, intent.free_text)
    ):
        intent = llm_parser.refine(intent, query)
    return intent


def _soft_match_mask(
    frame: pd.DataFrame, intent: Intent, content: np.ndarray, semantic: np.ndarray
) -> np.ndarray:
    """Rows showing something of what was asked, when no dish filtered them.

    Preferences only rank, so for "quán lãng mạn" every place is a candidate.
    Ordering all of them by price would answer "rẻ hơn" with the cheapest
    places in the country, romantic or not.
    """
    mask = np.zeros(len(frame), dtype=bool)
    if intent.adjectives:
        mask |= _tag_contains(frame, intent.adjectives).to_numpy(dtype=bool)
    for key in intent.aspects:
        mask |= (
            (frame[f"aspect_{key}_n"] >= ASPECT_MIN_MENTIONS)
            & (frame[f"aspect_{key}"] >= 0.5)
        ).to_numpy(dtype=bool)
    if intent.free_text:
        # The floors a search for unread words has to clear, applied per row.
        mask |= (content >= MIN_CONTENT_SCORE) & (content - semantic >= MIN_LEXICAL_SCORE)
    return mask


def search(
    query: str,
    user_gps: list[float] | None = None,
    city_filter: str | None = None,
    limit: int | None = None,
    candidate_ids: list[str] | None = None,
    prefs: dict | None = None,
    intent: Intent | None = None,
) -> SearchResult:
    """Run the full filter-then-rank pipeline for ``query``.

    ``prefs`` -- the signed-in diner's saved tastes and home city -- only nudge
    the order; they never remove a result.

    ``intent`` -- an intent the caller already built, such as a chat follow-up
    merged with the turns before it. Searched as given; ``query`` is not read.
    """
    store.ensure_fresh()
    # One snapshot throughout: a refresh may swap the store's at any moment.
    snapshot = store.snapshot
    frame = snapshot.frame
    has_gps = bool(user_gps and len(user_gps) == 2)
    intent_given = intent is not None
    if intent is None:
        intent = read_intent(query, has_gps, frame)

    if frame.empty:
        return SearchResult(intent, frame, 0, [])

    # Not around read_intent, which may wait seconds for the language model.
    with _rank_lock:
        return _filter_and_rank(
            snapshot, query, intent, intent_given, user_gps if has_gps else None,
            city_filter, limit, candidate_ids, prefs,
        )


def _filter_and_rank(
    snapshot: Snapshot,
    query: str,
    intent: Intent,
    intent_given: bool,
    user_gps: list[float] | None,
    city_filter: str | None,
    limit: int | None,
    candidate_ids: list[str] | None,
    prefs: dict | None,
) -> SearchResult:
    frame = snapshot.frame
    has_gps = user_gps is not None
    working = frame.copy()
    working["distance_km"] = _distance_column(working, user_gps)
    relaxed: list[str] = []

    # An explicit candidate list from the caller wins over everything.
    if candidate_ids:
        subset = working[working["id"].isin(candidate_ids)]
        if not subset.empty:
            working = subset

    # --- 1. hard filters -------------------------------------------------
    location_mask = _location_mask(working, intent)
    if location_mask is not None:
        working = _apply_filter(working, location_mask, "location", relaxed)
    elif city_filter:
        canonical = kb.CITY_KEY_ALIASES.get(
            tu.normalize(city_filter).replace(" ", ""), city_filter
        )
        pattern = kb.CITY_PATTERNS.get(canonical)
        mask = (
            working["address"].str.contains(pattern, na=False)
            if pattern is not None
            else working["city"].str.contains(canonical, case=False, na=False)
        )
        working = _apply_filter(working, mask, "city_filter", relaxed)
    elif intent.sort_by == "distance" and has_gps:
        working = _apply_filter(
            working, working["distance_km"] <= NEARBY_RADIUS_KM, "radius", relaxed
        )

    if intent.time_tags:
        # The tag, or opening hours that cover that time of day.
        mask = _tag_contains(working, intent.time_tags)
        for minute in {TIME_TAG_MINUTES[t] for t in intent.time_tags if t in TIME_TAG_MINUTES}:
            mask |= working["opening_hours"].map(lambda h, m=minute: _is_open_at(h, m))
        working = _apply_filter(working, mask, "time", relaxed)

    # "nhóm 5 người": capacity is not in the data, but a place whose name sells
    # a one-person format ("Lẩu Chay 1 Người") is the wrong answer for a group.
    if intent.party_size and intent.party_size >= 2:
        solo = working["name_norm"].str.contains(SOLO_FORMAT_RE, na=False)
        working = _apply_filter(working, ~solo, "party", relaxed)

    if intent.exclude:
        refused = list(intent.exclude)
        if "hải sản" in refused:
            # A snail or crab place is not always tagged "hải sản".
            refused += [tag for tag in kb.SEAFOOD_TAGS if tag not in intent.dishes]
        working = _apply_filter(
            working, ~_tag_contains(working, refused), "exclude", relaxed
        )

    # The dish is the primary intent, so it is filtered *before* the secondary
    # budget and rating constraints. Filtering price first was actively wrong:
    # for "hải sản dưới 50k" the only seafood place was dropped for being over
    # budget, the dish filter then had nothing left to keep and relaxed itself,
    # and the query answered with a coffee shop. This order instead keeps the
    # seafood and relaxes the budget, which is what the user meant.
    if intent.dishes:
        working = _apply_dish_filter(working, intent, relaxed)
    # A clean dish match means the candidate set is already on-topic.
    dish_matched = bool(intent.dishes) and "dish" not in relaxed

    if intent.price_max:
        # Keep rows with no known price: absence of data is not a violation.
        mask = (working["price"] <= intent.price_max) | (working["price"] <= 0)
        working = _apply_filter(working, mask, "price_max", relaxed)
    if intent.price_min:
        mask = (working["price"] >= intent.price_min) | (working["price"] <= 0)
        working = _apply_filter(working, mask, "price_min", relaxed)

    if intent.min_rating:
        working = _apply_filter(
            working, working["rating_adjusted"] >= intent.min_rating, "min_rating", relaxed
        )

    if intent.open_now:
        mask = working["opening_hours"].apply(_is_open_now)
        working = _apply_filter(working, mask, "open_now", relaxed)

    # Last, so the radius widens for a rare dish instead of the dish filter
    # giving up on it. Not for a name search: "Phở Thìn Lò Đúc" asked from
    # Saigon means the Hà Nội shop. `name_like` alone is not that evidence --
    # it is set by any two unread words, "buồn nên" included -- so the words
    # must actually be in a name.
    if (
        has_gps
        and location_mask is None
        and not city_filter
        and not candidate_ids
        and intent.sort_by != "distance"
        and not (intent.name_like and _names_contain(frame, intent.free_text))
    ):
        working = _apply_radius(working, DEFAULT_RADII_KM, relaxed)

    total_before_ranking = len(working)
    if working.empty:
        return SearchResult(intent, working, 0, relaxed)

    # --- 2. rank ---------------------------------------------------------
    total_scores, content_scores, semantic_scores = _relevance(
        working, intent, snapshot, dish_matched
    )
    total_scores = total_scores + _preference_boost(working, intent, prefs, has_gps)
    working = working.assign(relevance=total_scores)

    # Two cases where a result set has to be proven relevant rather than just
    # ordered. In both, answering with whatever scored highest on the rating
    # prior looks like a broken search, so it is better to return nothing and
    # let the UI say "not found".
    #
    #  1. Nothing in the query was recognised and no text matches -- a nonsense
    #     query such as "zzzqqq".
    #  2. The dish filter was relaxed entirely, so the candidates are merely
    #     the right *place*, with no evidence of the right food.
    #
    # An explicit ranking counts as expressed intent even with no dish named:
    # "đồ ăn gần đây" asks to browse by distance and must not be rejected for
    # weak text similarity, whereas "zzzqqq" expresses nothing at all.
    dish_unmatched = "dish" in relaxed
    expressed_intent = intent.has_constraints or intent.sort_by != "relevance"
    if query and query.strip() and (not expressed_intent or dish_unmatched):
        if content_scores.max(initial=0.0) < MIN_CONTENT_SCORE:
            return SearchResult(intent, working.iloc[0:0], 0, relaxed)
        # Embedding similarity alone is not evidence: every string lands
        # somewhere in the space, and "zzzqqq" or "qwertyuiop" scored as close
        # to a restaurant (0.57-0.60) as real words do. With nothing in the
        # query understood, some lexical match -- a word or a name -- has to
        # be there too.
        if not expressed_intent:
            lexical = content_scores - semantic_scores
            if lexical.max(initial=0.0) < MIN_LEXICAL_SCORE:
                return SearchResult(intent, working.iloc[0:0], 0, relaxed)
        if dish_unmatched:
            # Some rows do carry query evidence: keep only those, so a search
            # for coffee never answers with the district's best pizza. The
            # embedding alone cleared the first floor, hence the second one.
            keep = (content_scores >= MIN_CONTENT_SCORE) & (
                content_scores - semantic_scores >= MIN_LEXICAL_SCORE
            )
            working = working[keep]
            if working.empty:
                return SearchResult(intent, working, 0, relaxed)

    if intent_given and not intent.dishes and intent.sort_by != "relevance":
        soft = _soft_match_mask(working, intent, content_scores, semantic_scores)
        # A name found nowhere stays not found; "rẻ hơn" does not change that.
        if soft.any() or (intent.name_like and not intent.has_constraints):
            working = working[soft]
            total_before_ranking = len(working)

    working = _order(working, intent)
    working = _diversify(working, intent)

    # --- 3. truncate -----------------------------------------------------
    cap = limit or settings.max_results
    return SearchResult(
        intent, working.head(cap), total_before_ranking, relaxed
    )


def explain(row: Any, intent: Intent | None) -> list[dict]:
    """Why this row is in the answer, as facts rather than sentences.

    Structured on purpose. A reason phrased here would be phrased in one
    language and would drift from the interface's wording; a reason phrased as
    {"kind": "rating", "value": 8.4, "count": 22} can be said in either, and
    cannot claim anything the row does not carry.

    Only what is actually known goes in. No distance without a position, no
    aspect without enough mentions, no dish unless the query asked for one and
    this row matched it.
    """
    if intent is None:
        return []

    reasons: list[dict] = []
    text = tu.normalize(f"{row.get('tags', '')} | {row.get('name', '')}")

    for dish in intent.dishes:
        pattern = _word_pattern([dish])
        if pattern and pattern.search(text):
            reasons.append({"kind": "dish", "value": dish})
            break

    district = str(row.get("district", "") or "")
    if district and any(tu.fold(d) == tu.fold(district) for d in intent.districts):
        reasons.append({"kind": "district", "value": district})

    price = float(row.get("price", 0) or 0)
    if price > 0 and (intent.price_max or intent.price_min):
        within = (not intent.price_max or price <= intent.price_max) and (
            not intent.price_min or price >= intent.price_min
        )
        if within:
            reasons.append(
                {"kind": "price", "value": str(row.get("price_text", "") or "")}
            )

    # The score the card beside this reason shows.
    rating = float(row.get("rating_adjusted", 0.0) or row.get("rating", 0.0) or 0.0)
    count = int(row.get("review_count", 0) or 0)
    if rating > 0 and count > 0:
        reasons.append({"kind": "rating", "value": round(rating, 1), "count": count})

    distance = float(row.get("distance_km", tu.UNKNOWN_DISTANCE))
    if distance < tu.UNKNOWN_DISTANCE:
        reasons.append({"kind": "distance", "value": round(distance, 1)})

    # Only the aspects the query asked about, only with evidence, and only
    # when the evidence actually supports the request: 43% positive on hygiene
    # is a caution, not a reason to go, and listing it as both said opposite
    # things in the same card.
    for key in intent.aspects:
        mentions = float(row.get(f"aspect_{key}_n", 0) or 0)
        ratio = float(row.get(f"aspect_{key}", 0.0) or 0.0)
        if mentions >= ASPECT_MIN_MENTIONS and ratio >= 0.5:
            reasons.append({
                "kind": "aspect",
                "aspect": key,
                "value": round(ratio * 100),
                "count": int(mentions),
            })

    return reasons


def cautions(row: Any, intent: Intent | None) -> list[dict]:
    """Things worth knowing before going, from the same evidence.

    A recommendation that only lists strengths is an advert. These come from
    the aspects the query asked about that the reviews do not support, so the
    warning is as grounded as the reason beside it.
    """
    if intent is None:
        return []
    out: list[dict] = []
    for key in list(intent.aspects) + list(intent.aspect_avoid):
        mentions = float(row.get(f"aspect_{key}_n", 0) or 0)
        ratio = float(row.get(f"aspect_{key}", 0.0) or 0.0)
        if mentions >= ASPECT_MIN_MENTIONS and ratio < 0.5:
            out.append({
                "kind": "aspect",
                "aspect": key,
                "value": round(ratio * 100),
                "count": int(mentions),
            })
    return out


def row_to_payload(row: Any, intent: Intent | None = None) -> dict:
    """Serialize one result row for the API response."""
    distance = float(row.get("distance_km", tu.UNKNOWN_DISTANCE))
    return {
        "reasons": explain(row, intent),
        "cautions": cautions(row, intent),
        "id": str(row.get("id", "")),
        "name": str(row.get("name", "")),
        "tags": str(row.get("tags", "")),
        "address": str(row.get("address", "")),
        "district": str(row.get("district", "")),
        "city": str(row.get("city", "")),
        "rating": round(float(row.get("rating", 0.0) or 0.0), 2),
        "rating_adjusted": round(float(row.get("rating_adjusted", 0.0) or 0.0), 2),
        "review_count": int(row.get("review_count", 0) or 0),
        "image_url": str(row.get("image_url", "") or ""),
        "source_url": str(row.get("source_url", "") or ""),
        "opening_hours": str(row.get("opening_hours", "") or ""),
        "price_text": str(row.get("price_text", "") or ""),
        "S_taste": round(float(row.get("relevance", 0.0) or 0.0), 4),
        "distance_km": round(distance, 2),
        "price": int(row.get("price", 0) or 0),
    }
