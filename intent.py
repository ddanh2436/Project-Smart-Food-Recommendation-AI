# -*- coding: utf-8 -*-
"""Intent extraction for a natural-language restaurant query.

This is the "semantic brain" that ``AI_Workflow.md`` described but never
shipped. It runs entirely offline — no API key, no per-request cost — and
turns a free-text query into the structured slots the ranker needs:

    "bún bò huế ngon ở quận 1 dưới 100k, không cay"
    -> dishes=['bún bò huế'] districts=['Quận 1'] sort_by='rating'
       price_max=100000 exclude=['cay']

Improvements over the original inline parsing in ``api.py``:

* word-boundary matching, so "phở, quận 1" finds both "phở" and "Quận 1"
  (the old ``f" {tag} " in query`` form missed anything next to punctuation);
* negation — "không cay", "trừ hải sản", "no pork" become exclusions instead
  of being silently treated as things the user *wants*;
* explicit price constraints — "dưới 100k", "từ 50k đến 200k", "tầm 2 trăm";
* a minimum-rating constraint — "trên 8 điểm", "8.5 trở lên";
* open-now and party-size hints;
* the leftover free text is kept, so semantic search can still use whatever
  the rules did not understand.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import knowledge as kb
import text_utils as tu

# --------------------------------------------------------------------------
# Sort intent. Checked longest-phrase-first within each group.
# --------------------------------------------------------------------------
SORT_DISTANCE_CUES = [
    "gần đây nhất", "gần nhất", "gần đây", "quanh đây", "xung quanh",
    "cạnh đây", "gần tôi", "gần", "nearby", "closest", "near me",
]
SORT_PRICE_CUES = [
    "rẻ nhất", "giá rẻ", "bình dân", "tiết kiệm", "sinh viên", "rẻ",
    "cheapest", "budget",
]
SORT_RATING_CUES = [
    "ngon nhất", "tốt nhất", "đỉnh nhất", "nổi tiếng nhất", "review tốt",
    "đánh giá cao", "được đánh giá", "nổi tiếng", "chất lượng nhất",
    "ngon", "tốt", "best", "top rated", "highest rated",
]

# --------------------------------------------------------------------------
# Negation. A cue applies to the item that follows it, because Vietnamese
# negation is prefixed: "không ăn được hải sản". It ends with that item, since
# people type without commas: "không cay phở quận 1" still asks for phở.
# --------------------------------------------------------------------------
NEGATION_CUES = [
    "không thích", "không ăn được", "không ăn", "không muốn", "không có",
    "chẳng thích", "đừng", "ngoại trừ", "ngoài trừ", "trừ", "không",
    "no", "without", "except", "not",
    "dị ứng với", "dị ứng", "kiêng", "ngán", "chán", "allergic to",
]
# These introduce a list, so a bare comma does not end them: "trừ hải sản, ốc".
EXCEPT_CUES = {"ngoại trừ", "ngoài trừ", "trừ", "except"}
ALLERGY_CUES = {"dị ứng với", "dị ứng", "allergic to"}
# Words that start with a cue and negate nothing the user could be served.
NOT_NEGATION = ["không biết", "không rõ", "không phải nghĩ", "không gian", "không khí"]

# Straight after a cue these belong to it ("không muốn ăn hải sản"); anywhere
# later they open a new wish ("không cay và muốn ăn phở").
_WISH = r"muốn|tìm|thèm|nên|want|looking for"
_NEGATION_RE = re.compile(
    rf"(?<!\w)(?!(?:{'|'.join(NOT_NEGATION)})(?!\w))"
    r"(?!không quá \d)"  # "không quá 100k" is a ceiling
    r"(?<!ăn )(?<!không )(?<!chẳng )(?<!đừng )"  # "ăn kiêng", "ăn không ngán"
    rf"({'|'.join(sorted(NEGATION_CUES, key=len, reverse=True))})(?!\w)"
    # "có phở không hay bún", "có phở không nhỉ": a question, not a negation.
    r"(?!\s+(?:hay(?! ăn)|hoặc|và|nhỉ|ạ|vậy|bạn|hả)(?!\w))"
    rf"(?:\s+(?:{_WISH}|ăn|hề|có|còn|cần|phải|gợi ý|món)(?!\w))*",
    re.IGNORECASE,
)

# --------------------------------------------------------------------------
# Price constraints.
# --------------------------------------------------------------------------
_AMOUNT = rf"{tu.PRICE_AMOUNT}(?!\w)"  # three groups: number, unit, tail
_TO = r"\s*(?:-|–|đến|tới|to)\s*"
_PEOPLE = r"(?:người|khách|bạn|đứa|pax|people|persons?)"

_PRICE_RANGE_RE = re.compile(
    rf"(?:từ|khoảng|tầm|between)?\s*{_AMOUNT}{_TO}{_AMOUNT}",
    re.IGNORECASE,
)
_PRICE_MAX_RE = re.compile(
    rf"(?:dưới|ít hơn|không quá|tối đa|under|below|less than|max)\s*{_AMOUNT}",
    re.IGNORECASE,
)
_PRICE_MIN_RE = re.compile(
    rf"(?:trên|hơn|từ|ít nhất|above|over|at least|min)\s*{_AMOUNT}",
    re.IGNORECASE,
)
# "lẩu 150k/người", "100k một người": a budget per head, read as a ceiling.
# No cue word precedes it, so none of the rules above saw it. "1 người" counts
# only after a unit, so "11 người" is not 1k for one person.
_PRICE_PER_HEAD_RE = re.compile(
    rf"{_AMOUNT}(?:\s*(?:/\s*1?|một|mỗi)|(?<=[^\d\s])\s+1)\s*"
    r"(?:người|khách|suất|pax|person|head)",
    re.IGNORECASE,
)
_PRICE_ABOUT_RE = re.compile(
    rf"(?:khoảng|tầm|cỡ|độ|around|about)\s*{_AMOUNT}",
    re.IGNORECASE,
)

# Numbers that are not money: districts and wards, then counted things and
# times ("4-5 người", "7h30 - 9h", "30 phút"). Hidden from the rules above.
_PLACE_NUMBER_RE = re.compile(
    r"(?<!\w)(?:quận|phường|district|q|p)\.?\s*\d+", re.IGNORECASE
)
_COUNT_NUMBER_RE = re.compile(
    rf"\d+(?:[.,]\d+)?(?:{_TO}\d+(?:[.,]\d+)?)?"
    rf"(?::\d+|\s*(?:{_PEOPLE}|h\d*|giờ|phút|tiếng|sao|điểm|stars?)(?!\w))",
    re.IGNORECASE,
)
# "dưới 2km", "trong bán kính 3 km": a request for somewhere close.
_DISTANCE_RE = re.compile(
    r"(?<!\w)(?:(?:trong|phạm vi|bán kính|vòng|cách|đây|tôi|từ|khoảng|tầm|dưới"
    r"|không quá|tối đa|ít hơn|within|under|below|less than)\s*)*"
    rf"(?<![\d.,])(?<!quận )(?<!q)\d+(?:[.,]\d+)?(?:{_TO}\d+(?:[.,]\d+)?)?"
    r"\s*(?:km|cây số|mét|m)(?!\w)",
    re.IGNORECASE,
)
# "quận 1 - 3" names two districts. Not "quận 1 - 50k" or "quận 1 - 4 người".
_DISTRICT_PAIR_RE = re.compile(
    r"(?<!\w)(?:quận|q)\.?\s*(\d{1,2})\s*(?:-|–|và|hoặc|hay|đến|tới)\s*"
    rf"(1[0-2]|[1-9])(?![\w/]|[.,]\d)"
    rf"(?!\s*(?:k|nghìn|ngàn|trăm|tr|triệu|đ|{_PEOPLE}|h|giờ|sao|điểm|trở lên)(?!\w))",
    re.IGNORECASE,
)

# --------------------------------------------------------------------------
# Rating and party size.
# --------------------------------------------------------------------------
_RATING_RE = re.compile(
    r"(?:trên|hơn|từ|above|over)?\s*(?<![\d.,])(\d(?:[.,]\d)?)"
    rf"(?:{_TO}\d(?:[.,]\d)?)?\s*"
    r"(?:(?:điểm|(sao|stars?)|\/10)(?!\w)(?:\s*(?:trở lên|\+))?|trở lên|\+)",
    re.IGNORECASE,
)
_PARTY_RE = re.compile(
    rf"(?:(?:từ|ít nhất|tối đa)\s*)?(\d+)(?:{_TO}(\d+))?\s*{_PEOPLE}(?!\w)",
    re.IGNORECASE,
)
_OPEN_NOW_CUES = [
    "đang mở", "mở cửa", "giờ này", "bây giờ", "còn mở", "open now",
    "đang bán",
]

# Filler words that carry no search signal. Stripped from the leftover text so
# ``free_text`` holds only genuinely unrecognised content (usually a name).
# ---------------------------------------------------------------------------
# Aspect cues
#
# These map a phrase to one of the six aspects that aspect_index.py scores from
# real reviews. Before this, "quán ăn sạch sẽ" could only be answered by
# matching the literal string against the tag list -- which finds the 620 places
# a crawler happened to tag "Sạch sẽ" and misses every place whose reviewers
# said it was spotless. Matching the aspect instead answers from evidence.
#
# Diacritics are kept: folding conflates "chỗ" with "chờ" and "tiền" with
# "tiện", which would put complaints about waiting into the parking bucket.
# ---------------------------------------------------------------------------
ASPECT_CUES: dict[str, list[str]] = {
    "hygiene": [
        "sạch sẽ", "vệ sinh", "sạch", "gọn gàng", "clean", "hygiene",
    ],
    "service": [
        "phục vụ tốt", "phục vụ nhanh", "phục vụ nhiệt tình", "nhân viên thân thiện",
        "phục vụ chu đáo", "thái độ tốt", "friendly staff",
    ],
    "parking": [
        "chỗ đậu xe ô tô", "chỗ để ô tô", "chỗ đỗ ô tô",
        "chỗ đậu xe", "chỗ để xe", "chỗ gửi xe", "bãi đậu xe", "bãi xe",
        "đậu ô tô", "đỗ ô tô", "parking",
    ],
    "space": [
        "không gian đẹp", "không gian thoáng", "view đẹp", "quán đẹp",
        "decor đẹp", "yên tĩnh", "nice space",
    ],
    "food": [
        "đồ ăn ngon", "món ăn ngon", "đồ ăn tươi", "nấu ngon",
    ],
    "price": [
        "giá hợp lý", "giá tốt", "đáng tiền", "giá mềm",
    ],
}

# The plain noun for each aspect, used by the avoidance patterns below. The
# cue lists above are phrases that already imply "and it should be good"; these
# are the bare nouns, which only mean something once a marker says which way.
ASPECT_NOUNS: dict[str, list[str]] = {
    "hygiene": ["vệ sinh", "sạch sẽ", "hygiene", "cleanliness"],
    "service": ["phục vụ", "nhân viên", "thái độ", "service", "staff"],
    "parking": ["chỗ đậu xe", "chỗ để xe", "bãi xe", "gửi xe", "parking"],
    "space": ["không gian", "quán", "view", "decor", "space", "ambience"],
    "food": ["món ăn", "đồ ăn", "thức ăn", "food"],
    "price": ["giá cả", "giá", "price"],
}

# "đừng bị chê phục vụ" is a different request from "phục vụ tốt": it does not
# ask for praise, it asks to avoid complaints. Ranking them the same way would
# push a place with no reviews about service above one that is well reviewed,
# which is not what was asked.
AVOID_MARKERS = [
    "đừng bị chê", "không bị chê", "tránh bị chê", "đừng chê", "không chê",
    "không bị phàn nàn", "tránh phàn nàn", "đừng phàn nàn",
    "không muốn bị chê", "đừng có chê",
    "not complained about", "no complaints about", "avoid complaints about",
]

# How far after a marker the aspect noun may sit, so "đừng bị chê phục vụ" is
# caught while "đừng bị chê, mà phục vụ thì tuỳ" is not.
AVOID_WINDOW = 24

ASPECT_CUES_SORTED = sorted(
    ((cue, key) for key, cues in ASPECT_CUES.items() for cue in cues),
    key=lambda pair: len(pair[0]),
    reverse=True,
)

# What one negation covers: the longest known phrase after the cue, else one
# unknown word ("không hành bún bò" rejects "hành"), past words that name
# nothing by themselves. Items joined by a conjunction are covered too.
_NEW_CLAUSE = rf"{_WISH}|nhưng|mà|chỉ|thì|cho (?:mình|tôi|em|tớ)|but|just"
_POSITIVE_START = rf"{_NEW_CLAUSE}|ăn|cần|có|ở|tại|gần|giá|dưới|quán"
_KNOWN_ITEM = "|".join(
    re.escape(phrase)
    for phrase in sorted(
        kb.CANDIDATE_TAGS
        + [cue for cue, _ in kb.CONCEPT_CUES_SORTED + ASPECT_CUES_SORTED]
        # Fixed pairs whose second half is a tag of its own.
        + ["mắm tôm", "bia rượu", "rượu bia"],
        key=len,
        reverse=True,
    )
)
_ITEM_FILLER = (
    "ăn|uống|được|thích|đồ|món|thức|thịt|có|còn|quá|nhiều|các|những|mấy|loại|kiểu"
    "|quán|chỗ|gì|nào|bị|hợp|thể|dám|quen|hay"
    "|too|very|so|any|some|a|the|to|eat|like|have"
)
_ITEM = (
    rf"(?:(?!(?:{_KNOWN_ITEM})(?!\w))(?:{_ITEM_FILLER})\s+)*"
    rf"(?:(?:{_KNOWN_ITEM})(?!\w)|\w+)"
)
_AND = r"(?:và|hoặc|hay|or|and)\s+"


def _denied_items(separator: str) -> re.Pattern[str]:
    return re.compile(
        rf"\s+(?!(?:{_NEW_CLAUSE})(?!\w)){_ITEM}"
        rf"(?:{separator}(?!(?:{_POSITIVE_START})(?!\w)){_ITEM})*",
        re.IGNORECASE,
    )


_DENIED_RE = _denied_items(rf"\s+{_AND}")
_DENIED_LIST_RE = _denied_items(rf"(?:\s+{_AND}|\s*,\s*(?:{_AND})?)")
# "dị ứng tôm cua ghẹ": more seafood is more of the allergy, with or without a
# separator; anything else after it ("dị ứng tôm, lẩu quận 1") is the wish.
_DENIED_ALLERGY_RE = re.compile(
    rf"\s+(?!(?:{_NEW_CLAUSE})(?!\w)){_ITEM}"
    rf"(?:(?:\s*,\s*|\s+)(?:{_AND})?(?:{'|'.join(kb.SEAFOOD_TAGS)})(?!\w))*",
    re.IGNORECASE,
)

# One-syllable cuisine tags that are also ordinary word endings ("gợi ý",
# "thẩm mỹ", "lo âu"), and the words that make them a cuisine.
CUISINE_WORDS = {"ý", "mỹ", "âu"}
CUISINE_LEADS = "món|đồ|ẩm thực|kiểu|nhà hàng|quán|cơm|mì|mỳ|bánh|đồ ăn|món ăn|phong cách"
# "gợi ý" is not Italian food, nor "thẩm mỹ" American: these one-syllable
# cuisines count only after a word that makes them one.
CUISINE_PATTERNS = {
    tag: re.compile(rf"(?<!\w)(?:{CUISINE_LEADS})\s+{tag}(?!\w)", re.IGNORECASE)
    for tag in CUISINE_WORDS
}

STOPWORDS = [
    # Vietnamese
    "quán", "tiệm", "nhà hàng", "hàng", "chỗ", "địa điểm", "khu vực", "khu",
    "ăn", "uống", "tìm", "kiếm", "gợi ý", "giới thiệu", "cho tôi", "cho mình",
    "giúp tôi", "giúp mình", "muốn", "cần", "thích", "hãy", "làm ơn",
    "tôi", "mình", "tớ", "em", "anh", "chị", "bạn", "cho", "với", "và",
    "ở", "tại", "vùng", "gần", "đồ", "món", "loại", "kiểu",
    "gì", "nào", "đó", "này", "thì", "là", "có", "được", "hơi", "khá",
    "mà", "nhưng", "chỉ", "thèm", "nhé", "nha", "ạ", "đi", "cái", "chút", "còn", "bị", "rồi",
    "gợi ý", "một vài", "vài", "mấy", "buổi", "bữa", "hôm nay", "nay", "hãy",
    "giá", "mức giá", "điểm", "sao", "người", "phần", "suất",
    "nhất", "rất", "lắm", "quá", "hơn", "trên", "dưới", "khoảng", "tầm",
    # English
    "restaurant", "restaurants", "place", "places", "food", "eat", "find",
    "search", "want", "need", "like", "looking", "for", "some", "any",
    "give", "show", "me", "please", "the", "a", "an", "in", "at", "on",
    "near", "with", "and", "or", "of", "to", "is", "are", "best", "good",
    "but", "just",
]

# Everything to drop from the leftover text, longest first.
_NOISE_SORTED = sorted(
    SORT_DISTANCE_CUES + SORT_PRICE_CUES + SORT_RATING_CUES
    + NEGATION_CUES + NOT_NEGATION + _OPEN_NOW_CUES + STOPWORDS,
    key=len,
    reverse=True,
)
# Leftover amounts ("100k", "200 nghìn") and bare numbers.
_LEFTOVER_AMOUNT_RE = re.compile(rf"(?<!\w){_AMOUNT}", re.IGNORECASE)


def _to_vnd(number: str, unit: str | None, tail: str | None = None) -> float:
    amount = tu.price_token_to_vnd(number, unit, tail)
    # No unit: a small bare number in a food query means thousands.
    return amount * 1_000 if amount < 1_000 else amount


@dataclass
class Intent:
    """Structured form of a user query."""

    raw_query: str = ""
    normalized_query: str = ""
    # What the user wants to eat.
    dishes: list[str] = field(default_factory=list)
    # Preferences that rank but never filter ("ngon", "sang trọng").
    adjectives: list[str] = field(default_factory=list)
    # Hard time filters ("ăn đêm", "sáng").
    time_tags: list[str] = field(default_factory=list)
    # Things the user explicitly does not want.
    exclude: list[str] = field(default_factory=list)
    # Places.
    districts: list[str] = field(default_factory=list)
    cities: list[str] = field(default_factory=list)
    # Constraints.
    price_min: float | None = None
    price_max: float | None = None
    min_rating: float | None = None
    party_size: int | None = None
    open_now: bool = False
    # True when the user asked for somewhere nearby, whether or not we have
    # their coordinates. Without this the request was silently dropped when no
    # GPS was available, and "quán phở gần đây" was answered with restaurants
    # in other cities as if that were what was asked for.
    wants_nearby: bool = False
    # How to order results: relevance | distance | price | rating.
    sort_by: str = "relevance"
    # Whatever the rules did not consume, for semantic search to use.
    free_text: str = ""
    # True when the query looks like a restaurant name rather than a dish.
    name_like: bool = False
    # Aspects the user asked to be good: food | price | service | space |
    # hygiene | parking. Ranked on, never filtered on, because a restaurant
    # without enough mentions has no evidence either way rather than a bad one.
    aspects: list[str] = field(default_factory=list)
    # Aspects the user asked not to be complained about. Penalised rather than
    # boosted: "đừng bị chê phục vụ" is not a request for praised service.
    aspect_avoid: list[str] = field(default_factory=list)
    # Everyday phrases read as sets of slots ("món nước", "giá sinh viên");
    # see knowledge.CONCEPTS. Names only, for explanation and debugging.
    concepts: list[str] = field(default_factory=list)
    # How much of the query the rules understood, 0..1, and what they did not.
    # The gate for anything heavier (a clarifying question, a language model):
    # a query read with confidence needs neither.
    confidence: float = 1.0
    uncertainties: list[str] = field(default_factory=list)
    # Aspect cues the query negated ("không sạch sẽ"). Read and deliberately
    # dropped: they count as understood, so the query is not handed to a
    # language model that might read the negation the other way.
    negated_aspects: list[str] = field(default_factory=list)

    @property
    def has_constraints(self) -> bool:
        return bool(
            self.dishes
            or self.time_tags
            or self.districts
            or self.cities
            or self.price_min
            or self.price_max
            or self.min_rating
            or self.exclude
            or self.aspects
            or self.aspect_avoid
        )

    @property
    def search_text(self) -> str:
        """The text used for TF-IDF / embedding similarity."""
        parts = self.dishes + self.adjectives + self.time_tags
        if self.free_text:
            parts.append(self.free_text)
        return " ".join(parts).strip() or self.normalized_query

    def to_dict(self) -> dict:
        return {
            "raw_query": self.raw_query,
            "dishes": self.dishes,
            "adjectives": self.adjectives,
            "time_tags": self.time_tags,
            "exclude": self.exclude,
            "districts": self.districts,
            "cities": self.cities,
            "price_min": self.price_min,
            "price_max": self.price_max,
            "min_rating": self.min_rating,
            "party_size": self.party_size,
            "open_now": self.open_now,
            "wants_nearby": self.wants_nearby,
            "sort_by": self.sort_by,
            "free_text": self.free_text,
            "name_like": self.name_like,
            "aspects": self.aspects,
            "aspect_avoid": self.aspect_avoid,
            "concepts": self.concepts,
            "confidence": self.confidence,
            "uncertainties": self.uncertainties,
        }


def _negated_spans(text: str) -> list[tuple[int, int]]:
    """Character ranges that a negation cue applies to."""
    spans: list[tuple[int, int]] = []
    for match in _NEGATION_RE.finditer(text):
        cue = match.group(1).lower()
        items = (
            _DENIED_ALLERGY_RE if cue in ALLERGY_CUES
            else _DENIED_LIST_RE if cue in EXCEPT_CUES
            else _DENIED_RE
        )
        denied = items.match(text, match.end())
        if denied:
            # From just inside the cue, so "không ăn vặt" negates "ăn vặt".
            spans.append((match.start() + 1, denied.end()))
    return spans


def _is_negated(
    text: str, pattern: re.Pattern[str], spans: list[tuple[int, int]]
) -> bool:
    return any(
        start <= match.start() < end
        for match in (pattern.finditer(text) if spans else ())
        for start, end in spans
    )


def _blank(pattern: re.Pattern[str], text: str, fill: str = " ") -> str:
    """Hide every match without moving the rest, so positions stay valid."""
    return pattern.sub(lambda match: fill * len(match.group()), text)


def _wants_nearby(text: str) -> bool:
    """Whether the query asks for somewhere close by."""
    return any(tu.phrase_regex(cue).search(text) for cue in SORT_DISTANCE_CUES)


def _detect_sort(text: str, has_gps: bool) -> str:
    """Pick a ranking criterion from explicit cues in the query."""
    for cue in sorted(SORT_DISTANCE_CUES, key=len, reverse=True):
        if tu.phrase_regex(cue).search(text):
            # "gần" can only order results when coordinates are available;
            # `wants_nearby` records the request either way so the caller can
            # ask for a location instead of quietly ignoring it.
            return "distance" if has_gps else "relevance"
    for cue in sorted(SORT_PRICE_CUES, key=len, reverse=True):
        if tu.phrase_regex(cue).search(text):
            return "price"
    for cue in sorted(SORT_RATING_CUES, key=len, reverse=True):
        if tu.phrase_regex(cue).search(text):
            return "rating"
    return "relevance"


def _parse_price(text: str) -> tuple[float | None, float | None, str]:
    """Extract (min, max) price bounds in VND, plus ``text`` minus the match.

    Returning the remainder matters: without it the matched words ("dưới
    100k") leak into ``free_text`` and pollute the similarity search.
    """
    # Matched on copies of the same length, so a match still cuts ``text``. The
    # per-head rule reads "1 người" itself, so it only skips place numbers.
    per_head = _blank(_PLACE_NUMBER_RE, text, "#")
    prices = _blank(_COUNT_NUMBER_RE, per_head, "#")

    match = _PRICE_RANGE_RE.search(prices)
    if match:
        low = _to_vnd(*match.group(1, 2, 3))
        high = _to_vnd(*match.group(4, 5, 6))
        if match.group(2) is None and low < high:
            # "2-3 trăm": the unit is said once, for both ends.
            shared = _to_vnd(match.group(1), match.group(5))
            low = shared if shared < high else low
        if low and high:
            return (min(low, high), max(low, high), _cut(text, match))

    for pattern, source in ((_PRICE_MAX_RE, prices), (_PRICE_PER_HEAD_RE, per_head)):
        match = pattern.search(source)
        if match:
            value = _to_vnd(*match.groups())
            if value:
                return (None, value, _cut(text, match))

    match = _PRICE_ABOUT_RE.search(prices)
    if match:
        target = _to_vnd(*match.groups())
        if target:
            # "khoảng 100k" -> accept +/- 40%.
            return (target * 0.6, target * 1.4, _cut(text, match))

    match = _PRICE_MIN_RE.search(prices)
    if match:
        value = _to_vnd(*match.groups())
        if value:
            return (value, None, _cut(text, match))

    return (None, None, text)


def _parse_rating(text: str) -> tuple[float | None, str]:
    """Extract a minimum rating, plus ``text`` minus the matched phrase.

    Runs *before* price parsing: "trên 8 điểm" is a rating floor, but
    ``_PRICE_MIN_RE`` would otherwise read the same "trên 8" as 8,000 VND.
    """
    # "quận 1 - 4 sao" is a district and a rating, not "1 to 4 stars".
    for match in _RATING_RE.finditer(_blank(_PLACE_NUMBER_RE, text, "#")):
        try:
            value = float(match.group(1).replace(",", "."))
        except ValueError:
            continue
        if match.group(2) and value <= 5:
            # Stars are out of 5, the stored rating out of 10. Capped, because
            # almost no place is rated above 9 and "5 sao" would match nothing.
            value = min(value * 2, 9.0)
        if 0 < value <= 10:
            return (value, _cut(text, match))
    return (None, text)


def _cut(text: str, match: re.Match[str]) -> str:
    """Remove a matched span from ``text``."""
    return f"{text[: match.start()]} {text[match.end():]}"


def _avoided_aspects(text: str) -> list[str]:
    """Aspects the user asked not to be complained about."""
    found: list[str] = []
    for marker in AVOID_MARKERS:
        for match in tu.phrase_regex(marker).finditer(text):
            window = text[match.end() : match.end() + AVOID_WINDOW]
            for key, nouns in ASPECT_NOUNS.items():
                if key in found:
                    continue
                if any(tu.phrase_regex(noun).search(window) for noun in nouns):
                    found.append(key)
    return found


def _add(target: list[str], values: list[str]) -> None:
    for value in values:
        if value not in target:
            target.append(value)


def _apply_concepts(text: str, intent: Intent) -> tuple[str, dict]:
    """Read everyday phrases as slots, consuming them from ``text``.

    Returns the remaining text and the soft settings (price, sort) that only
    apply when the query does not state them outright, so "dưới 40k" still
    wins over a "giá sinh viên" read.
    """
    negations = _negated_spans(text)
    soft: dict = {}
    for cue, concept in kb.CONCEPT_CUES_SORTED:
        pattern = tu.phrase_regex(cue)
        if not pattern.search(text):
            continue
        # "không phải món nước" is not a request for soup. A cue that is itself
        # a negation ("không quá đắt") contains its own marker, so the check
        # is on what precedes it.
        if not cue.startswith(("không", "đừng")) and _is_negated(text, pattern, negations):
            continue
        text = _blank(pattern, text)
        if concept["name"] not in intent.concepts:
            intent.concepts.append(concept["name"])
        _add(intent.dishes, concept.get("dishes", []))
        _add(intent.adjectives, concept.get("adjectives", []))
        _add(intent.aspects, concept.get("aspects", []))
        _add(intent.time_tags, concept.get("time_tags", []))
        for district in concept.get("districts", []):
            _add(intent.districts, [district])
            city = kb.DISTRICT_TO_CITY.get(district)
            if city:
                _add(intent.cities, [city])
        if concept.get("price_max") and not soft.get("price_max"):
            soft["price_max"] = float(concept["price_max"])
        if concept.get("sort_by") and not soft.get("sort_by"):
            soft["sort_by"] = concept["sort_by"]
    return text, soft


def _score_confidence(intent: Intent) -> None:
    """How much of the query was understood, from what was and was not read.

    Counts the slots filled against the words left over. Nothing understood
    and several words left is either a restaurant's name or a phrasing the
    rules do not know -- the two cannot be told apart here, so it is scored
    in the middle and flagged, rather than trusted or discarded.
    """
    known = (
        len(intent.dishes) + len(intent.districts) + len(intent.cities)
        + len(intent.adjectives) + len(intent.time_tags) + len(intent.exclude)
        + len(intent.aspects) + len(intent.aspect_avoid) + len(intent.concepts)
        + len(intent.negated_aspects)
        + int(intent.price_min is not None or intent.price_max is not None)
        + int(intent.min_rating is not None)
        + int(intent.open_now) + int(intent.wants_nearby)
        + int(intent.sort_by != "relevance")
    )
    unknown = len(intent.free_text.split())
    uncertainties: list[str] = []

    # Slots that shape a search but say nothing about what to eat or where:
    # "ăn gì bây giờ" is read as open-now and nothing else, which is a vague
    # request, not a confident one.
    substantive = known - (
        int(intent.open_now) + int(intent.wants_nearby)
        + int(intent.sort_by != "relevance")
    )
    if substantive == 0 and not unknown:
        intent.confidence = 0.35 if known == 0 else 0.45
        intent.uncertainties = ["vague"]
        return

    if known == 0 and unknown == 0:
        confidence = 0.35
        uncertainties.append("vague")
    elif known == 0:
        confidence = 0.5 if unknown >= 2 else 0.4
        uncertainties.append("possible_name" if unknown >= 2 else "unknown_term")
    else:
        confidence = known / (known + unknown)
        if unknown:
            uncertainties.append("unread_words")
        if unknown >= 2:
            # "Phở Thìn Lò Đúc": a dish plus a name. The search's name match
            # usually answers these, so a low score here is a prompt to check
            # the results, not proof the query was misread.
            uncertainties.append("possible_name")

    intent.confidence = round(max(0.0, min(1.0, confidence)), 2)
    if intent.free_text:
        uncertainties.append(f"free_text:{intent.free_text}")
    intent.uncertainties = uncertainties


# "pho quan 1 duoi 50k": dishes are matched without diacritics too, but the words
# that carry a condition were not, so the district and the budget were lost.
# Only for a query with no diacritic at all, and only where the words around
# leave one reading: "quan 1" is a district, "quan 1 nguoi" is not.
_UNACCENTED = [
    (re.compile(rf"(?<!\w){pattern}(?!\w)"), accented)
    for pattern, accented in [
        (r"quan(?= ?\d{1,2}(?! ?(?:nguoi|sao|mon|mien)))", "quận"),
        (r"duoi(?= ?\d)", "dưới"), (r"tren(?= ?\d)", "trên"),
        (r"tu(?= ?\d)", "từ"), (r"den(?= ?\d)", "đến"),
        (r"(?:khoang|tam)(?= ?\d)", "khoảng"),
        (r"(?<=\d )diem", "điểm"), (r"(?<=\d )nguoi", "người"),
        (r"(?<=\d )(?:nghin|ngan)", "nghìn"), (r"(?<=\d )tram", "trăm"),
        (r"(?<=\d )trieu", "triệu"),
        ("khong an", "không ăn"), ("khong", "không"), ("di ung", "dị ứng"),
        ("hai san", "hải sản"), (r"tom(?! yum)", "tôm"), ("gan day", "gần đây"), ("gan toi", "gần tôi"),
        ("dang mo", "đang mở"), ("mo cua", "mở cửa"),
        ("quan an", "quán ăn"), ("re", "rẻ"), (r"(?<!ngoi )lau", "lẩu"),
    ]
]
# Longer than any amount or phone number. The number rules retry from every
# digit, so a run of thousands took seconds.
_DIGIT_RUN_RE = re.compile(r"[\d.,]{20,}")


def _restore_accents(text: str) -> str:
    if text.isascii():
        for pattern, accented in _UNACCENTED:
            text = pattern.sub(accented, text)
    return text


def parse_intent(query: str, has_gps: bool = False, use_concepts: bool = True) -> Intent:
    """Turn a free-text query into an :class:`Intent`.

    Order matters: English is translated first, then synonyms are folded to
    canonical tags, then the longest phrases are consumed before shorter ones
    so "bún bò huế" is never shredded into "bún" + "bò".
    """
    intent = Intent(raw_query=query or "")
    normalized = _restore_accents(_DIGIT_RUN_RE.sub(" ", tu.normalize(query)))
    if not normalized.strip():
        return intent

    # 1. English -> Vietnamese, then colloquial -> canonical.
    translated = tu.replace_phrases(normalized, kb.EN_VI_MAPPING, kb.EN_VI_SORTED)
    # Concepts before synonyms: "giá sinh viên" is a price and a sort, and
    # would otherwise be flattened to the tag "rẻ" first.
    translated, soft = (
        _apply_concepts(translated, intent) if use_concepts else (translated, {})
    )
    translated = tu.replace_phrases(
        translated, kb.TAG_SYNONYMS, kb.TAG_SYNONYMS_SORTED
    )
    # A distance is the same request as "gần", and "quận 1 - 3" as both names.
    translated = _DISTANCE_RE.sub(" gần ", translated)
    translated = _DISTRICT_PAIR_RE.sub(r"quận \1 quận \2", translated)
    intent.normalized_query = translated

    # 2. Numeric constraints, read before any phrase is consumed. Each parser
    #    returns the text minus its own match, so "trên 8 điểm" is claimed by
    #    the rating rule and never re-read as a price, and none of the matched
    #    wording survives into ``free_text``.
    stripped = translated
    intent.min_rating, stripped = _parse_rating(stripped)
    intent.price_min, intent.price_max, stripped = _parse_price(stripped)
    party = _PARTY_RE.search(_blank(_PLACE_NUMBER_RE, stripped, "#"))
    if party:
        try:
            size = max(int(number) for number in party.groups() if number)
            intent.party_size = size if 1 <= size <= 100 else None
        except ValueError:
            pass
        stripped = _cut(stripped, party)
    intent.open_now = any(
        tu.phrase_regex(cue).search(translated) for cue in _OPEN_NOW_CUES
    )

    if intent.price_max is None and soft.get("price_max"):
        intent.price_max = soft["price_max"]

    # 3. Sort criterion, before the cue words get stripped out.
    intent.sort_by = _detect_sort(translated, has_gps)
    if intent.sort_by == "relevance" and soft.get("sort_by"):
        intent.sort_by = soft["sort_by"]
    intent.wants_nearby = _wants_nearby(translated)

    # 4. Negation spans, computed on the full text for correct positions.
    negations = _negated_spans(translated)

    # 4b. Aspect cues, longest phrase first. Read before tags so "sạch sẽ" is
    #     taken as a request for a clean place rather than only as the tag some
    #     crawler happened to apply. A negated cue is dropped rather than
    #     inverted: "không sạch sẽ" is not a request for a dirty restaurant.
    for cue, key in ASPECT_CUES_SORTED:
        pattern = tu.phrase_regex(cue)
        if not pattern.search(stripped):
            continue
        # Consumed once read, so the words are not counted again as unread --
        # except cues that are also tags ("yên tĩnh"), which step 6 still needs.
        if cue not in kb.CANDIDATE_TAGS:
            stripped = pattern.sub(" ", stripped)
        if _is_negated(translated, pattern, negations):
            if key not in intent.negated_aspects:
                intent.negated_aspects.append(key)
            continue
        if key not in intent.aspects:
            intent.aspects.append(key)

    # 4c. Aspects to avoid complaints about. Checked on the full text, because
    #     the marker and the noun can straddle wording other rules consumed.
    for key in _avoided_aspects(translated):
        if key not in intent.aspect_avoid:
            intent.aspect_avoid.append(key)
        # A "do not be criticised for X" cancels a "X should be good" read off
        # the same words, so the two never fight each other in the ranker.
        if key in intent.aspects:
            intent.aspects.remove(key)

    # 5. Places. Longest alias first so "quận 12" beats "quận 1".
    remaining = stripped
    for alias in kb.LOCATION_ALIASES_SORTED:
        pattern = tu.phrase_regex(alias)
        if pattern.search(remaining):
            canonical = kb.LOCATION_ALIASES[alias]
            if canonical in kb.MAJOR_CITIES:
                if canonical not in intent.cities:
                    intent.cities.append(canonical)
            elif canonical not in intent.districts:
                intent.districts.append(canonical)
                # A district implies its city, which widens a too-narrow filter.
                city = kb.DISTRICT_TO_CITY.get(canonical)
                if city and city not in intent.cities:
                    intent.cities.append(city)
            remaining = pattern.sub(" ", remaining)

    # 6. Tags. Longest first, consuming each match. ``unread`` is the full text
    #    with the same tags hidden, so in "không ăn bún đậu, tìm bún" the "bún"
    #    inside the rejected dish does not reject the one that was asked for.
    unread = translated
    for tag in kb.CANDIDATE_TAGS_SORTED:
        pattern = CUISINE_PATTERNS.get(tag) or tu.phrase_regex(tag)
        if not pattern.search(remaining):
            continue
        remaining = pattern.sub(" ", remaining)

        negated = _is_negated(unread, pattern, negations)
        unread = _blank(pattern, unread)
        if negated:
            if tag not in intent.exclude:
                intent.exclude.append(tag)
        elif tag in kb.TIME_TAGS:
            if tag not in intent.time_tags:
                intent.time_tags.append(tag)
        elif tag in kb.ADJECTIVE_TAGS:
            if tag not in intent.adjectives:
                intent.adjectives.append(tag)
        elif tag not in intent.dishes:
            intent.dishes.append(tag)

    # 7. Leftover words, minus the constraint phrasing we already consumed.
    leftover = tu.remove_phrases(remaining, _NOISE_SORTED)
    # Amounts before punctuation, which "1.5 triệu" needs to be read whole.
    leftover = _LEFTOVER_AMOUNT_RE.sub(" ", leftover)
    leftover = re.sub(r"[^\w\s]", " ", leftover)
    intent.free_text = re.sub(r"\s+", " ", leftover).strip()

    # 8. Two or more unrecognised words usually means a proper name
    #    ("Phở Thìn Lò Đúc", "Cục Gạch Quán") rather than a category, so the
    #    ranker should boost exact name matches for this query.
    intent.name_like = len(intent.free_text.split()) >= 2

    _score_confidence(intent)
    return intent
