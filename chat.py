# -*- coding: utf-8 -*-
"""Conversational layer over the recommendation engine.

Free and deterministic: replies are composed from templates filled with facts
taken from the retrieved rows, so the bot can describe *why* it picked a place
without a language model and without ever inventing a detail.

What it adds over the original one-shot bot:

* **Multi-turn context.** "phở ở quận 1" then "rẻ hơn đi" keeps the dish and
  the district and only changes the ranking.
* **Follow-up understanding.** Cheaper / closer / better / show-me-more are
  recognised as refinements rather than new searches.
* **Clarifying questions.** A bare "tôi đói" gets asked what they feel like
  instead of a random result list.
* **Grounded descriptions.** The reply names the top result with its real
  rating, price band and distance.
* **Small talk.** Greetings and thanks no longer run a restaurant search.
"""

from __future__ import annotations

import random
import re

import pandas as pd
from dataclasses import dataclass, field, replace

import text_utils as tu
from data_store import store
from intent import Intent, parse_intent
import place_qa
from search import SearchResult, read_intent, row_to_payload, search

# --------------------------------------------------------------------------
# Conversational cues
# --------------------------------------------------------------------------
GREETING_CUES = [
    "xin chào", "chào bạn", "chào", "hello", "hi", "hey", "alo", "helo",
]
THANKS_CUES = [
    "cảm ơn", "cám ơn", "thanks", "thank you", "thank", "tks", "ok cảm ơn",
]
HELP_CUES = [
    "giúp gì", "giúp được gì", "giúp được những gì", "làm được gì",
    "làm được những gì", "làm gì được", "có thể làm gì", "biết làm gì",
    "bạn là ai", "bạn tên gì", "hướng dẫn", "cách dùng", "chức năng",
    "what can you do", "what do you do", "who are you", "how to use", "help",
]
HUNGRY_CUES = [
    "đói", "ăn gì", "gợi ý", "tùy bạn", "gì cũng được", "không biết",
    "recommend", "suggest", "anything", "hungry",
]

# Refinements: each maps to the ranking it implies.
REFINEMENTS: dict[str, list[str]] = {
    "price": ["rẻ hơn", "rẻ hơn đi", "bớt đắt", "giá thấp hơn", "cheaper"],
    "distance": ["gần hơn", "gần hơn đi", "đỡ xa", "closer"],
    "rating": [
        "ngon hơn", "tốt hơn", "chất lượng hơn", "đánh giá cao hơn", "better",
    ],
}
MORE_CUES = [
    "còn gì khác", "còn quán nào", "khác đi", "thêm đi", "xem thêm",
    "cái khác", "quán khác", "more", "others", "something else",
]
# "gần đó" means near the places just shown, not near the user.
THERE_CUES = ["gần đó", "gần đấy", "quanh đó", "quanh đấy", "near there"]

# Words a follow-up is wrapped in ("dưới 50k thôi", "đổi sang quận 3 nhé").
# They name nothing to eat, so they are never searched for.
FOLLOW_UP_FILLER = {
    "đi", "khác", "nữa", "thôi", "nhé", "nha", "nhỉ", "à", "ạ", "ơi", "vậy",
    "thế", "luôn", "chỉ", "đổi", "sang", "qua", "thêm", "ok",
    "only", "just", "instead", "then", "what", "how", "about", "else",
}
# Any of these makes a message a search of its own: "quán dưới 50k ở Quận 3".
NEW_SEARCH_CUES = [
    "quán", "tiệm", "nhà hàng", "chỗ", "địa điểm", "món", "đồ ăn", "đồ uống",
    "tìm", "restaurant", "restaurants", "place", "places", "food", "find",
]

# ---------------------------------------------------------------------------
# Slot filling
#
# "quán ở Quận 1" is answerable, but it is answerable with four hundred places.
# The useful reply is the list plus the one question that would shorten it, and
# the cheapest way to ask is a row of chips the user can tap.
#
# A chip carries a full query rather than a bare word, composed from the slots
# already known, so tapping "Phở" after "quán ở Quận 1" sends "Phở ở Quận 1"
# and not "Phở" on its own. The value stays Vietnamese in both languages -- it
# is what the index is built from -- while the label is translated.
# ---------------------------------------------------------------------------

DISH_CHIPS = [
    ("Phở", "Pho"),
    ("Bún bò", "Bun bo"),
    ("Cơm tấm", "Com tam"),
    ("Bánh mì", "Banh mi"),
    ("Lẩu", "Hot pot"),
    ("Cà phê", "Coffee"),
]

PRICE_CHIPS = [
    ("dưới 50k", "under 50k"),
    ("dưới 100k", "under 100k"),
    ("dưới 200k", "under 200k"),
]

NEARBY_CHIP = ("gần đây", "near me")

# Below this many candidates the list is already short enough to read, so the
# chips would be noise rather than help.
CHIP_THRESHOLD = 25


def _missing_slots(intent: Intent) -> list[str]:
    """Which of the three slots that most shorten a result list are unset."""
    missing = []
    if not intent.dishes:
        missing.append("dish")
    if not (intent.districts or intent.cities or intent.wants_nearby):
        missing.append("area")
    if intent.price_min is None and intent.price_max is None:
        missing.append("price")
    return missing


def _compose(intent: Intent, dish: str = "", price: str = "", area: str = "") -> str:
    """A natural query from the known slots plus one new term.

    Written out rather than appending the term to the raw message, so the chip
    the user taps reads as a sentence they might have typed: "Phở ở Quận 1",
    not "quán ở Quận 1 Phở".
    """
    subject = dish or (intent.dishes[0] if intent.dishes else "quán ăn")
    parts = [subject]

    where = area or (
        intent.districts[0]
        if intent.districts
        else intent.cities[0] if intent.cities else ""
    )
    if where:
        parts.append(where if where == NEARBY_CHIP[0] else f"ở {where}")
    elif intent.wants_nearby:
        parts.append(NEARBY_CHIP[0])

    if price:
        parts.append(price)
    elif intent.price_max:
        parts.append(f"dưới {int(intent.price_max // 1000)}k")

    return " ".join(parts)


# Six fits one scrollable row without the user having to drag it.
MAX_CHIPS = 6


def _slot_chips(intent: Intent, lang: str, missing: list[str]) -> list[dict]:
    """Quick replies for the most useful missing slots."""
    pick = 0 if lang == "vi" else 1
    chips: list[dict] = []

    # "gần đây" narrows harder than any dish does, so its place is reserved
    # before the dishes are laid out rather than left to whatever fits last.
    wants_nearby_chip = "area" in missing
    room = MAX_CHIPS - (1 if wants_nearby_chip else 0)

    if "dish" in missing:
        chips += [
            {"label": pair[pick], "query": _compose(intent, dish=pair[0])}
            for pair in DISH_CHIPS[:room]
        ]
    elif "price" in missing:
        chips += [
            {"label": pair[pick], "query": _compose(intent, price=pair[0])}
            for pair in PRICE_CHIPS[:room]
        ]

    if wants_nearby_chip:
        chips.append(
            {"label": NEARBY_CHIP[pick], "query": _compose(intent, area=NEARBY_CHIP[0])}
        )

    return chips[:MAX_CHIPS]


# Vague queries where a clarifying question beats a random list.
CLARIFY_QUESTIONS = {
    "vi": [
        "Bạn đang muốn ăn món nước (phở, bún, hủ tiếu) hay món khô (cơm, bánh mì) nhỉ? 🍜",
        "Cho mình biết bạn thích món gì, hoặc đang ở khu nào để mình tìm cho sát nhé! 📍",
        "Bạn muốn ăn mặn, ăn chay, hay uống cà phê / trà sữa? ☕",
    ],
    "en": [
        "Are you after a noodle soup (pho, bun) or something dry (rice, banh mi)? 🍜",
        "Tell me a dish you like, or which area you're in, and I'll narrow it down! 📍",
        "Savoury food, vegetarian, or a coffee / bubble tea? ☕",
    ],
}

# When nothing was found *and* the query was not understood, the honest
# answer is "I did not follow", naming the words, not "there is no such
# place" -- which blames the data for what was a misreading.
UNCLEAR_REPLIES = {
    "vi": "Mình chưa hiểu \"{words}\" lắm 🤔. Bạn nói thử tên món, khu vực hoặc mức giá nhé — hoặc chọn nhanh bên dưới:",
    "en": "I didn't quite follow \"{words}\" 🤔. Try a dish, an area or a budget — or pick one below:",
}

# At or below this parser confidence an empty result is a misreading.
UNCLEAR_CONFIDENCE = 0.5

GREETING_REPLIES = {
    "vi": [
        "Chào bạn! 👋 Hôm nay bạn muốn ăn gì? Nhắn tên món, khu vực, hoặc gửi ảnh món ăn nhé!",
        "VietNomNom xin chào! 🍜 Bạn thử hỏi mình kiểu \"bún bò ngon ở quận 1 dưới 100k\" xem.",
        "Hello! 🥘 Bạn đang đói gì nào? Mình tìm quán theo món, giá, khoảng cách đều được.",
    ],
    "en": [
        "Hi there! 👋 What are you craving? Send a dish, an area, or even a photo.",
        "VietNomNom here! 🍜 Try something like \"cheap banh mi near me\".",
        "Hello! 🥘 I can search by dish, price or distance — what are you after?",
    ],
}

THANKS_REPLIES = {
    "vi": [
        "Không có gì! Chúc bạn ăn ngon nha 😋",
        "Rất vui được giúp bạn! Cần tìm quán nào nữa cứ nhắn mình nhé 🍽️",
    ],
    "en": [
        "You're welcome — enjoy your meal! 😋",
        "Happy to help! Ping me any time you're hungry 🍽️",
    ],
}

HELP_REPLIES = {
    "vi": (
        "Mình là trợ lý ẩm thực VietNomNom 🤖 Mình có thể:\n"
        "• Tìm quán theo món: \"bún bò huế ngon\"\n"
        "• Theo khu vực: \"cơm tấm ở Bình Thạnh\"\n"
        "• Theo giá: \"lẩu dưới 200k\"\n"
        "• Theo khoảng cách: \"cà phê gần đây\"\n"
        "• Loại trừ: \"hải sản nhưng không cay\"\n"
        "• Nhận diện món qua ảnh — bấm nút hình ảnh nhé!"
    ),
    "en": (
        "I'm the VietNomNom food assistant 🤖 I can:\n"
        "• find places by dish: \"bun bo hue\"\n"
        "• by area: \"com tam in Binh Thanh\"\n"
        "• by price: \"hotpot under 200k\"\n"
        "• by distance: \"coffee near me\"\n"
        "• with exclusions: \"seafood but not spicy\"\n"
        "• identify a dish from a photo — tap the image button!"
    ),
}

# Shown when the user asks for somewhere nearby but sent no coordinates.
NEED_LOCATION_REPLIES = {
    "vi": (
        "Mình chưa biết bạn đang ở đâu nên chưa tính được quán nào gần "
        "nhất 📍 Bạn bật quyền vị trí giúp mình nhé, hoặc nói rõ khu vực "
        "— ví dụ “phở ở Quận 1”. Trong lúc đó, đây là những quán được "
        "đánh giá cao nhất:"
    ),
    "en": (
        "I do not know where you are, so I cannot work out what is "
        "closest 📍 Allow location access, or name an area — for example "
        "“pho in District 1”. In the meantime, here are the highest-rated "
        "ones:"
    ),
}

NOT_FOUND_REPLIES = {
    "vi": [
        "Hic, mình chưa tìm thấy quán nào khớp với \"{query}\". Bạn thử từ khóa ngắn hơn xem sao? 🍜",
        "Chưa có kết quả cho \"{query}\" trong dữ liệu của mình. Thử \"phở\", \"cơm tấm\" hoặc \"bánh mì\" nhé!",
        "Ca này khó 😅 Mình không thấy quán nào cho \"{query}\". Kiểm tra lại chính tả giúp mình nha.",
    ],
    "en": [
        "I couldn't find anything matching \"{query}\". Try a shorter keyword? 🍜",
        "No results for \"{query}\" yet. Try \"pho\", \"com tam\" or \"banh mi\"!",
        "Tough one 😅 nothing found for \"{query}\" — maybe check the spelling?",
    ],
}

SORT_PHRASES = {
    "vi": {
        "price": "sắp theo giá từ thấp đến cao",
        "distance": "sắp theo khoảng cách gần nhất",
        "rating": "sắp theo điểm đánh giá cao nhất",
        "relevance": "sắp theo độ phù hợp",
    },
    "en": {
        "price": "sorted cheapest first",
        "distance": "sorted nearest first",
        "rating": "sorted by highest rating",
        "relevance": "sorted by best match",
    },
}

RELAXED_NOTES = {
    "vi": {
        "price_max": "mình đã nới mức giá một chút vì không có quán nào đúng ngưỡng đó",
        "price_min": "mình đã nới mức giá một chút",
        "min_rating": "mình đã hạ yêu cầu điểm đánh giá để có kết quả",
        "location": "mình đã mở rộng ra ngoài khu vực bạn nói",
        "radius": "mình đã tìm xa hơn một chút",
        "dish": "mình chưa có đúng món đó nên gợi ý các quán gần nghĩa",
        "dish_broadened": "mình chưa có đúng món đó nên mở rộng sang nhóm món tương tự",
        "time": "mình đã bỏ qua điều kiện giờ mở cửa",
        "exclude": "mình chưa lọc được hết yêu cầu loại trừ",
        "open_now": "mình đã bỏ qua điều kiện đang mở cửa",
    },
    "en": {
        "price_max": "I loosened the price cap since nothing matched exactly",
        "price_min": "I loosened the price range",
        "min_rating": "I lowered the rating requirement to find results",
        "location": "I looked beyond the area you mentioned",
        "radius": "I searched a bit further out",
        "dish": "I don't have that exact dish, so these are the closest matches",
        "dish_broadened": "I widened the search to the closest dish category",
        "time": "I ignored the opening-hours filter",
        "exclude": "I couldn't fully apply your exclusions",
        "open_now": "I ignored the open-now filter",
    },
}


@dataclass
class ChatTurn:
    role: str  # "user" | "bot"
    text: str
    # For a bot turn: the ids of the places it showed, in order, so a later
    # "quán thứ hai" or "quán đó" can be resolved.
    ids: list[str] = field(default_factory=list)


def _matches_any(text: str, cues: list[str]) -> bool:
    for cue in sorted(cues, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", text, re.IGNORECASE):
            return True
    return False


def _detect_refinement(text: str) -> str | None:
    for sort_by, cues in REFINEMENTS.items():
        if _matches_any(text, cues):
            return sort_by
    return None


def _small_talk(text: str) -> str | None:
    """The kind of small talk ``text`` is, answered without any search."""
    if not text:
        return "greeting"
    if _matches_any(text, THANKS_CUES) and len(text.split()) <= 4:
        return "thanks"
    if _matches_any(text, HELP_CUES):
        return "help"
    if _matches_any(text, GREETING_CUES) and len(text.split()) <= 3:
        return "greeting"
    return None


def _has_subject(intent: Intent) -> bool:
    """Whether the intent says what to eat or what kind of place, rather than
    only where, when or for how much."""
    return bool(
        intent.dishes or intent.adjectives or intent.concepts
        or intent.aspects or intent.aspect_avoid
        or set(intent.free_text.split()) - FOLLOW_UP_FILLER
    )


def _only_constraints(text: str, intent: Intent) -> bool:
    """"dưới 50k thôi", "ở quận 3 thì sao": conditions for a search that some
    earlier turn has to supply."""
    return (
        not _has_subject(intent)
        and not _matches_any(text, NEW_SEARCH_CUES + HUNGRY_CUES)
        and bool(
            intent.price_min or intent.price_max or intent.min_rating
            or intent.districts or intent.cities or intent.wants_nearby
            or intent.time_tags or intent.open_now or intent.exclude
        )
    )


def _is_follow_up(text: str, intent: Intent) -> bool:
    return bool(
        _detect_refinement(text)
        or _matches_any(text, MORE_CUES)
        or _only_constraints(text, intent)
    )


def _follow(
    previous: Intent | None, page: int, text: str, intent: Intent, has_gps: bool
) -> tuple[Intent, int] | None:
    """The search and the page a follow-up asks for, or None when there is no
    earlier search for it to refine."""
    refinement = _detect_refinement(text)
    wants_more = _matches_any(text, MORE_CUES)
    if previous is None:
        return None

    nearby = intent.wants_nearby or refinement == "distance"
    if _matches_any(text, THERE_CUES):
        nearby = False
        if intent.sort_by == "distance":
            intent = replace(intent, sort_by="relevance")
    merged = _merge_intents(previous, replace(intent, wants_nearby=nearby))
    if nearby and not refinement and has_gps and not (intent.districts or intent.cities):
        # "gần đây" is a new area as well: around the user, not the old district.
        merged.districts, merged.cities = [], []
    if nearby and not has_gps:
        merged.sort_by = "rating"
    if refinement and (refinement != "distance" or has_gps):
        merged.sort_by = refinement

    # Page forward only through a list that has been shown: a new condition or
    # a new order makes a new list, which starts from its top.
    return merged, page + 1 if wants_more and merged == previous else 0


def _read_subject(query: str, has_gps: bool) -> Intent:
    intent = read_intent(query, has_gps)
    if intent.wants_nearby and not has_gps:
        # A "near me" question with no coordinates cannot be ordered by
        # distance; ordering by quality is the most useful honest substitute.
        intent.sort_by = "rating"
    return intent


def _is_about_place(message: str, history: list[ChatTurn]) -> bool:
    """A question about a place already shown, which starts no search."""
    if not (place_qa.topics_of(message) or place_qa.is_question(message)):
        return False
    reference = place_qa.resolve(message, history)
    return reference is not None and not reference.similar


def _conversation(
    history: list[ChatTurn], has_gps: bool
) -> tuple[Intent | None, int]:
    """The search the conversation stands at, and the page of it shown last.

    Taking simply the last user turn was wrong for a chain of follow-ups:
    after "phở ở Hà Nội" -> "dưới 50k thôi" -> "còn gì khác", the last turn is
    itself a refinement. So walk back to the last turn that named a subject,
    then apply every refinement made since, in order.
    """
    current: Intent | None = None
    follow_ups: list[tuple[ChatTurn, str, Intent]] = []
    for position in range(len(history) - 1, -1, -1):
        turn = history[position]
        text = tu.normalize(turn.text)
        if turn.role != "user" or _small_talk(text):
            continue
        if _is_about_place(turn.text, history[:position]):
            continue
        intent = parse_intent(turn.text, has_gps=has_gps)
        if _is_follow_up(text, intent):
            follow_ups.append((turn, text, intent))
            continue
        # One unread word is more often chatter ("hay quá") than a name.
        if intent.has_constraints or intent.adjectives or intent.concepts or intent.name_like:
            current = _read_subject(turn.text, has_gps)
            break

    page = 0
    for turn, text, intent in reversed(follow_ups):
        followed = _follow(current, page, text, intent, has_gps)
        if followed:
            current, page = followed
        elif intent.has_constraints:
            # Nothing to refine at the time, so it was searched on its own.
            current, page = _read_subject(turn.text, has_gps), 0
    return current, page


def _merge_intents(previous: Intent, current: Intent) -> Intent:
    """Carry unstated slots forward from the previous turn.

    A follow-up like "rẻ hơn" only supplies a ranking, so the dish, area and
    constraints from the previous turn have to survive or the bot starts over.
    """
    new_area = bool(current.districts or current.cities)
    price_min, price_max = previous.price_min, previous.price_max
    if current.price_min is not None or current.price_max is not None:
        if current.price_min is not None:
            price_min = current.price_min
        if current.price_max is not None:
            price_max = current.price_max
        if price_min and price_max and price_min > price_max:
            # The two contradict: the bound just stated wins.
            price_min, price_max = current.price_min, current.price_max

    sort_by = current.sort_by if current.sort_by != "relevance" else previous.sort_by
    if new_area and previous.wants_nearby and current.sort_by == "relevance":
        # The order came from "gần đây", which the new area replaces.
        sort_by = "price" if previous.sort_by == "price" else "relevance"

    merged = replace(
        # The previous query's wording, free text and confidence stay: they
        # describe the subject, and the follow-up's own words ("đi", "khác")
        # would be searched for as if they were a name.
        previous,
        dishes=[d for d in current.dishes or previous.dishes if d not in current.exclude],
        adjectives=current.adjectives or previous.adjectives,
        time_tags=current.time_tags or previous.time_tags,
        exclude=[
            tag for tag in dict.fromkeys(previous.exclude + current.exclude)
            if tag not in current.dishes
        ],
        # A district carries its city, so the pair is replaced together: a new
        # one must not be widened to the old city, nor kept beside it.
        districts=current.districts if new_area else previous.districts,
        cities=current.cities if new_area else previous.cities,
        wants_nearby=current.wants_nearby or (previous.wants_nearby and not new_area),
        price_min=price_min,
        price_max=price_max,
        min_rating=current.min_rating if current.min_rating is not None else previous.min_rating,
        party_size=current.party_size or previous.party_size,
        open_now=current.open_now or previous.open_now,
        sort_by=sort_by,
        concepts=current.concepts or previous.concepts,
        # Carried forward like the other slots. Without these a follow-up such
        # as "rẻ hơn đi" dropped the aspect preference the user had already
        # stated, so "quán sạch sẽ ở Quận 1" silently stopped caring about
        # hygiene one turn later.
        aspects=current.aspects or previous.aspects,
        aspect_avoid=list(dict.fromkeys(previous.aspect_avoid + current.aspect_avoid)),
    )
    if current.dishes and not set(current.dishes) & set(previous.dishes):
        # Another dish is another subject; the old one's name no longer applies.
        merged.raw_query = current.raw_query
        merged.normalized_query = current.normalized_query
        merged.free_text, merged.name_like = "", False
    return merged


def _describe_top(row: dict, lang: str) -> str:
    """One grounded sentence about the best hit, using only real fields."""
    name = row.get("name") or ""
    rating = row.get("rating_adjusted") or row.get("rating") or 0
    distance = row.get("distance_km")
    price = row.get("price_text") or ""
    district = row.get("district") or ""

    bits: list[str] = []
    if rating:
        bits.append(
            f"{rating:.1f}/10 điểm" if lang == "vi" else f"rated {rating:.1f}/10"
        )
    if district:
        bits.append(f"ở {district}" if lang == "vi" else f"in {district}")
    if distance is not None and 0 < distance < 100:
        bits.append(
            f"cách bạn ~{distance:.1f}km" if lang == "vi"
            else f"~{distance:.1f}km away"
        )
    if price and price.lower() not in {"đang cập nhật", "n/a"}:
        bits.append(f"giá {price}" if lang == "vi" else f"around {price}")

    if not bits:
        return ""
    detail = ", ".join(bits)
    if lang == "vi":
        return f'Nổi bật nhất là **{name}** — {detail}.'
    return f'The standout is **{name}** — {detail}.'


def _success_reply(result: SearchResult, payloads: list[dict], lang: str) -> str:
    # Report how many places actually matched, not how many fit on this page.
    # Saying "found 3" when 87 matched and only 3 were shown is simply wrong.
    total = result.total_before_ranking or len(payloads)
    shown = len(payloads)
    intent = result.intent
    # What was understood, not the sentence typed: echoing a long request
    # back verbatim read as if nothing had been understood. A concept can add
    # many dishes ("món nước"), so only the first few are named.
    if intent.dishes:
        subject = ", ".join(intent.dishes[:3]) + ("…" if len(intent.dishes) > 3 else "")
    elif intent.adjectives or intent.time_tags:
        subject = ", ".join((intent.adjectives + intent.time_tags)[:3])
    else:
        subject = intent.free_text or (intent.raw_query or "").strip()[:60]
    where = intent.districts[0] if intent.districts else (
        intent.cities[0] if intent.cities else ""
    )

    if lang == "vi":
        head = f"Mình tìm được {total} quán"
        if subject:
            head += f' cho "{subject}"'
        if where:
            head += f" ở {where}"
        if total > shown:
            head += f", đây là {shown} quán phù hợp nhất"
        head += f", {SORT_PHRASES['vi'][intent.sort_by]}."
    else:
        head = f"I found {total} place{'s' if total != 1 else ''}"
        if subject:
            head += f' for "{subject}"'
        if where:
            head += f" in {where}"
        if total > shown:
            head += f", here are the top {shown}"
        head += f", {SORT_PHRASES['en'][intent.sort_by]}."

    parts = [head]

    highlight = _describe_top(payloads[0], lang) if payloads else ""
    if highlight:
        parts.append(highlight)

    notes = [
        RELAXED_NOTES[lang][key]
        for key in result.relaxed_filters
        if key in RELAXED_NOTES[lang]
    ]
    if notes:
        prefix = "Lưu ý: " if lang == "vi" else "Note: "
        parts.append(prefix + "; ".join(notes[:2]) + ".")

    # A handful of results under several conditions: name the conditions, so
    # "1 quán" where the district has four hot-pot places does not read as
    # missing data.
    if total <= 3:
        filters = _filters_applied(intent, lang)
        if filters:
            parts.append(
                "Chỉ còn ít quán vì mình đã lọc theo: " + ", ".join(filters)
                + ". Bỏ bớt điều kiện để xem thêm nhé."
                if lang == "vi" else
                "Only a few are left because I filtered by: " + ", ".join(filters)
                + ". Drop a condition to see more."
            )

    if intent.exclude:
        excluded = ", ".join(intent.exclude)
        parts.append(
            f"Đã loại các quán có {excluded}." if lang == "vi"
            else f"Excluded places with {excluded}."
        )

    # Read but not checkable: the data has no seating capacity, and saying
    # nothing read as if "nhóm 5 người" had been ignored.
    if intent.party_size and intent.party_size >= GROUP_SIZE:
        parts.append(
            f"Mình chưa có dữ liệu sức chứa, nên gọi đặt bàn trước cho {intent.party_size} người nhé."
            if lang == "vi"
            else f"I have no seating data, so call ahead to book for {intent.party_size}."
        )

    return " ".join(parts)


# A party this size or larger is told to book ahead.
GROUP_SIZE = 4


def _filters_applied(intent, lang: str) -> list[str]:
    """The hard conditions search applied, in words."""
    vi = lang == "vi"
    out = []
    if intent.open_now:
        out.append("đang mở cửa" if vi else "open now")
    for tag in intent.time_tags:
        out.append(f"mở cửa buổi {tag}" if vi else f"open in the {tag}")
    if intent.price_max:
        out.append(f"giá ≤ {int(intent.price_max):,}đ".replace(",", ".") if vi
                   else f"price ≤ {int(intent.price_max):,}đ")
    if intent.price_min:
        out.append(f"giá ≥ {int(intent.price_min):,}đ".replace(",", ".") if vi
                   else f"price ≥ {int(intent.price_min):,}đ")
    if intent.min_rating:
        out.append(f"điểm ≥ {intent.min_rating:g}" if vi else f"score ≥ {intent.min_rating:g}")
    if intent.party_size and intent.party_size >= 2:
        out.append("bỏ quán suất 1 người" if vi else "no single-portion places")
    return out


def _search_around(
    history: list[ChatTurn], intent: Intent, user_gps: list[float] | None,
    limit: int, prefs: dict | None,
) -> tuple[SearchResult, pd.DataFrame] | None:
    """More places near the ones already shown, once their district ran out.

    "Còn quán nào khác gần đó không?" after the four lẩu places in Quận 5 used
    to loop back to the same four. "Gần đó" means near those places, so the
    search drops the district and centres on them -- or on the user, when
    their position is known.
    """
    shown = {i for turn in history if turn.role == "bot" for i in turn.ids}
    if not intent.districts or not shown:
        return None
    frame = store.frame
    placed = frame[frame["id"].isin(shown) & ((frame["lat"] != 0) | (frame["lon"] != 0))]
    centre = user_gps or (
        [float(placed["lat"].mean()), float(placed["lon"].mean())] if not placed.empty else None
    )
    if not centre:
        return None
    wider = replace(intent, districts=[], cities=[], wants_nearby=False)
    result = search(
        intent.raw_query, user_gps=centre, limit=limit + len(shown), prefs=prefs,
        intent=wider,
    )
    rows = result.rows[~result.rows["id"].isin(shown)].head(limit)
    if rows.empty:
        return None
    if not user_gps:
        # Distances were measured from the centre of the shown places, not
        # from the user, so they must not be reported as "cách bạn".
        rows = rows.assign(distance_km=tu.UNKNOWN_DISTANCE)
    return result, rows


def respond(
    message: str,
    history: list[ChatTurn] | None = None,
    user_gps: list[float] | None = None,
    lang: str = "vi",
    limit: int = 5,
    prefs: dict | None = None,
) -> dict:
    """Produce a reply plus the restaurant cards that back it up.

    ``prefs`` holds the signed-in diner's tastes ({"favorite_tags": [...],
    "home_city": "hcmc"}); they only nudge the ranking, never filter.
    """
    lang = "vi" if lang not in {"vi", "en"} else lang
    history = history or []
    text = tu.normalize(message)

    # --- small talk, handled before any search ---------------------------
    talk = _small_talk(text)
    if talk:
        reply = {
            "greeting": GREETING_REPLIES, "thanks": THANKS_REPLIES, "help": HELP_REPLIES,
        }[talk][lang]
        return {
            "reply": reply if isinstance(reply, str) else random.choice(reply),
            "results": [],
            "intent": None,
            "kind": talk,
        }

    has_gps = bool(user_gps and len(user_gps) == 2)

    # --- about a place, or pointing back at one ----------------------------
    reference = place_qa.resolve(message, history)
    topics = place_qa.topics_of(message)
    if reference and reference.similar:
        base = place_qa.similar_query(reference.row)
        similar = search(
            f"{base} {reference.remainder}".strip(),
            user_gps=user_gps, limit=limit + 1, prefs=prefs,
        )
        rows = similar.rows[similar.rows["id"] != reference.row.get("id")].head(limit)
        payloads = [row_to_payload(row, similar.intent) for _, row in rows.iterrows()]
        if payloads:
            name = reference.row.get("name", "")
            return {
                "reply": (
                    f"Mấy quán giống **{name}** ({base}) mà bạn có thể thích:"
                    if lang == "vi" else f"Places like **{name}** ({base}):"
                ),
                "results": payloads,
                "intent": similar.intent.to_dict(),
                "kind": "results",
            }
    if reference and (topics or place_qa.is_question(message)):
        return {
            "reply": place_qa.answer(reference.row, topics, lang),
            "results": [row_to_payload(pd.Series(reference.row), None)],
            "intent": None,
            "kind": "place_answer",
        }

    intent = parse_intent(message, has_gps=has_gps)

    # A question about a named place that was not in the last answer:
    # "Phở Thìn Lò Đúc có chỗ đậu xe không".
    if topics and place_qa.is_question(message) and place_qa.strip_question(intent.free_text):
        # The dish joins the unread words: in "bún chả obama giá bao nhiêu"
        # the dish is part of the name. The unread word is what makes it a
        # name rather than a general question about bún chả.
        named = place_qa.find_by_name(
            " ".join(intent.dishes + [place_qa.strip_question(intent.free_text)])
        )
        if named is not None:
            return {
                "reply": place_qa.answer(named, topics, lang),
                "results": [row_to_payload(pd.Series(named), None)],
                "intent": intent.to_dict(),
                "kind": "place_answer",
            }

    # --- follow-up refinement --------------------------------------------
    followed = None
    if _is_follow_up(text, intent):
        followed = _follow(*_conversation(history, has_gps), text, intent, has_gps)
    # "còn gì khác" shows the *next* places, not the same ones again.
    page = 0
    if followed:
        intent, page = followed

    # --- too vague to search ---------------------------------------------
    if not intent.has_constraints and _matches_any(text, HUNGRY_CUES):
        missing = _missing_slots(intent)
        return {
            "reply": random.choice(CLARIFY_QUESTIONS[lang]),
            "results": [],
            "intent": intent.to_dict(),
            "kind": "clarify",
            "slots_missing": missing,
            "chips": _slot_chips(intent, lang, missing),
        }

    # --- search -----------------------------------------------------------
    # The order is on the intent before searching, so it ranks every match and
    # not just a page of them.
    if not followed:
        intent = _read_subject(message, has_gps)
    offset = page * limit
    result = search(
        intent.raw_query, user_gps=user_gps, limit=max(limit + offset, 10),
        prefs=prefs, intent=intent,
    )

    rows = result.rows.iloc[offset : offset + limit]
    exhausted = False
    if rows.empty and offset:
        around = _search_around(history, result.intent, user_gps, limit, prefs)
        if around:
            wider, rows = around
            payloads = [row_to_payload(row, wider.intent) for _, row in rows.iterrows()]
            area = result.intent.districts[0]
            lead = (
                f"Ở {area} mình đã gợi ý hết, đây là các quán gần đó:"
                if lang == "vi" else f"That's everything in {area}; here are places nearby:"
            )
            highlight = _describe_top(payloads[0], lang)
            return {
                "reply": " ".join(part for part in (lead, highlight) if part),
                "results": payloads,
                "intent": wider.intent.to_dict(),
                "kind": "results",
                "total_matches": wider.total_before_ranking,
                "relaxed_filters": wider.relaxed_filters,
            }
        # Nothing further out either: wrap to the start and say so.
        rows = result.rows.head(limit)
        exhausted = True

    payloads = [row_to_payload(row, result.intent) for _, row in rows.iterrows()]

    if not payloads and result.intent.confidence <= UNCLEAR_CONFIDENCE:
        missing = _missing_slots(result.intent)
        words = result.intent.free_text or (message or "").strip()
        return {
            "reply": UNCLEAR_REPLIES[lang].format(words=words[:40]),
            "results": [],
            "intent": result.intent.to_dict(),
            "kind": "clarify",
            "slots_missing": missing,
            "chips": _slot_chips(result.intent, lang, missing),
        }

    if not payloads:
        template = random.choice(NOT_FOUND_REPLIES[lang])
        return {
            "reply": template.format(query=(message or "").strip()[:60]),
            "results": [],
            "intent": result.intent.to_dict(),
            "kind": "not_found",
        }

    # The user asked for somewhere nearby but we have no coordinates.
    #
    # The proximity request used to be dropped silently and the answer came
    # back ranked by relevance, so "quán phở gần đây" listed places in Hà Nội
    # and Đà Lạt as though they were nearby. Say what is missing instead, and
    # fall back to quality rather than pretending the order means proximity.
    # Not once a follow-up asked for another order ("rẻ hơn đi"): this reply
    # was given the turn before, and "highest-rated" would no longer be true.
    if result.intent.wants_nearby and not has_gps and result.intent.sort_by == "rating":
        return {
            "reply": NEED_LOCATION_REPLIES[lang],
            "results": payloads,
            "intent": result.intent.to_dict(),
            "kind": "need_location",
            "total_matches": result.total_before_ranking,
            "relaxed_filters": result.relaxed_filters,
        }

    reply = _success_reply(result, payloads, lang)
    if exhausted:
        reply += (
            " (Mình đã hết gợi ý mới nên quay lại từ đầu nhé!)"
            if lang == "vi"
            else " (That's everything I have, so I've looped back to the top.)"
        )

    # A broad query still gets its results; the chips sit under them so the
    # user can narrow without being made to answer a question first.
    missing = _missing_slots(result.intent)
    chips = (
        _slot_chips(result.intent, lang, missing)
        if missing and result.total_before_ranking > CHIP_THRESHOLD
        else []
    )

    return {
        "reply": reply,
        "results": payloads,
        "intent": result.intent.to_dict(),
        "kind": "results",
        "total_matches": result.total_before_ranking,
        "relaxed_filters": result.relaxed_filters,
        "slots_missing": missing,
        "chips": chips,
    }
