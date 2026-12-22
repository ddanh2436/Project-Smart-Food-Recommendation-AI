# -*- coding: utf-8 -*-
"""Offline self-checks for the chat conversation, whole-word matching and the
HTTP error codes.

No server, database or model needed:  python test_chat.py
"""

import logging
import os
import sys
import threading
import time

# Set before config is imported: a value already in the environment beats .env.
os.environ.update(
    ENABLE_SEMANTIC_SEARCH="false", ENABLE_YOLO="false", ENABLE_SENTIMENT="false",
    GEMINI_API_KEY="", MONGO_URI="", INTERNAL_API_TOKEN="", ADMIN_TOKEN="",
)
sys.stdout.reconfigure(encoding="utf-8")

import data_store

DOCS: list[dict] = []
LOAD_ERROR: list[str | None] = [None]


def _fetch(self):
    if not DOCS:
        return data_store._empty_frame(), LOAD_ERROR[0]
    return self._normalize(DOCS), None


data_store.RestaurantStore._fetch = _fetch

from fastapi.testclient import TestClient

import api
import search
import vision
from config import settings

logging.disable(logging.CRITICAL)

FAILED: list[str] = []


def check(case: str, ok: bool, got="") -> None:
    """Record a failed case and go on, so one failure does not hide the rest."""
    if not ok:
        FAILED.append(f"{case}: got {got}")


# --------------------------------------------------------------------------
# Fake restaurants
# --------------------------------------------------------------------------
PRICES: dict[str, int] = {}
INFO: dict[str, tuple[str, str]] = {}  # id -> (dish, district)


def place(name, dish, district="Quận 1", price=40_000, rating=8.0, extra=(), hours="00:00 - 23:59"):
    ident = f"{len(DOCS) + 1:024x}"
    text = f"{price:,}".replace(",", ".") + "đ"
    DOCS.append({
        "_id": ident, "tenQuan": name, "tags": ["TPHCM", district, *([dish] if dish else []), *extra],
        "diaChi": f"{len(DOCS) + 1} Đường Mẫu, {district}, TPHCM",
        "giaCa": f"{text} - {text}", "gioMoCua": hours, "lat": 10.7 + len(DOCS) / 1000,
        "lon": 106.7, "diemTrungBinh": rating, "diemTrungBinhAdj": rating, "reviewCount": 20,
    })
    PRICES[ident], INFO[ident] = price, (dish, district)
    return ident


def build_docs() -> None:
    letters = ["An", "Bình", "Cúc", "Dung", "Giang", "Hạnh", "Khôi", "Lan", "Mai", "Nga",
               "Oanh", "Phúc", "Quỳnh", "Sen", "Trúc", "Uyên", "Vân", "Xuân"]
    # Cheap places are the badly rated ones, so "rẻ hơn" must look past page one.
    for n, letter in enumerate(letters):
        place(f"Phở {letter}", "phở", price=25_000 + 3_000 * n, rating=5.0 + n * 0.25)
    for n, letter in enumerate(letters[:8]):
        place(f"Phở {letter} Ba", "phở", "Quận 3", price=28_000 + 4_000 * n, rating=6.0 + n * 0.3)
    for n, letter in enumerate(letters[:3]):
        place(f"Phở {letter} Mười", "phở", f"Quận {10 + n}", price=30_000, rating=9.9)
    for n, letter in enumerate(letters[:8]):
        place(f"Cơm {letter}", "cơm tấm", price=35_000 + 5_000 * n, rating=7.0)
    for n, letter in enumerate(letters[:4]):
        place(f"Bún Bò {letter}", "bún bò", price=30_000 + 10_000 * n)
        place(f"Lẩu {letter}", "lẩu", price=120_000 + 40_000 * n)
    place("Lẩu Ba Miền", "lẩu", "Quận 3", price=150_000)


# --------------------------------------------------------------------------
# Whole words
# --------------------------------------------------------------------------
W: dict[str, str] = {}


def build_word_docs() -> None:
    W["goc"] = place("Quán Chính Gốc", "cơm", extra=["chính gốc"])
    W["quoc"] = place("Quán Phú Quốc", "cơm", extra=["món phú quốc"])
    W["oc"] = place("Ốc Đào", "ốc")
    W["bo_khong"] = place("Bò Không Gian Xanh", "cơm", extra=["bò không"])
    W["bo_kho"] = place("Gỏi Cô Tư", "bò khô")
    W["an_toi"] = place("Tiệm Hoa Sữa", "cơm", extra=["ăn tối"], hours="06:00 - 10:00")
    W["sang_only"] = place("Tiệm Nắng Mai", "cơm", hours="06:00 - 10:00")
    W["beefsteak"] = place("Beefsteak Nam Sơn", "Beefsteak")
    W["boundary"] = place("Bò Né Ba Ngon", "bò né", extra=["bún"])


def found(query: str, **kwargs) -> set[str]:
    return set(search.search(query, limit=200, **kwargs).rows["id"])


def check_whole_words() -> None:
    names = lambda ids: sorted(d["tenQuan"] for d in DOCS if d["_id"] in ids)

    got = found("ốc")
    check("word 'ốc'", W["oc"] in got and not got & {W["goc"], W["quoc"]}, names(got))
    got = found("bò khô")
    check("word 'bò khô' vs 'bò không'", W["bo_kho"] in got and W["bo_khong"] not in got, names(got))
    got = found("quán ăn tối")
    check("tag 'ăn tối' meets 'tối'", W["an_toi"] in got and W["sang_only"] not in got,
          f"ăn tối={W['an_toi'] in got}, morning only={W['sang_only'] in got}")
    got = found("steak")
    check("'steak' finds Beefsteak", W["beefsteak"] in got and W["oc"] not in got, names(got)[:8])
    got = found("bún bò")
    check("last tag + first name word", W["boundary"] not in got and len(got) >= 4, names(got))


def check_prefs_only_reorder() -> None:
    prefs = {"favorite_tags": ["bún", "cay", "ốc"], "home_city": "hanoi"}
    for query in ("phở ở quận 1", "phở", "quán ăn ở quận 1", "cơm tấm dưới 50k"):
        plain = search.search(query, limit=200)
        liked = search.search(query, limit=200, prefs=prefs)
        check(f"prefs keep every row for {query!r}",
              set(plain.rows["id"]) == set(liked.rows["id"])
              and plain.total_before_ranking == liked.total_before_ranking,
              (plain.total_before_ranking, liked.total_before_ranking))


# --------------------------------------------------------------------------
# Conversation
# --------------------------------------------------------------------------
class Talk:
    def __init__(self, client, *messages):
        self.client, self.history, self.last = client, [], None
        for message in messages:
            self.say(message)

    def say(self, message: str, **extra) -> dict:
        response = self.client.post(
            "/chat", json={"message": message, "history": self.history[-20:], **extra}
        )
        assert response.status_code == 200, (message, response.status_code, response.text)
        body = self.last = response.json()
        check(f"chips and slots_missing are lists after {message!r}",
              isinstance(body.get("chips"), list) and isinstance(body.get("slots_missing"), list), body)
        self.history += [
            {"role": "user", "text": message},
            {"role": "bot", "text": body["reply"][:1000], "ids": [r["id"] for r in body["results"]]},
        ]
        return body


def ids(body: dict) -> list[str]:
    return [r["id"] for r in body["results"]]


def brief(body: dict):
    intent = body.get("intent") or {}
    return {
        **{k: intent.get(k) for k in ("dishes", "districts", "price_max", "sort_by")},
        "kind": body["kind"],
        "cards": [(*INFO[i], PRICES[i]) for i in ids(body)],
    }


def holds(case: str, body: dict, dish=None, district=None, price_max=None, cheapest_first=False) -> None:
    cards = ids(body)
    intent = body.get("intent") or {}
    ok = bool(cards)
    if dish:
        ok &= intent.get("dishes") == [dish] and all(INFO[i][0] == dish for i in cards)
    if district:
        ok &= intent.get("districts") == [district] and all(INFO[i][1] == district for i in cards)
    if price_max:
        ok &= intent.get("price_max") == price_max and all(PRICES[i] <= price_max for i in cards)
    if cheapest_first:
        ok &= [PRICES[i] for i in cards] == sorted(PRICES[i] for i in cards)
    check(case, ok, brief(body))


def cheapest(dish: str, district: str, count: int = 5) -> list[int]:
    return sorted(PRICES[i] for i, info in INFO.items() if info == (dish, district))[:count]


def check_slots(client) -> None:
    body = Talk(client, "quán ở Quận 1").last
    check("broad query has chips", bool(body["chips"]), (body["total_matches"], body["chips"]))
    check("broad query misses dish", "dish" in body["slots_missing"], body["slots_missing"])
    for message in ("xin chào", "cảm ơn", "bạn giúp được gì", "tôi đói", ""):
        Talk(client, message)


def check_follow_ups(client) -> None:
    start = "phở ở Quận 1"

    body = Talk(client, start, "rẻ hơn đi, dưới 50k").last
    holds("cheaper + under 50k", body, "phở", "Quận 1", 50_000, cheapest_first=True)

    body = Talk(client, start, "rẻ hơn đi").last
    holds("cheaper", body, "phở", "Quận 1", cheapest_first=True)
    check("cheaper ranks over every match",
          [PRICES[i] for i in ids(body)] == cheapest("phở", "Quận 1"), brief(body))

    body = Talk(client, start, "còn quán nào khác ở quận 3").last
    holds("other places in district 3", body, "phở", "Quận 3")
    check("district switch starts at page one",
          ids(body) == ids(Talk(client, "phở ở Quận 3").last), brief(body))

    body = Talk(client, start, "dưới 50k thôi").last
    holds("under 50k only", body, "phở", "Quận 1", 50_000)

    body = Talk(client, "quán ở Quận 1", "dưới 50k thôi").last
    holds("no dish: keeps district", body, district="Quận 1", price_max=50_000)


def check_paging(client) -> None:
    start = "phở ở Quận 1"
    ten = ids(Talk(client).say(start, limit=10))
    talk = Talk(client, start)
    first = ids(talk.last)
    second = ids(talk.say("còn gì khác"))
    third = ids(talk.say("còn gì khác"))
    check("more: next places", second == ten[5:10], (ten, first, second))
    check("more: nothing repeats", len(set(first + second + third)) == len(first + second + third) == 15,
          [len(first), len(second), len(third), len(set(first + second + third))])

    paged = Talk(client, start, "còn gì khác", "dưới 50k thôi").last
    fresh = Talk(client, start, "dưới 50k thôi").last
    check("new condition returns to the top", ids(paged) == ids(fresh), (brief(paged), brief(fresh)))

    talk = Talk(client, start, "dưới 70k thôi", "rẻ hơn đi")
    holds("chain: cheaper", talk.last, "phở", "Quận 1", 70_000, cheapest_first=True)
    pages = ids(talk.last)
    for turn in (1, 2):
        body = talk.say("còn gì khác")
        holds(f"chain: more #{turn}", body, "phở", "Quận 1", 70_000, cheapest_first=True)
        pages += ids(body)
    check("chain: pages are the whole list by price, no repeats",
          len(set(pages)) == len(pages) and [PRICES[i] for i in pages] == cheapest("phở", "Quận 1", 15),
          [PRICES[i] for i in pages])
    body = talk.say("ở quận 3 thì sao")
    holds("chain: then district 3", body, "phở", "Quận 3", 70_000, cheapest_first=True)
    check("chain: district 3 from the top",
          [PRICES[i] for i in ids(body)] == cheapest("phở", "Quận 3"), brief(body))


def check_new_search(client) -> None:
    body = Talk(client, "phở ở Quận 1", "quán dưới 50k ở Quận 3").last
    intent = body["intent"]
    check("full sentence drops the old dish",
          intent["dishes"] == [] and intent["districts"] == ["Quận 3"] and intent["price_max"] == 50_000
          and all(INFO[i][1] == "Quận 3" for i in ids(body)) and bool(ids(body)), brief(body))
    body = Talk(client, "phở ở Quận 3", "lẩu dưới 200k").last
    intent = body["intent"]
    check("dish + price drops the old area",
          intent["dishes"] == ["lẩu"] and intent["districts"] == [] and intent["price_max"] == 200_000
          and {INFO[i][1] for i in ids(body)} == {"Quận 1", "Quận 3"}, brief(body))


def check_small_talk_and_cold_starts(client) -> None:
    for talk_turn in ("cảm ơn", "xin chào"):
        body = Talk(client, "phở ở Quận 1", talk_turn, "dưới 50k thôi").last
        holds(f"{talk_turn!r} keeps the topic", body, "phở", "Quận 1", 50_000)
    for history in ((), ("xin chào",)):
        for message in ("rẻ hơn đi", "còn gì khác", "dưới 50k thôi"):
            response_ok = True
            try:
                Talk(client, *history, message)
            except AssertionError as exc:
                response_ok = exc
            check(f"{message!r} with nothing before {history}", response_ok is True, response_ok)


# --------------------------------------------------------------------------
# HTTP errors
# --------------------------------------------------------------------------
PHOTO = {"file": ("a.jpg", b"not really a photo", "image/jpeg")}


def check_empty_store(client) -> None:
    original = api.predict_food
    api.predict_food = lambda file: {"food_name": "Phở", "confidence": 0.9, "tier": "confident"}
    try:
        for error in ("MongoDB read failed: giả lập", None):
            LOAD_ERROR[0] = error
            api.store.reload()
            for path, kwargs in (
                ("/recommend", {"json": {"query": "phở"}}),
                ("/recommend", {"json": {}}),
                ("/chat", {"json": {"message": "phở ở Quận 1"}}),
                ("/chat", {"json": {"message": "quán ở Quận 1"}}),
                ("/search-by-image", {"files": PHOTO}),
            ):
                r = client.post(path, **kwargs)
                detail = r.json().get("detail")
                check(f"empty store {path} {kwargs.get('json')} error={error!r}",
                      r.status_code == 503 and (detail == error if error else bool(detail)),
                      (r.status_code, r.text[:150]))
            for message in ("xin chào", "cảm ơn", "bạn giúp được gì", "", "   "):
                r = client.post("/chat", json={"message": message})
                check(f"empty store chat {message!r}", r.status_code == 200, (r.status_code, r.text[:150]))
            r = client.get("/health")
            check("empty store /health", r.status_code == 200 and r.json()["status"] == "degraded",
                  (r.status_code, r.text[:200]))
    finally:
        api.predict_food = original


def check_uploads(client) -> None:
    ready, detect = vision.FoodDetector.ready, api.detector.detect
    limit = settings.max_upload_mb
    vision.FoodDetector.ready = property(lambda self: True)
    api.detector.detect = lambda *args, **kwargs: []
    object.__setattr__(settings, "max_upload_mb", 1)
    try:
        for path in ("/predict-food", "/search-by-image"):
            for label, content, mime, want in (
                ("empty", b"", "image/jpeg", 400),
                ("wrong type", b"hello", "text/plain", 415),
                ("one byte over", b"x" * (1024 * 1024 + 1), "image/jpeg", 413),
                ("exactly the limit", b"x" * (1024 * 1024), "image/jpeg", 200),
            ):
                r = client.post(path, files={"file": ("a", content, mime)})
                check(f"upload {path} {label}", r.status_code == want, (r.status_code, r.text[:150]))
    finally:
        vision.FoodDetector.ready, api.detector.detect = ready, detect
        object.__setattr__(settings, "max_upload_mb", limit)


def check_health_while_busy(client) -> None:
    for path, payload, owner, attribute in (
        ("/recommend", {"query": "phở"}, api, "search"),
        ("/chat", {"message": "phở"}, api.chat_engine, "search"),
    ):
        original = getattr(owner, attribute)
        entered, release, done = threading.Event(), threading.Event(), threading.Event()

        def slow(*args, **kwargs):
            entered.set()
            release.wait(5)
            return original(*args, **kwargs)

        setattr(owner, attribute, slow)
        status = []

        def request():
            status.append(client.post(path, json=payload).status_code)
            done.set()

        thread = threading.Thread(target=request)
        try:
            thread.start()
            assert entered.wait(5), path
            started = time.perf_counter()
            health = client.get("/health")
            took = time.perf_counter() - started
            check(f"/health during a slow {path}",
                  health.status_code == 200 and took < 1.0 and not done.is_set(),
                  (health.status_code, f"{took:.2f}s", done.is_set()))
        finally:
            release.set()
            thread.join(10)
            setattr(owner, attribute, original)
        check(f"slow {path} still answers", status == [200], status)


def run(step, *args) -> None:
    """A step that blows up is one failure, not the end of the run."""
    try:
        step(*args)
    except Exception as exc:  # noqa: BLE001
        FAILED.append(f"{step.__name__}: {type(exc).__name__} {exc}")


if __name__ == "__main__":
    with TestClient(api.app) as client:  # starts with an empty store
        assert not settings.mongo_uri and not settings.internal_api_token
        run(check_empty_store, client)

        build_docs()
        api.store.reload()
        run(check_slots, client)
        run(check_follow_ups, client)
        run(check_paging, client)
        run(check_new_search, client)
        run(check_small_talk_and_cold_starts, client)
        run(check_uploads, client)
        run(check_health_while_busy, client)

        build_word_docs()
        api.store.reload()
        run(check_whole_words)
        run(check_prefs_only_reorder)

    for line in FAILED:
        print("FAIL", line)
    assert not FAILED, f"{len(FAILED)} chat case(s) failed"
    print("chat self-checks passed")
