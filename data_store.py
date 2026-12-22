# -*- coding: utf-8 -*-
"""In-memory restaurant store with a TF-IDF and an embedding index.

Fixes carried over from the original ``api.py``:

* ``MONGO_URI`` was hardcoded to the literal string ``"//"`` — it now comes
  from the environment and a missing value is reported instead of silently
  producing an empty database.
* ``tfidf_vectorizer`` was only assigned inside the non-empty branch, so an
  empty collection left it ``None`` and every ``/recommend`` call raised.
  With no rows to index every score is now simply zero.
* the ``rating`` column was assumed to exist; a collection without
  ``diemTrungBinh`` made sorting raise ``KeyError``. Every column the ranker
  touches is now guaranteed present with a sensible default.
* data was read exactly once at startup, so newly crawled restaurants never
  appeared. The store now refreshes on a TTL, in the background, and keeps
  serving the previous data until the new one is complete.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import knowledge as kb
import text_utils as tu
from config import BASE_DIR, settings

logger = logging.getLogger(__name__)

# How long after a failed or empty read the collection is tried again.
RETRY_SECONDS = 60

# Rows encoded per model call. Small, because a search arriving during a
# refresh waits for the call in progress.
ENCODE_BATCH = 16

# Mongo field name -> the name used everywhere in this service.
FIELD_RENAMES = {
    "tenQuan": "name",
    "diemTrungBinh": "rating",
    "giaCa": "price_text",
    "diaChi": "address",
    "gioMoCua": "opening_hours",
    "avatarUrl": "image_url",
    "urlGoc": "source_url",
    "diemKhongGian": "score_space",
    "diemViTri": "score_location",
    "diemChatLuong": "score_quality",
    "diemPhucVu": "score_service",
    "diemGiaCa": "score_price",
    # Computed and stored by the backend (rating-stats.service.ts). Reading
    # them here is what keeps the chatbot's ordering identical to the website's.
    "reviewCount": "review_count",
    "diemTrungBinhAdj": "rating_adjusted",
    "diemKhongGianAdj": "score_space_adjusted",
    "diemViTriAdj": "score_location_adjusted",
    "diemChatLuongAdj": "score_quality_adjusted",
    "diemPhucVuAdj": "score_service_adjusted",
    "diemGiaCaAdj": "score_price_adjusted",
}
SUB_SCORES = ["score_space", "score_location", "score_quality", "score_service", "score_price"]

# Aspects precomputed by aspect_index.py. Kept as flat columns rather than a
# nested dict so the ranker can read them as numpy arrays.
ASPECT_KEYS = ["food", "price", "service", "space", "hygiene", "parking"]
ASPECT_RATIO_COLUMNS = [f"aspect_{key}" for key in ASPECT_KEYS]
ASPECT_COUNT_COLUMNS = [f"aspect_{key}_n" for key in ASPECT_KEYS]

# Columns the ranker relies on, with the default used when absent.
REQUIRED_COLUMNS: dict[str, Any] = {
    "id": "",
    "name": "",
    "tags": "",
    "address": "",
    "opening_hours": "",
    "price_text": "",
    "image_url": "",
    "source_url": "",
    "rating": 0.0,
    "price": 0.0,
    "lat": 0.0,
    "lon": 0.0,
    "district": "",
    "city": "",
    "score_space": 0.0,
    "score_location": 0.0,
    "score_quality": 0.0,
    "score_service": 0.0,
    "score_price": 0.0,
    "review_count": 0.0,
    "rating_adjusted": 0.0,
    **{f"{name}_adjusted": 0.0 for name in SUB_SCORES},
    **{name: 0.0 for name in ASPECT_RATIO_COLUMNS},
    **{name: 0.0 for name in ASPECT_COUNT_COLUMNS},
}

NUMERIC_COLUMNS = [
    "rating", "price", "lat", "lon",
    "score_space", "score_location", "score_quality",
    "score_service", "score_price",
    "review_count", "rating_adjusted",
    *[f"{name}_adjusted" for name in SUB_SCORES],
    *ASPECT_RATIO_COLUMNS, *ASPECT_COUNT_COLUMNS,
]
# --------------------------------------------------------------------------
# Rating shrinkage
#
# The raw rating is not comparable across restaurants, because the best-rated
# ones are also the least reviewed. Measured on the live data:
#
#     rating 9.5-10.0   488 places   median  1 review
#     rating 8.0-9.5   1415 places   median  2 reviews
#     rating 6.0-8.0   3012 places   median  6 reviews
#
# So a 10.0 is usually one person's opinion, while a 7.9 can rest on hundreds.
# Ranking on the raw number therefore promotes noise: a search for pho in Hanoi
# put a 10.0-rated fried-rice place above well-reviewed pho specialists.
#
# The fix is the standard Bayesian shrinkage toward the global mean,
#
#     adjusted = (C * m + n * R) / (C + n)
#
# and it is computed ONCE, by the backend, in rating-stats.service.ts. This
# module used to carry a second implementation of the same formula, with its
# own copy of the constants and its own global mean taken from its own
# snapshot. Two implementations of one ranking rule is a standing bug: the
# website ordered results by the backend's numbers while the assistant ordered
# them by its own, and a change to either one silently put the two out of step.
# The value is read from `diemTrungBinhAdj` now, and the review count from
# `reviewCount`, both already on the document.
#
# Only ranking uses the adjusted value; the raw rating is what gets displayed,
# so the UI never shows a number that contradicts the order.


def _empty_frame() -> pd.DataFrame:
    frame = pd.DataFrame({name: pd.Series(dtype="object")
                          for name in REQUIRED_COLUMNS})
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.Series(dtype="float64")
    return frame


def extract_district(address: str) -> str:
    """Find the district a stored address belongs to.

    Uses full-name, word-boundary patterns. The old version tested every
    alias as a bare substring, including two-letter ones, so "st" matched
    inside "Street" and mislabelled the row.
    """
    if not isinstance(address, str) or not address:
        return ""
    # Longest canonical name first so "Quận 12" is preferred over "Quận 1".
    for name in sorted(kb.DISTRICT_TO_CITY, key=len, reverse=True):
        if kb.ADDRESS_PATTERNS[name].search(address):
            return name
    return ""


def extract_city(address: str, district: str) -> str:
    """Resolve the city, preferring the district's known parent."""
    if district:
        city = kb.DISTRICT_TO_CITY.get(district)
        if city:
            return city
    if not isinstance(address, str) or not address:
        return ""
    for city, pattern in kb.CITY_PATTERNS.items():
        if pattern.search(address):
            return city
    return ""


def _tags_to_text(value) -> str:
    """Normalize the tags field, which may be a list or a string."""
    if isinstance(value, (list, tuple, set)):
        return " ".join(str(item) for item in value if item)
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value)


def rescale_cosine(
    cosine: np.ndarray, span: tuple[float, float] | None
) -> np.ndarray:
    """Spread ``span`` over 0..1, so search.py's weights fit any model."""
    if span is None:
        return cosine
    low, high = span
    return np.clip((cosine - low) / (high - low), 0.0, 1.0)


@dataclass(frozen=True)
class Snapshot:
    """One load of the collection with the indexes built from it.

    Never modified once built. A search holds on to one, so its scores line up
    with its rows even when a refresh finishes half way through.
    """

    frame: pd.DataFrame
    # Turns texts into vectors with the model that made ``embeddings``.
    encode: Callable[[list[str]], np.ndarray]
    loaded_at: float = 0.0
    vectorizer: TfidfVectorizer | None = None
    tfidf_matrix: Any = None
    embeddings: np.ndarray | None = None
    embedding_error: str | None = None

    def tfidf_scores(self, query: str) -> np.ndarray:
        """Cosine similarity of ``query`` against every row."""
        if self.vectorizer is None or self.tfidf_matrix is None:
            return np.zeros(len(self.frame), dtype="float32")
        try:
            from sklearn.metrics.pairwise import cosine_similarity

            vector = self.vectorizer.transform([tu.normalize(query)])
            return cosine_similarity(vector, self.tfidf_matrix).ravel()
        except Exception as exc:  # noqa: BLE001
            logger.warning("TF-IDF scoring failed: %s", exc)
            return np.zeros(len(self.frame), dtype="float32")

    def semantic_scores(self, query: str) -> np.ndarray:
        """Similarity in embedding space, or zeros when unavailable."""
        if self.embeddings is None:
            return np.zeros(len(self.frame), dtype="float32")
        try:
            vector = self.encode([settings.embedding_query_prefix + query])
            # Both sides are L2-normalized, so a dot product is the cosine.
            cosine = (self.embeddings @ vector[0]).ravel()
            return rescale_cosine(cosine, settings.embedding_cosine_range)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Semantic scoring failed: %s", exc)
            return np.zeros(len(self.frame), dtype="float32")


class RestaurantStore:
    """Thread-safe holder of the current snapshot of the collection."""

    def __init__(self) -> None:
        # Guards the snapshot, its error and the time of the last attempt. Only
        # held to read or swap them, so /health never waits for a refresh.
        self._lock = threading.Lock()
        self._load_error: str | None = None
        self._attempted_at: float = 0.0
        self._embedder = None
        self._snapshot = self._build(_empty_frame(), loaded_at=0.0)
        # Held for a whole refresh, so there is never more than one.
        self._refresh_lock = threading.Lock()
        self._encode_lock = threading.Lock()

    # ---------------------------------------------------------------- state
    @property
    def snapshot(self) -> Snapshot:
        """The data being served. Take it once and use it throughout when the
        rows and the scores have to match."""
        with self._lock:
            return self._snapshot

    @property
    def frame(self) -> pd.DataFrame:
        return self.snapshot.frame

    @property
    def is_ready(self) -> bool:
        return not self.frame.empty

    @property
    def semantic_ready(self) -> bool:
        return self.snapshot.embeddings is not None

    def tfidf_scores(self, query: str) -> np.ndarray:
        return self.snapshot.tfidf_scores(query)

    def semantic_scores(self, query: str) -> np.ndarray:
        return self.snapshot.semantic_scores(query)

    def status(self) -> dict:
        with self._lock:
            snapshot, load_error = self._snapshot, self._load_error
        return {
            "restaurants": int(len(snapshot.frame)),
            "loaded_at": snapshot.loaded_at,
            "age_seconds": (
                round(time.time() - snapshot.loaded_at, 1)
                if snapshot.loaded_at else None
            ),
            "tfidf_ready": snapshot.tfidf_matrix is not None,
            "semantic_ready": snapshot.embeddings is not None,
            "load_error": load_error,
            "embedding_error": snapshot.embedding_error,
        }

    # ----------------------------------------------------------- refreshing
    def _is_due(self) -> bool:
        with self._lock:
            if self._load_error or self._snapshot.frame.empty:
                return time.time() - self._attempted_at >= RETRY_SECONDS
            return time.time() - self._snapshot.loaded_at > settings.data_refresh_seconds

    def ensure_fresh(self) -> None:
        """Start a refresh when one is due, without waiting for it.

        Only the very first load is waited for: there is nothing to serve yet.
        """
        if not self._is_due():
            return
        if not self._attempted_at:
            self._refresh_if_due()
        elif not self._refresh_lock.locked():
            threading.Thread(
                target=self._refresh_if_due, name="store-refresh", daemon=True
            ).start()

    def _refresh_if_due(self) -> None:
        with self._refresh_lock:
            # Asked again: another caller may have refreshed during the wait.
            if self._is_due():
                self._refresh()

    def reload(self) -> dict:
        """Read the collection and rebuild both indexes before returning.

        Waits for a refresh already running, then still reads again: that one
        may have started before the change the caller wants to see.
        """
        with self._refresh_lock:
            self._refresh()
        return self.status()

    def _refresh(self) -> None:
        """Build a new snapshot and swap it in. Needs ``_refresh_lock``.

        A failed or empty read keeps the snapshot already being served: an
        outage of the database must not empty the search as well.
        """
        current = snapshot = self.snapshot
        try:
            frame, error = self._fetch()
            if not error and not frame.empty:
                snapshot = self._build(frame, loaded_at=time.time())
            elif not error and not current.frame.empty:
                error = (
                    f"Collection {settings.db_name}.{settings.collection_name} "
                    "is empty; still serving the previous data"
                )
        except Exception as exc:  # noqa: BLE001 - surfaced via /health
            error = f"Restaurant reload failed: {exc}"
            logger.exception(error)

        with self._lock:
            self._snapshot = snapshot
            self._load_error = error
            self._attempted_at = time.time()
        logger.info(
            "Store %s: %s restaurants (tfidf=%s, semantic=%s)",
            "kept" if snapshot is current else "reloaded", len(snapshot.frame),
            snapshot.tfidf_matrix is not None, snapshot.embeddings is not None,
        )

    def _build(self, frame: pd.DataFrame, loaded_at: float) -> Snapshot:
        vectorizer, tfidf_matrix = self._build_tfidf(frame)
        embeddings, embedding_error = self._build_embeddings(frame)
        return Snapshot(
            frame=frame,
            encode=self._encode,
            loaded_at=loaded_at,
            vectorizer=vectorizer,
            tfidf_matrix=tfidf_matrix,
            embeddings=embeddings,
            embedding_error=embedding_error,
        )

    def _fetch(self) -> tuple[pd.DataFrame, str | None]:
        if not settings.mongo_uri:
            message = (
                "MONGO_URI is not set — the AI service cannot read restaurants. "
                "Set it in .env locally, or under Settings > Variables and "
                "secrets on Hugging Face Spaces."
            )
            logger.error(message)
            return _empty_frame(), message

        try:
            from pymongo import MongoClient

            # Closed on failure too: an outage is retried every minute, and an
            # open client keeps its monitoring threads.
            with MongoClient(
                settings.mongo_uri,
                serverSelectionTimeoutMS=10_000,
                connectTimeoutMS=10_000,
            ) as client:
                # No second pass over the reviews collection: `reviewCount` is
                # already on each restaurant document, maintained by the backend.
                documents = list(
                    client[settings.db_name][settings.collection_name].find({})
                )
        except Exception as exc:  # noqa: BLE001 - surfaced via /health
            message = f"MongoDB read failed: {exc}"
            logger.exception(message)
            return _empty_frame(), message

        if not documents:
            logger.warning(
                "Collection %s.%s is empty",
                settings.db_name, settings.collection_name,
            )
            return _empty_frame(), None

        return self._normalize(documents), None

    def _normalize(self, documents: list[dict]) -> pd.DataFrame:
        frame = pd.DataFrame(documents)
        frame["id"] = frame["_id"].astype(str)
        frame = frame.rename(columns=FIELD_RENAMES)

        # Guarantee every column the ranker reads, with a typed default.
        for column, default in REQUIRED_COLUMNS.items():
            if column not in frame.columns:
                frame[column] = default

        frame["tags"] = frame["tags"].apply(_tags_to_text).fillna("")
        frame["name"] = frame["name"].fillna("").astype(str)
        frame["address"] = frame["address"].fillna("").astype(str)
        frame["opening_hours"] = frame["opening_hours"].fillna("").astype(str)

        frame["lat"] = frame["lat"].apply(tu.clean_coordinate)
        frame["lon"] = frame["lon"].apply(tu.clean_coordinate)
        frame["price"] = frame["price_text"].apply(tu.clean_price)

        for column in NUMERIC_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)

        # `rating_adjusted` and `review_count` arrive on the documents; see the
        # shrinkage note above. If the backend has never run its rating pass the
        # column is all zeros, and ranking on that would order every restaurant
        # identically -- so fall back to the raw rating and say so in the log.
        if float(frame["rating_adjusted"].max() or 0.0) <= 0.0:
            logger.warning(
                "No diemTrungBinhAdj on any document: run the backend's rating "
                "pass (POST /restaurants/admin/rating-stats). Ranking falls "
                "back to the raw rating until then."
            )
        # Per row too: a document the rating pass skipped has no adjusted score.
        frame["rating_adjusted"] = frame["rating_adjusted"].where(
            frame["rating_adjusted"] > 0, frame["rating"]
        )
        # Sub-scores are only ever shown, never ranked on, so they simply become
        # the adjusted values -- the same rule as the website's withAdjusted().
        # Text saying "món ăn 7.0" beside a card showing 7.6 read as two numbers
        # for one thing.
        for name in SUB_SCORES:
            adjusted = frame[f"{name}_adjusted"]
            frame[name] = adjusted.where(adjusted > 0, frame[name]).round(1)

        # Unpack the precomputed aspect verdicts. A restaurant without them
        # simply scores zero on every aspect, which the ranker reads as "no
        # evidence" -- so a partial index degrades instead of breaking.
        raw_aspects = (
            frame["aspects"] if "aspects" in frame.columns else pd.Series([None] * len(frame))
        )
        for key in ASPECT_KEYS:
            ratios, mentions, verdicts = [], [], []
            for value in raw_aspects:
                entry = value.get(key) if isinstance(value, dict) else None
                if isinstance(entry, dict):
                    ratios.append(float(entry.get("positive_ratio") or 0.0))
                    mentions.append(float(entry.get("mentions") or 0.0))
                    verdicts.append(str(entry.get("verdict") or ""))
                else:
                    ratios.append(0.0)
                    mentions.append(0.0)
                    verdicts.append("")
            frame[f"aspect_{key}"] = ratios
            frame[f"aspect_{key}_n"] = mentions
            # Read, not recomputed: review_insights.verdict is the one rule.
            frame[f"aspect_{key}_verdict"] = verdicts

        frame["district"] = frame["address"].apply(extract_district)
        frame["city"] = [
            extract_city(address, district)
            for address, district in zip(frame["address"], frame["district"])
        ]

        # Pre-folded text for cheap accent-insensitive matching later.
        frame["name_norm"] = frame["name"].apply(tu.normalize)
        frame["tags_norm"] = frame["tags"].apply(tu.normalize)
        frame["search_blob"] = (
            frame["name_norm"] + " " + frame["tags_norm"] + " "
            + frame["district"].apply(tu.normalize)
        ).str.strip()

        return frame.reset_index(drop=True)

    # --------------------------------------------------------------- TF-IDF
    def _build_tfidf(self, frame: pd.DataFrame) -> tuple[TfidfVectorizer | None, Any]:
        """The fitted vectorizer and its matrix, or ``None`` for both."""
        corpus = frame["search_blob"].tolist() if "search_blob" in frame.columns else []
        if not any(text.strip() for text in corpus):
            return None, None
        try:
            # char_wb n-grams tolerate the misspellings and missing diacritics
            # that dominate real queries ("bun bo" vs "bún bò").
            vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 4),
                min_df=1,
                sublinear_tf=True,
            )
            return vectorizer, vectorizer.fit_transform(corpus)
        except Exception as exc:  # noqa: BLE001
            logger.exception("TF-IDF build failed: %s", exc)
            return None, None

    # ------------------------------------------------------------ embedding
    def _build_embeddings(self, frame: pd.DataFrame) -> tuple[np.ndarray | None, str | None]:
        """The row vectors, or ``None`` and the reason there are none."""
        if not settings.enable_semantic_search:
            return None, "disabled by ENABLE_SEMANTIC_SEARCH"
        if frame.empty:
            return None, None

        try:
            if self._embedder is None:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading embedding model %s", settings.embedding_model)
                self._embedder = SentenceTransformer(
                    settings.embedding_model,
                    trust_remote_code=settings.embedding_trust_remote_code,
                )

            texts = [
                settings.embedding_passage_prefix + f"{name}. {tags}".strip(". ")
                for name, tags in zip(frame["name"], frame["tags"])
            ]
            return self._encode_cached(texts), None
        except Exception as exc:  # noqa: BLE001 - optional feature
            logger.warning("Semantic index unavailable, using TF-IDF only: %s", exc)
            return None, str(exc)

    def _encode(self, texts: list[str]) -> np.ndarray:
        # The tokenizer inside is not thread-safe ("Already borrowed").
        with self._encode_lock:
            return self._embedder.encode(
                texts,
                batch_size=ENCODE_BATCH,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype("float32")

    def _encode_cached(self, texts: list[str]) -> np.ndarray:
        """Encode only the rows whose text is not already in the cache file.

        Every reload re-encoded all ~5,500 rows: 79 s at startup on the free
        CPU Space, repeated each DATA_REFRESH_SECONDS. Vectors are now keyed by
        model and text, so a reload encodes only new or edited rows, and a
        cache built on a Kaggle GPU (see kaggle/README.md) is picked up as is.
        """
        path = BASE_DIR / settings.embedding_cache_path
        cached: dict[str, np.ndarray] = {}
        try:
            with np.load(path, allow_pickle=False) as data:
                if str(data["model"]) == settings.embedding_model:
                    cached = dict(zip(data["texts"].tolist(), data["vectors"]))
        except FileNotFoundError:
            pass
        except Exception as exc:  # noqa: BLE001 - a bad cache is just a miss
            logger.warning("Ignoring embedding cache %s: %s", path, exc)

        # Longest first, so a batch holds similar lengths and pads little.
        missing = sorted(
            {text for text in texts if text not in cached}, key=lambda t: (-len(t), t)
        )
        if missing:
            logger.info("Encoding %d of %d rows", len(missing), len(texts))
            for start in range(0, len(missing), ENCODE_BATCH):
                batch = missing[start : start + ENCODE_BATCH]
                cached.update(zip(batch, self._encode(batch)))
                # A full encode takes minutes: give a search waiting for the
                # model its turn, which releasing the lock alone does not.
                time.sleep(0.01)
            keep = sorted(set(texts))
            try:
                np.savez(
                    path,
                    model=np.array(settings.embedding_model),
                    texts=np.array(keep),
                    vectors=np.stack([cached[text] for text in keep]),
                )
            except OSError as exc:  # read-only disk: still serve from memory
                logger.warning("Could not write embedding cache: %s", exc)
        return np.stack([cached[text] for text in texts]).astype("float32")


store = RestaurantStore()
