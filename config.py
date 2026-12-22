"""Runtime configuration for the VietNomNom AI service.

Every setting is read from the environment so the same code can run locally,
on Hugging Face Spaces, or anywhere else. See `.env.example` for the full list.

Everything here runs on free, self-hosted models — there is no paid API key
anywhere in this service.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional: on Hugging Face the vars come from Settings.
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).with_name(".env"))
except ImportError:  # pragma: no cover
    pass

BASE_DIR = Path(__file__).resolve().parent


def _flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _range(name: str, default: tuple[float, float] | None) -> tuple[float, float] | None:
    try:
        low, high = (float(part) for part in os.getenv(name, "").split(","))
    except ValueError:
        return default
    return (low, high) if low < high else default


def _csv(name: str, default: str) -> list[str]:
    raw = os.getenv(name, "").strip() or default
    return [part.strip() for part in raw.split(",") if part.strip()]


# What a model needs besides its name: query prefix, passage prefix, and the
# cosines that count as 0 and 1. Keyed by model, so EMBEDDING_MODEL alone is
# enough to switch, and no model is left with the settings of another.
#
# e5 packs every cosine into about 0.77-0.89, so unscaled any row at all scored
# W_SEMANTIC * 0.8 and cleared MIN_CONTENT_SCORE in search.py. The range is the
# straight line that puts the median and the 99th percentile of e5's cosines on
# those of MiniLM, the model before it, which the weights and floors there were set with: 0.816 ->
# 0.358 and 0.872 -> 0.681, over the 102 distinct texts search_eval.json embeds
# x 5,506 restaurants. No relevance grade was read.
_EMBEDDING_DEFAULTS = {
    "intfloat/multilingual-e5-small": ("query: ", "passage: ", (0.754, 0.927)),
}


@dataclass(frozen=True)
class Settings:
    # --- Database ---
    mongo_uri: str = os.getenv("MONGO_URI", "").strip()
    db_name: str = os.getenv("DB_NAME", "VietNomNom").strip()
    collection_name: str = os.getenv("COLLECTION_NAME", "restaurants").strip()
    reviews_collection: str = os.getenv("REVIEWS_COLLECTION", "reviews").strip()

    # --- Server ---
    host: str = os.getenv("HOST", "0.0.0.0").strip()
    port: int = _int("PORT", 5000)
    cors_origins: list[str] = field(default_factory=lambda: _csv("CORS_ORIGINS", "*"))

    # --- Models (all free, downloaded from the Hugging Face Hub) ---
    yolo_model_path: str = os.getenv("YOLO_MODEL_PATH", "best.pt").strip()
    sentiment_model: str = os.getenv(
        "SENTIMENT_MODEL", "5CD-AI/Vietnamese-Sentiment-visobert"
    ).strip()
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
    ).strip()
    _query, _passage, _cosines = _EMBEDDING_DEFAULTS.get(embedding_model, ("", "", None))
    # Not stripped: the trailing space is part of the prefix. Blank means the
    # model's own default, since an older .env lists both variables empty.
    embedding_query_prefix: str = os.getenv("EMBEDDING_QUERY_PREFIX") or _query
    embedding_passage_prefix: str = os.getenv("EMBEDDING_PASSAGE_PREFIX") or _passage
    # None leaves the cosine as the model gives it.
    embedding_cosine_range: tuple[float, float] | None = _range(
        "EMBEDDING_COSINE_RANGE", _cosines
    )
    # gte-multilingual ships its own model code; only enable for a model you trust.
    embedding_trust_remote_code: bool = _flag("EMBEDDING_TRUST_REMOTE_CODE", False)
    # Row vectors keyed by model and text, so a reload encodes only new rows.
    embedding_cache_path: str = os.getenv(
        "EMBEDDING_CACHE_PATH", "embeddings_cache.npz"
    ).strip()

    # --- Feature switches ---
    # Semantic search loads a ~120MB embedding model. Turn it off on a
    # RAM-constrained Space and search falls back to TF-IDF only.
    enable_semantic_search: bool = _flag("ENABLE_SEMANTIC_SEARCH", True)
    enable_sentiment: bool = _flag("ENABLE_SENTIMENT", True)
    enable_yolo: bool = _flag("ENABLE_YOLO", True)

    # --- Language-model parser (free tier; off when no key is set) ---
    # Only a query the rules could not read is sent, and only its text; the
    # model fills intent slots and never names a restaurant.
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    llm_model: str = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip()
    llm_fallback_model: str = os.getenv(
        "LLM_FALLBACK_MODEL", "gemini-3.1-flash-lite"
    ).strip()
    # Requests per UTC day before the parser stops calling out, so a traffic
    # spike cannot run past the free quota.
    llm_daily_cap: int = _int("LLM_DAILY_CAP", 800)
    llm_timeout_seconds: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "6") or 6)
    # Queries read at or below this confidence go to the model.
    llm_confidence_gate: float = float(os.getenv("LLM_CONFIDENCE_GATE", "0.5") or 0.5)

    # --- Behaviour ---
    data_refresh_seconds: int = _int("DATA_REFRESH_SECONDS", 900)
    max_upload_mb: int = _int("MAX_UPLOAD_MB", 10)
    max_results: int = _int("MAX_RESULTS", 64)

    # --- Admin ---
    admin_token: str = os.getenv("ADMIN_TOKEN", "").strip()
    # Shared with the backend, which sends it as `x-internal-token`. When set,
    # every data endpoint requires it; see the middleware in api.py.
    internal_api_token: str = os.getenv("INTERNAL_API_TOKEN", "").strip()

    @property
    def yolo_weights(self) -> Path:
        """Absolute path to the YOLO weights, independent of the working dir."""
        candidate = Path(self.yolo_model_path)
        return candidate if candidate.is_absolute() else BASE_DIR / candidate

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


settings = Settings()
