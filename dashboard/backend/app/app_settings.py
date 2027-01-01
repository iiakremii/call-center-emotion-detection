"""Editable app settings (Paramètres page) with a tiny in-memory cache.

Stored as key/value rows; cached in memory and refreshed on write so every request reads them
cheaply. Only keys in DEFAULTS are accepted — unknown keys are ignored.
"""
from . import models

DEFAULTS = {
    "review_neg_threshold": "30",        # % negative segments that flags a call "à examiner"
    "default_analysis_mode": "complete",  # "complete" | "fast" — preselected analyze action
    "default_with_xai": "true",           # include the XAI per-segment reasoning by default
    "llm_provider": "ollama",             # ollama | groq | cerebras | gemini | openrouter
}

_cache: dict[str, str] = dict(DEFAULTS)


def load(db):
    """Populate the cache from the DB. Call once at startup."""
    merged = dict(DEFAULTS)
    for row in db.query(models.Setting).all():
        if row.key in DEFAULTS:
            merged[row.key] = row.value
    _cache.clear()
    _cache.update(merged)
    return typed()


def update(db, changes: dict):
    """Upsert the given settings (ignoring unknown keys) and refresh the cache."""
    for k, v in changes.items():
        if k not in DEFAULTS or v is None:
            continue
        v = str(v).lower() if isinstance(v, bool) else str(v)
        row = db.get(models.Setting, k)
        if row:
            row.value = v
        else:
            db.add(models.Setting(key=k, value=v))
        _cache[k] = v
    db.commit()
    return typed()


# ── typed accessors ───────────────────────────────────────────────────────────────
def review_neg_threshold() -> int:
    try:
        return max(0, min(100, int(_cache.get("review_neg_threshold", 30))))
    except (TypeError, ValueError):
        return 30


def default_analysis_mode() -> str:
    return _cache.get("default_analysis_mode", "complete")


def default_with_xai() -> bool:
    return str(_cache.get("default_with_xai", "true")).lower() == "true"


def llm_provider() -> str:
    p = (_cache.get("llm_provider") or "ollama").strip().lower()
    return p if p in ("ollama", "groq", "cerebras", "gemini", "openrouter") else "ollama"


def typed() -> dict:
    """The settings as proper Python types (for the API / frontend)."""
    return {
        "review_neg_threshold": review_neg_threshold(),
        "default_analysis_mode": default_analysis_mode(),
        "default_with_xai": default_with_xai(),
        "llm_provider": llm_provider(),
    }
