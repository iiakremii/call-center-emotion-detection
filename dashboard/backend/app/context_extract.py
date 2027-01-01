"""LLM extraction of the conversation CONTEXT of a call — topic, category, short French
summary, apparent resolution, and problem tags (used by the client-history repeat-call
matching). Assistive and unvalidated (labelled as such in the UI), like the report/XAI layer.

Robustness stance: the ASR transcript is imperfect (dialectal darija over 8 kHz telephone
audio — roughly half the words come through). Topic/category is a GIST task, so the prompt
constrains the output to a fixed JSON schema and instructs the model to answer
"inconnu"/"Autre" when the text doesn't support a conclusion. Any failure (LLM down, bad
JSON, empty transcript) degrades to the keyword categorizer — extract_context() never raises.

Runs on its own 1-worker executor: network/CPU only, so it must never occupy (or wait behind)
the single GPU pipeline worker.
"""
import datetime
import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor

from .database import SessionLocal
from . import models, analytics
from .pipeline_bridge import push_llm_env

CATEGORIES = list(analytics.THEME_KEYWORDS) + ["Autre"]
RESOLUTIONS = ("résolu", "non résolu", "escalade", "inconnu")

_MAX_TRANSCRIPT_CHARS = 4000
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="context")


def _mmss(seconds) -> str:
    s = int(seconds or 0)
    return f"{s // 60:02d}:{s % 60:02d}"


def build_transcript(segments) -> str:
    lines = []
    for s in segments:
        text = (getattr(s, "text", None) or "").strip()
        if text:
            lines.append(f"[{_mmss(getattr(s, 'start_ts', 0))}] {text}")
    out = "\n".join(lines)
    if len(out) > _MAX_TRANSCRIPT_CHARS:
        out = out[:_MAX_TRANSCRIPT_CHARS].rstrip() + "\n[...]"
    return out


def _prompt(transcript: str) -> str:
    cats = " | ".join(CATEGORIES)
    return f"""Tu es un assistant d'analyse pour un centre d'appel tunisien (français + darija tunisienne).
Voici la transcription automatique IMPARFAITE (beaucoup de mots manquants ou déformés) des propos du CLIENT uniquement, par segments horodatés :

{transcript}

Réponds UNIQUEMENT avec un objet JSON valide, sans aucun texte autour, au format exact :
{{
  "topic": "motif de l'appel en français, 8 mots maximum",
  "category": "UNE valeur exacte parmi : {cats}",
  "summary": "2 à 3 phrases en français : ce que le client voulait et l'issue apparente",
  "resolution": "résolu | non résolu | escalade | inconnu",
  "tags": ["1 à 4 mots-clés courts en minuscules décrivant le problème, ex: \\"facture\\", \\"coupure internet\\""]
}}
Règles : n'invente RIEN qui ne soit pas dans la transcription ; en cas de doute utilise "inconnu" et "Autre" ; tags [] si la transcription est inexploitable."""


def fallback_context(segments) -> dict:
    label = analytics.call_category(segments)["label"]
    return {
        "topic": None,
        "category": label if label in CATEGORIES else "Autre",
        "summary": None,
        "resolution": "inconnu",
        "tags": [],
        "method": "keywords",
        "generated_at": datetime.datetime.utcnow().isoformat() + "Z",
    }


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def _norm_resolution(value) -> str:
    v = _strip_accents(str(value or "").strip().lower())
    for r in RESOLUTIONS:
        if v == _strip_accents(r):
            return r
    return "inconnu"


def _parse(raw: str) -> dict | None:
    """Extract the JSON object from an LLM answer (tolerates ``` fences and chatter)."""
    txt = re.sub(r"```(?:json)?", "", raw).strip()
    start, end = txt.find("{"), txt.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(txt[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def extract_context(segments) -> dict:
    """Never raises. LLM-extracted context, or the keyword fallback on any failure."""
    try:
        transcript = build_transcript(segments)
        if not transcript.strip():
            return fallback_context(segments)
        push_llm_env()
        import llm_provider  # scripts/ dir is on sys.path (pipeline_bridge import side-effect)
        # Generous budget: several free-tier models are REASONING models whose hidden/visible
        # chain-of-thought consumes the output budget before the JSON appears.
        raw = llm_provider.generate(_prompt(transcript), max_tokens=900, temperature=0.0)
        data = _parse(raw) if raw else None
        if data is None:
            return fallback_context(segments)

        topic = (str(data.get("topic") or "").strip() or None)
        if topic:
            topic = topic[:80]
        category = str(data.get("category") or "").strip()
        if category not in CATEGORIES:
            category = fallback_context(segments)["category"]
        summary = (str(data.get("summary") or "").strip() or None)
        if summary:
            summary = summary[:500]
        tags, seen = [], set()
        for t in (data.get("tags") or [])[:5]:
            t = str(t).strip().lower()[:40]
            if t and t not in seen:
                seen.add(t)
                tags.append(t)
        return {
            "topic": topic,
            "category": category,
            "summary": summary,
            "resolution": _norm_resolution(data.get("resolution")),
            "tags": tags,
            "method": f"llm:{llm_provider.active_label()}",
            "generated_at": datetime.datetime.utcnow().isoformat() + "Z",
        }
    except Exception:
        return fallback_context(segments)


# ── persistence helpers (used by the pipeline hook and the backfill endpoint) ─────────
def run_for_call(call_id: int) -> dict | None:
    """Compute and persist context_json for one analyzed call (own DB session — safe on the
    context executor). Returns the context, or None if the call has no report."""
    db = SessionLocal()
    try:
        call = db.get(models.Call, call_id)
        if call is None or call.report is None:
            return None
        ctx = extract_context(call.segments)
        call.report.context_json = ctx
        db.commit()
        return ctx
    finally:
        db.close()


def queue_backfill(call_ids) -> int:
    """Queue context extraction for many calls on the 1-worker executor (throttled by
    llm_provider's pacing, ~4.5 s per cloud call — do NOT block the HTTP request on this)."""
    ids = list(call_ids)
    for cid in ids:
        _executor.submit(run_for_call, cid)
    return len(ids)
