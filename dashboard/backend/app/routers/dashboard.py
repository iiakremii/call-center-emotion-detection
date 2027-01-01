"""Supervisor home KPIs + the Analyses page aggregations — every number is computed from real
DB rows (no mock data). The coarse 3-class model (Negative/Neutral/Positive) is all we have, so
distributions/trends use those three classes only — honest to what the pipeline produces.
"""
import datetime
import json
from pathlib import Path

from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..config import settings
from ..database import get_db
from ..deps import get_current_admin
from ..serializers import call_to_out
from .. import models, analytics
from ..analytics import _CLASSES, _counts, neg_pct

router = APIRouter(prefix="/dashboard", tags=["dashboard"],
                   dependencies=[Depends(get_current_admin)])


@router.get("/stats")
def stats(db: Session = Depends(get_db)):
    calls = db.query(models.Call).all()
    analyzed = [c for c in calls if c.status == "analyzed" and c.report]
    n_agents = db.query(func.count(models.Agent.id)).scalar() or 0

    dist = {k: 0 for k in _CLASSES}
    for c in analyzed:
        counts = _counts(c.report)
        for k in _CLASSES:
            dist[k] += int(counts.get(k, 0))

    review = sum(1 for c in analyzed if analytics.is_review(c.report))

    timeline = []
    for c in sorted(analyzed, key=lambda c: c.started_at or datetime.datetime.min):
        counts = _counts(c.report)
        if not sum(counts.get(k, 0) for k in _CLASSES):
            continue
        timeline.append({
            "call_id": c.id,
            "started_at": c.started_at.isoformat() if c.started_at else None,
            "neg_pct": round(100 * neg_pct(counts)),
            "pos_pct": round(100 * (counts.get("Positive", 0)
                                    / sum(counts.get(k, 0) for k in _CLASSES))),
        })

    recent = sorted(calls, key=lambda c: c.started_at or datetime.datetime.min, reverse=True)[:6]

    return {
        "totals": {
            "calls": len(calls),
            "analyzed": len(analyzed),
            "review_worthy": review,
            "agents": n_agents,
        },
        "emotion_distribution": dist,
        "mood_timeline": timeline,
        "recent_calls": [call_to_out(c).model_dump() for c in recent],
    }


@router.get("/analytics")
def analytics_view(db: Session = Depends(get_db)):
    """Aggregations for the Analyses page: emotion trend by day, per-agent breakdown,
    complaint rate, and approximate keyword themes."""
    return analytics.compute_analytics(db)


@router.get("/explainability")
def explainability():
    """Faithful, metric-based explainability of the PIPELINE (feature importance by family,
    cumulative ablation, confusion). Precomputed by `python scripts/explain_model.py`."""
    p = Path(settings.project_root) / "outputs" / "explainability.json"
    if not p.exists():
        return {"available": False}
    try:
        return {"available": True, **json.loads(p.read_text(encoding="utf-8"))}
    except Exception:
        return {"available": False}
