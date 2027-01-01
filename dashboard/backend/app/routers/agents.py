"""Agent listing + per-agent call history + the objective performance scorecard."""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_current_admin
from ..serializers import call_to_out
from .. import models, schemas, analytics, agent_performance

router = APIRouter(prefix="/agents", tags=["agents"],
                   dependencies=[Depends(get_current_admin)])


def _calls_by_agent(db) -> dict[int, list]:
    """All calls grouped by agent in ONE query (avoids N+1 scorecard loops)."""
    grouped: dict[int, list] = {}
    for c in db.query(models.Call).all():
        grouped.setdefault(c.agent_id, []).append(c)
    return grouped


@router.get("", response_model=list[schemas.AgentOut])
def list_agents(db: Session = Depends(get_db)):
    grouped = _calls_by_agent(db)
    out = []
    for a in db.query(models.Agent).order_by(models.Agent.name).all():
        calls = grouped.get(a.id, [])
        card = agent_performance.scorecard(db, calls, compute_audio=False)
        analyzed = [c for c in calls if c.status == "analyzed" and c.report]
        review_rate = (sum(1 for c in analyzed if analytics.is_review(c.report)) / len(analyzed)
                       if analyzed else None)
        out.append(schemas.AgentOut(
            id=a.id, name=a.name, identifier=a.identifier,
            call_count=len(calls), analyzed_count=card["analyzed"],
            score=card["score"],
            review_rate=round(review_rate, 3) if review_rate is not None else None,
        ))
    return out


@router.get("/{agent_id}/performance")
def agent_performance_detail(agent_id: int, db: Session = Depends(get_db)):
    """Full scorecard for one agent: composite score, per-factor breakdown, and the trend.
    compute_audio=True here — decoding a few uncached stereo files once is acceptable on the
    profile page (results are then disk-cached forever)."""
    a = db.get(models.Agent, agent_id)
    if a is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Agent introuvable")
    calls = (db.query(models.Call).filter_by(agent_id=agent_id).all())
    card = agent_performance.scorecard(db, calls, compute_audio=True)
    analyzed = [c for c in calls if c.status == "analyzed" and c.report]
    return {
        "agent": {"id": a.id, "name": a.name, "identifier": a.identifier},
        "score": card["score"],
        "confidence": card["confidence"],
        "factors": card["factors"],
        "trend": agent_performance.trend(db, calls),
        "totals": {
            "calls": len(calls),
            "analyzed": card["analyzed"],
            "review": sum(1 for c in analyzed if analytics.is_review(c.report)),
            "complaints": sum(1 for c in analyzed
                              if (c.report.complaint_json or {}).get("is_complaint")),
        },
    }


@router.get("/{agent_id}/calls", response_model=list[schemas.CallOut])
def agent_calls(agent_id: int, db: Session = Depends(get_db)):
    if db.get(models.Agent, agent_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Agent introuvable")
    calls = (db.query(models.Call).filter_by(agent_id=agent_id)
               .order_by(models.Call.started_at.desc()).all())
    return [call_to_out(c) for c in calls]
