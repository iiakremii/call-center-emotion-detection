"""The AGENT portal — read-only, scoped strictly to the logged-in agent's own calls.

Transparency without surveillance: an agent sees the same validated signals the supervisor
sees about THEIR calls (emotions, transcript, performance factors), but management artifacts
are stripped: no supervisor feedback verdicts, no client identity/history, no review queue,
and no other agents' data. All routes require an agent-role account (deps.get_current_agent).
"""
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_current_agent
from ..serializers import call_to_out
from .. import models, schemas, agent_performance, analytics
from . import calls as calls_router

router = APIRouter(prefix="/me", tags=["me"])


def _own_call(db, user, call_id: int) -> "models.Call":
    c = db.get(models.Call, call_id)
    if c is None or c.agent_id != user.agent_id:   # 404 (not 403): don't leak that the id exists
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Appel introuvable")
    return c


@router.get("")
def me(user: models.Admin = Depends(get_current_agent)):
    return {"agent_id": user.agent_id,
            "name": user.agent.name if user.agent else user.username,
            "identifier": user.agent.identifier if user.agent else None}


@router.get("/calls", response_model=list[schemas.CallOut])
def my_calls(user: models.Admin = Depends(get_current_agent), db: Session = Depends(get_db)):
    calls = (db.query(models.Call).filter_by(agent_id=user.agent_id)
               .order_by(models.Call.started_at.desc()).all())
    out = []
    for c in calls:
        o = call_to_out(c)
        o.contact_id = None      # client identity is a management artifact — not the agent's
        o.contact_name = None
        out.append(o)
    return out


@router.get("/performance")
def my_performance(user: models.Admin = Depends(get_current_agent),
                   db: Session = Depends(get_db)):
    """Same transparent scorecard the supervisor sees — the agent's own coaching material."""
    calls = db.query(models.Call).filter_by(agent_id=user.agent_id).all()
    card = agent_performance.scorecard(db, calls, compute_audio=True)
    analyzed = [c for c in calls if c.status == "analyzed" and c.report]
    return {
        "agent": {"id": user.agent_id, "name": user.agent.name if user.agent else None},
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


@router.get("/calls/{call_id}", response_model=schemas.CallDetailOut)
def my_call_detail(call_id: int, user: models.Admin = Depends(get_current_agent),
                   db: Session = Depends(get_db)):
    """Full analysis of ONE OWN call, with management fields stripped (feedback verdict,
    client identity, repeat-call history)."""
    _own_call(db, user, call_id)
    detail = calls_router.call_detail(call_id, db)   # reuse the admin serialization
    detail.feedback = None
    detail.contact = None
    detail.contact_id = None
    detail.contact_name = None
    detail.repeat = None
    return detail


@router.get("/calls/{call_id}/audio")
def my_call_audio(call_id: int, user: models.Admin = Depends(get_current_agent),
                  db: Session = Depends(get_db)):
    c = _own_call(db, user, call_id)
    return FileResponse(str(calls_router.ensure_caller_wav(c)), media_type="audio/wav")
