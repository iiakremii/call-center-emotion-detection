"""The supervisor review queue — every analyzed call currently flagged 'à examiner',
ranked worst-first by severity. The supervisor's daily worklist."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_current_admin
from .. import models, analytics

router = APIRouter(prefix="/queue", tags=["queue"],
                   dependencies=[Depends(get_current_admin)])


@router.get("")
def review_queue(db: Session = Depends(get_db)):
    calls = (db.query(models.Call)
               .filter(models.Call.status == "analyzed")
               .all())
    feedback = {f.call_id: f for f in db.query(models.Feedback).all()}

    items = []
    for c in calls:
        if not c.report or not analytics.is_review(c.report):
            continue
        counts = analytics._counts(c.report)
        fb = feedback.get(c.id)
        # A client calling back about the same problem escalates the call's priority.
        rep = analytics.repeat_info(db, c)
        severity = analytics.call_severity(c.report) + (0.25 if rep else 0.0)
        reason = analytics.review_reason(c.report)
        if rep:
            reason = f"{reason} · appel récurrent"
        items.append({
            "id": c.id,
            "agent_id": c.agent_id,
            "agent_name": c.agent.name if c.agent else None,
            "started_at": c.started_at.isoformat() if c.started_at else None,
            "duration": c.duration,
            "dominant_emotion": (c.report.summary_json or {}).get("dominant_emotion"),
            "neg_pct": round(100 * analytics.neg_pct(counts)),
            "is_complaint": bool((c.report.complaint_json or {}).get("is_complaint")),
            "critical": len(analytics.critical_moments(c.segments)),
            "severity": round(severity, 3),
            "reason": reason,
            "repeat": bool(rep),
            "feedback": fb.verdict if fb else None,
        })

    items.sort(key=lambda x: -x["severity"])
    unresolved = sum(1 for i in items if i["feedback"] is None)
    return {"count": len(items), "unresolved": unresolved, "items": items}
