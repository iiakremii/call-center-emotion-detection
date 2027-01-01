"""Flag notifications — newly analyzed calls that came back 'à examiner'. Polled by the
top-bar bell. Rows are created in pipeline_bridge.persist_result when a review-worthy call finishes."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_current_admin
from .. import models

router = APIRouter(prefix="/notifications", tags=["notifications"],
                   dependencies=[Depends(get_current_admin)])


@router.get("")
def list_notifications(db: Session = Depends(get_db)):
    rows = (db.query(models.Notification)
              .order_by(models.Notification.created_at.desc())
              .limit(20).all())
    unread = db.query(models.Notification).filter_by(read=False).count()
    return {
        "unread": unread,
        "items": [{
            "id": n.id,
            "call_id": n.call_id,
            "agent_name": n.agent_name,
            "dominant_emotion": n.dominant_emotion,
            "created_at": n.created_at.isoformat() if n.created_at else None,
            "read": bool(n.read),
        } for n in rows],
    }


@router.post("/read")
def mark_all_read(db: Session = Depends(get_db)):
    db.query(models.Notification).filter_by(read=False).update({"read": True})
    db.commit()
    return {"ok": True}
