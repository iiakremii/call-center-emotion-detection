"""Client (contact) directory + per-client call history.

The supervisor's "this client called Tuesday about the modem, then again Thursday" view:
contacts are created manually (or auto-linked from filename/CSV — contact_link.py), each
contact has a timeline of calls enriched with the F1 context (topic/category/resolution)
and repeat-call detection."""
import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_current_admin
from .. import models, analytics, contact_link

router = APIRouter(prefix="/contacts", tags=["contacts"],
                   dependencies=[Depends(get_current_admin)])


class ContactIn(BaseModel):
    name: Optional[str] = None
    phone: Optional[str] = None
    note: Optional[str] = None


def _contact_row(c: "models.Contact", call_count: int, last_call_at) -> dict:
    return {
        "id": c.id, "name": c.name, "phone": c.phone, "note": c.note,
        "created_at": c.created_at.isoformat() if c.created_at else None,
        "call_count": call_count,
        "last_call_at": last_call_at.isoformat() if last_call_at else None,
    }


def _timeline_item(db, c: "models.Call") -> dict:
    ctx = (c.report.context_json or {}) if c.report else {}
    return {
        "id": c.id,
        "started_at": c.started_at.isoformat() if c.started_at else None,
        "duration": c.duration,
        "status": c.status,
        "agent_name": c.agent.name if c.agent else None,
        "dominant_emotion": (c.report.summary_json or {}).get("dominant_emotion") if c.report else None,
        "review_worthy": analytics.is_review(c.report),
        "topic": ctx.get("topic"),
        "category": ctx.get("category"),
        "resolution": ctx.get("resolution"),
        "repeat": analytics.repeat_info(db, c),
    }


@router.get("")
def list_contacts(q: str = "", db: Session = Depends(get_db)):
    """Searchable client directory, most recently active first."""
    stats = dict()
    rows = (db.query(models.Call.contact_id,
                     func.count(models.Call.id),
                     func.max(models.Call.started_at))
              .filter(models.Call.contact_id.isnot(None))
              .group_by(models.Call.contact_id)
              .all())
    for cid, n, last in rows:
        stats[cid] = (n, last)

    query = db.query(models.Contact)
    needle = q.strip()
    if needle:
        like = f"%{needle}%"
        query = query.filter((models.Contact.name.ilike(like)) |
                             (models.Contact.phone.ilike(like)))
    contacts = query.all()
    out = [_contact_row(c, *(stats.get(c.id) or (0, None))) for c in contacts]
    out.sort(key=lambda r: (r["last_call_at"] or "", r["id"]), reverse=True)
    return out


@router.post("", status_code=status.HTTP_201_CREATED)
def create_contact(body: ContactIn, db: Session = Depends(get_db)):
    name = (body.name or "").strip() or None
    phone = (body.phone or "").strip() or None
    if not name and not phone:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Nom ou téléphone requis")
    if phone and db.query(models.Contact).filter(models.Contact.phone == phone).first():
        raise HTTPException(status.HTTP_409_CONFLICT, "Un contact avec ce téléphone existe déjà")
    c = models.Contact(name=name, phone=phone, note=(body.note or "").strip() or None)
    db.add(c)
    db.commit()
    db.refresh(c)
    return _contact_row(c, 0, None)


@router.post("/auto-link")
def auto_link(db: Session = Depends(get_db)):
    """Try to auto-link every unlinked call from its filename token / calls_metadata.csv."""
    unlinked = db.query(models.Call).filter(models.Call.contact_id.is_(None)).all()
    before = {c.id for c in db.query(models.Contact).all()}
    linked = 0
    for call in unlinked:
        if contact_link.link_call(db, call):
            linked += 1
    created = db.query(models.Contact).count() - len(before)
    return {"linked": linked, "created_contacts": created}


@router.get("/{contact_id}")
def contact_detail(contact_id: int, db: Session = Depends(get_db)):
    c = db.get(models.Contact, contact_id)
    if c is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Contact introuvable")
    calls = sorted(c.calls, key=lambda x: x.started_at or datetime.datetime.min, reverse=True)
    return {
        "contact": _contact_row(c, len(calls), calls[0].started_at if calls else None),
        "calls": [_timeline_item(db, call) for call in calls],
    }


@router.put("/{contact_id}")
def update_contact(contact_id: int, body: ContactIn, db: Session = Depends(get_db)):
    c = db.get(models.Contact, contact_id)
    if c is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Contact introuvable")
    phone = (body.phone or "").strip() or None
    if phone and phone != c.phone and \
            db.query(models.Contact).filter(models.Contact.phone == phone).first():
        raise HTTPException(status.HTTP_409_CONFLICT, "Un contact avec ce téléphone existe déjà")
    c.name = (body.name or "").strip() or None
    c.phone = phone
    c.note = (body.note or "").strip() or None
    if not c.name and not c.phone:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Nom ou téléphone requis")
    db.commit()
    return _contact_row(c, len(c.calls), max((x.started_at for x in c.calls if x.started_at),
                                             default=None))
