"""Call detail (saved report + segments), the analyze trigger, audio upload/streaming,
the supervisor feedback verdict, and the PDF report export."""
import random
import re
import subprocess
import time
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ..config import settings
from ..database import get_db
from ..deps import get_current_admin
from ..serializers import call_to_out
from ..pipeline_bridge import jobs
from .. import models, schemas, pdf_report, analytics, audio_dynamics, context_extract, contact_link

_EMOTIONS = ("Negative", "Neutral", "Positive")

router = APIRouter(prefix="/calls", tags=["calls"],
                   dependencies=[Depends(get_current_admin)])

# Converted caller-channel WAVs are cached here so the waveform player loads instantly.
_AUDIO_CACHE = Path(__file__).resolve().parents[2] / "audio_cache"


@router.get("", response_model=list[schemas.CallOut])
def list_all_calls(db: Session = Depends(get_db)):
    """Every call across all agents, newest first — the global 'Historique des appels' list."""
    calls = db.query(models.Call).order_by(models.Call.started_at.desc()).all()
    return [call_to_out(c) for c in calls]


@router.get("/{call_id}", response_model=schemas.CallDetailOut)
def call_detail(call_id: int, db: Session = Depends(get_db)):
    c = db.get(models.Call, call_id)
    if c is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Appel introuvable")
    base = call_to_out(c).model_dump()
    report = schemas.ReportOut.model_validate(c.report) if c.report else None
    segments = [schemas.SegmentOut.model_validate(s) for s in c.segments]
    fb = db.get(models.Feedback, call_id)
    feedback = schemas.FeedbackOut.model_validate(fb) if fb else None
    # Full context dict: the stored LLM context, or the keyword fallback shape inline so the
    # UI always has something to show for an analyzed call.
    context = None
    if c.report:
        context = c.report.context_json or context_extract.fallback_context(c.segments)
    # Linked client, with their few most recent OTHER calls embedded (saves a round-trip).
    contact = None
    if c.contact:
        others = [x for x in c.contact.calls if x.id != c.id]
        others.sort(key=lambda x: (x.started_at is not None, x.started_at), reverse=True)
        contact = {
            "id": c.contact.id, "name": c.contact.name, "phone": c.contact.phone,
            "call_count": len(c.contact.calls),
            "recent_calls": [{
                "id": x.id,
                "started_at": x.started_at.isoformat() if x.started_at else None,
                "topic": ((x.report.context_json or {}).get("topic") if x.report else None),
                "category": ((x.report.context_json or {}).get("category") if x.report else None),
                "dominant_emotion": ((x.report.summary_json or {}).get("dominant_emotion")
                                     if x.report else None),
            } for x in others[:3]],
        }
    return schemas.CallDetailOut(
        **base, report=report, segments=segments, feedback=feedback,
        verdict_factors=analytics.verdict_factors(c.report),
        context=context,
        arousal_valence=analytics.arousal_valence(c.segments) if c.report else None,
        conversation_dynamics=analytics.conversation_dynamics(c.segments) if c.report else None,
        speaker_dynamics=audio_dynamics.cached_stereo_dynamics(c) if c.report else None,
        contact=contact,
        repeat=analytics.repeat_info(db, c),
    )


_UPLOAD_EXTS = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}
_MAX_UPLOAD_MB = 200


@router.post("/upload", response_model=schemas.CallOut, status_code=status.HTTP_201_CREATED)
def upload_call(file: UploadFile = File(...), agent_id: Optional[int] = None,
                db: Session = Depends(get_db)):
    """Create a call from an audio file uploaded from the supervisor's machine. Saved under
    <audio_pool>/uploads/ (kept OUT of the simulator's random pool), assigned to the given
    agent (or a random one, like the simulator), auto-linked to a contact when the filename
    carries an identity. The call arrives as 'new' — analyze it from its page."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in _UPLOAD_EXTS:
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            f"Format non supporté ({ext or 'aucune extension'}) — "
                            f"formats acceptés : {', '.join(sorted(_UPLOAD_EXTS))}")

    if agent_id is not None:
        agent = db.get(models.Agent, agent_id)
        if agent is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Agent introuvable")
    else:
        agents = db.query(models.Agent).all()
        if not agents:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Aucun agent (lancez le seed)")
        agent = random.choice(agents)

    updir = Path(settings.audio_pool_dir) / "uploads"
    updir.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^\w.\-]+", "_", Path(file.filename).stem).strip("_") or "appel"
    dest = updir / f"{stem}{ext}"
    if dest.exists():                       # never overwrite a previous upload
        dest = updir / f"{stem}-{int(time.time())}{ext}"

    size = 0
    with open(dest, "wb") as out:
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > _MAX_UPLOAD_MB * 1024 * 1024:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                    f"Fichier trop volumineux (max {_MAX_UPLOAD_MB} Mo)")
            out.write(chunk)
    if size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Fichier vide")

    call = models.Call(agent_id=agent.id, audio_path=str(dest), status="new")
    db.add(call)
    db.commit()
    db.refresh(call)
    try:
        contact_link.link_call(db, call)    # filename token / calls_metadata.csv, best effort
    except Exception:
        db.rollback()
    return call_to_out(call)


@router.post("/analyze-new", status_code=status.HTTP_202_ACCEPTED)
def analyze_new_calls(with_xai: bool = False, with_report: bool = False,
                      db: Session = Depends(get_db)):
    """Queue every 'new' call for analysis at once. Jobs still run ONE AT A TIME on the single
    GPU worker — this just fills the queue. Defaults to a fast core-only run (no Qwen), since the
    'à examiner' verdict is computed in the core: ideal for bulk triage of a backlog."""
    news = (db.query(models.Call)
              .filter(models.Call.status == "new")
              .order_by(models.Call.started_at.asc())
              .all())
    queued = [c.id for c in news]
    for c in news:
        c.status = "analyzing"
    db.commit()
    for cid in queued:
        jobs.submit(cid, with_xai=with_xai, with_report=with_report)
    return {"queued": len(queued), "call_ids": queued}


@router.post("/{call_id}/analyze", status_code=status.HTTP_202_ACCEPTED)
def analyze_call(call_id: int, with_xai: bool = True, with_report: bool = True,
                 db: Session = Depends(get_db)):
    """Kick off the pipeline for this call in the background (one job at a time).
    Progress streams over WS at /ws/calls/{call_id}; the result is persisted on completion.
    Set with_xai=false&with_report=false for a fast core-only run (skips the slow Qwen stages)."""
    c = db.get(models.Call, call_id)
    if c is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Appel introuvable")
    if c.status == "analyzing":
        raise HTTPException(status.HTTP_409_CONFLICT, "Analyse déjà en cours pour cet appel")
    c.status = "analyzing"
    db.commit()
    jobs.submit(call_id, with_xai=with_xai, with_report=with_report)
    return {"call_id": call_id, "status": "analyzing", "ws": f"/ws/calls/{call_id}"}


@router.post("/context-backfill", status_code=status.HTTP_202_ACCEPTED)
def context_backfill(force: bool = False, db: Session = Depends(get_db)):
    """Queue context extraction (topic/category/summary…) for analyzed calls that don't have it
    yet (force=true → all analyzed calls). Runs on a 1-worker network executor, throttled by the
    LLM pacing (~4.5 s/call on cloud free tiers) — returns immediately."""
    q = (db.query(models.Call.id)
           .join(models.Report, models.Report.call_id == models.Call.id)
           .filter(models.Call.status == "analyzed"))
    if not force:
        q = q.filter(models.Report.context_json.is_(None))
    ids = [row[0] for row in q.all()]
    return {"queued": context_extract.queue_backfill(ids)}


@router.post("/{call_id}/context")
def regenerate_context(call_id: int, db: Session = Depends(get_db)):
    """(Re)generate the conversation context for one analyzed call, synchronously — backs the
    'Régénérer' button on the call page."""
    c = db.get(models.Call, call_id)
    if c is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Appel introuvable")
    if not c.report:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Appel pas encore analysé")
    ctx = context_extract.extract_context(c.segments)
    c.report.context_json = ctx
    db.commit()
    return ctx


class FeedbackIn(BaseModel):
    verdict: str                              # "correct" | "incorrect"
    corrected_emotion: Optional[str] = None   # required-ish when verdict == "incorrect"
    note: Optional[str] = None


@router.post("/{call_id}/feedback")
def set_feedback(call_id: int, body: FeedbackIn, db: Session = Depends(get_db)):
    """Record the supervisor's verdict on this call's analysis (human-in-the-loop ground truth).
    Upserts one row per call. Pass corrected_emotion (Neg/Neu/Pos) when verdict is 'incorrect'."""
    c = db.get(models.Call, call_id)
    if c is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Appel introuvable")
    if body.verdict not in ("correct", "incorrect"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "verdict invalide")
    corrected = body.corrected_emotion if body.verdict == "incorrect" else None
    if corrected is not None and corrected not in _EMOTIONS:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "corrected_emotion invalide")

    row = db.get(models.Feedback, call_id)
    if row is None:
        row = models.Feedback(call_id=call_id)
        db.add(row)
    row.verdict = body.verdict
    row.corrected_emotion = corrected
    row.note = body.note
    db.commit()
    return {"verdict": row.verdict, "corrected_emotion": row.corrected_emotion, "note": row.note}


@router.delete("/{call_id}/feedback", status_code=status.HTTP_204_NO_CONTENT)
def clear_feedback(call_id: int, db: Session = Depends(get_db)):
    """Remove the supervisor's verdict (e.g. clicked by mistake)."""
    row = db.get(models.Feedback, call_id)
    if row:
        db.delete(row)
        db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


class ContactLinkIn(BaseModel):
    contact_id: Optional[int] = None   # link an existing contact…
    name: Optional[str] = None         # …or create one and link in one shot
    phone: Optional[str] = None


@router.post("/{call_id}/contact")
def link_contact(call_id: int, body: ContactLinkIn, db: Session = Depends(get_db)):
    """Link this call to a client — an existing contact (contact_id) or a new one (name/phone)."""
    c = db.get(models.Call, call_id)
    if c is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Appel introuvable")
    if body.contact_id is not None:
        contact = db.get(models.Contact, body.contact_id)
        if contact is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Contact introuvable")
    else:
        name = (body.name or "").strip() or None
        phone = (body.phone or "").strip() or None
        if not name and not phone:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Nom ou téléphone requis")
        contact = None
        if phone:
            contact = db.query(models.Contact).filter(models.Contact.phone == phone).first()
        if contact is None:
            contact = models.Contact(name=name, phone=phone)
            db.add(contact)
            db.flush()
    c.contact_id = contact.id
    db.commit()
    return {"contact_id": contact.id, "name": contact.name, "phone": contact.phone}


@router.delete("/{call_id}/contact", status_code=status.HTTP_204_NO_CONTENT)
def unlink_contact(call_id: int, db: Session = Depends(get_db)):
    c = db.get(models.Call, call_id)
    if c is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Appel introuvable")
    c.contact_id = None
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{call_id}/report.pdf")
def call_report_pdf(call_id: int, db: Session = Depends(get_db)):
    """Render this call's supervisor report as a shareable PDF (French, print-ready)."""
    c = db.get(models.Call, call_id)
    if c is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Appel introuvable")
    if not c.report:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Appel pas encore analysé")
    pdf_bytes = pdf_report.build_call_pdf(c)
    return Response(
        content=pdf_bytes, media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="rapport_appel_{call_id}.pdf"'},
    )


def ensure_caller_wav(call: "models.Call") -> Path:
    """Caller channel as a browser-playable 16 kHz mono WAV, cached by call id. Shared by the
    admin route below and the agent portal (/me/calls/{id}/audio). Raises HTTP 500 on failure."""
    _AUDIO_CACHE.mkdir(exist_ok=True)
    out = _AUDIO_CACHE / f"{call.id}.wav"
    if not out.exists():
        base = ["ffmpeg", "-y", "-i", call.audio_path]
        tail = ["-ar", "16000", "-ac", "1", "-sample_fmt", "s16", str(out)]
        # caller = channel 0; fall back to a plain mono mix for already-mono sources
        r = subprocess.run(base + ["-af", "pan=mono|c0=c0"] + tail, capture_output=True)
        if r.returncode != 0:
            r = subprocess.run(base + tail, capture_output=True)
            if r.returncode != 0:
                raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR,
                                    "Conversion audio échouée (ffmpeg)")
    return out


@router.get("/{call_id}/audio")
def call_audio(call_id: int, db: Session = Depends(get_db)):
    """Stream the CALLER channel as a browser-playable 16 kHz mono WAV (cached).
    Same channel the analysis ran on, so segment timestamps line up with the waveform."""
    c = db.get(models.Call, call_id)
    if c is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Appel introuvable")
    return FileResponse(str(ensure_caller_wav(c)), media_type="audio/wav")
