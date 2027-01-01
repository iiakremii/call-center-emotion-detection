"""Simulated telephony (simple version): drop a new 'incoming' call into a random agent's
queue. No real telephony. The full timed auto-feed with speed control can be layered on later."""
import glob
import os
import random

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from ..config import settings
from ..database import get_db
from ..deps import get_current_admin
from ..serializers import call_to_out
from .. import models, schemas, contact_link

router = APIRouter(prefix="/simulation", tags=["simulation"],
                   dependencies=[Depends(get_current_admin)])

_AUDIO_EXTS = ("*.wav", "*.mp3", "*.ogg", "*.flac")


def _audio_pool() -> list[str]:
    files: list[str] = []
    for ext in _AUDIO_EXTS:
        files.extend(glob.glob(os.path.join(settings.audio_pool_dir, ext)))
    return sorted(f for f in files if "(" not in os.path.basename(f))


@router.post("/incoming", response_model=schemas.CallOut, status_code=status.HTTP_201_CREATED)
def simulate_incoming(db: Session = Depends(get_db)):
    pool = _audio_pool()
    if not pool:
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            f"Aucun audio dans {settings.audio_pool_dir}")
    agents = db.query(models.Agent).all()
    if not agents:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Aucun agent (lancez le seed)")

    call = models.Call(agent_id=random.choice(agents).id,
                       audio_path=random.choice(pool), status="new")
    db.add(call)
    db.commit()
    db.refresh(call)
    # Best-effort caller identification (filename token / calls_metadata.csv sidecar).
    try:
        contact_link.link_call(db, call)
    except Exception:
        db.rollback()
    return call_to_out(call)
