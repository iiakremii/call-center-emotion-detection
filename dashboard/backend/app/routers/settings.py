"""Read/update the editable app settings shown on the Paramètres page."""
from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_current_admin
from .. import app_settings

router = APIRouter(prefix="/settings", tags=["settings"],
                   dependencies=[Depends(get_current_admin)])


class SettingsIn(BaseModel):
    review_neg_threshold: Optional[int] = None       # 0–100
    default_analysis_mode: Optional[str] = None       # "complete" | "fast"
    default_with_xai: Optional[bool] = None
    llm_provider: Optional[str] = None                # "ollama" | "gemini" | "openrouter"


@router.get("")
def get_settings():
    return app_settings.typed()


@router.put("")
def put_settings(body: SettingsIn, db: Session = Depends(get_db)):
    changes = {k: v for k, v in body.model_dump().items() if v is not None}
    return app_settings.update(db, changes)
