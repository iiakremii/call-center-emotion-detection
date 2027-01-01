"""Shared FastAPI dependencies — JWT guards for the two roles.

  * get_current_user   — any valid account (admin or agent).
  * get_current_admin  — supervisors only; agents get 403. Guards every management router,
                         so adding the agent role required NO changes there.
  * get_current_agent  — agent accounts only; guards the /me portal (scoped to own calls).
"""
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from .database import get_db
from .security import decode_token
from . import models

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/login")


def get_current_user(token: str = Depends(oauth2_scheme),
                     db: Session = Depends(get_db)) -> models.Admin:
    payload = decode_token(token)
    if not payload or "sub" not in payload:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Token invalide ou expiré")
    user = db.get(models.Admin, int(payload["sub"]))
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Compte introuvable")
    return user


def get_current_admin(user: models.Admin = Depends(get_current_user)) -> models.Admin:
    # NULL role = accounts created before roles existed → they are the original admins.
    if user.role == "agent":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Accès réservé au superviseur")
    return user


def get_current_agent(user: models.Admin = Depends(get_current_user)) -> models.Admin:
    if user.role != "agent" or not user.agent_id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Accès réservé aux conseillers")
    return user
