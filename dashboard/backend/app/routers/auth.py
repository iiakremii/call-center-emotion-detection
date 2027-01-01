"""Auth routes: form login → JWT, and a /me probe."""
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_current_admin
from ..security import verify_password, create_access_token
from .. import models, schemas

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=schemas.Token)
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.query(models.Admin).filter_by(username=form.username).first()
    if not user or not verify_password(form.password, user.password_hash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Identifiants invalides")
    role = "agent" if user.role == "agent" else "admin"
    name = user.agent.name if (role == "agent" and user.agent) else user.username
    return schemas.Token(access_token=create_access_token(user.id),
                         role=role, name=name, agent_id=user.agent_id)


@router.get("/me", response_model=schemas.AdminOut)
def me(admin: models.Admin = Depends(get_current_admin)):
    return admin
