"""FastAPI application entry point."""
import asyncio

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .database import Base, engine, SessionLocal
from . import models  # noqa: F401  (register models on Base before create_all)
from . import app_settings
from .migrate import run_sqlite_migrations
from .pipeline_bridge import hub
from .routers import (auth, agents, calls, contacts, me, simulation, ws, dashboard,
                      settings as settings_router, queue, feedback, notifications)

app = FastAPI(title="Supervisor Emotion Dashboard API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def on_startup():
    # Dev convenience so the app runs out of the box. For submission, manage schema with
    # Alembic instead (`alembic upgrade head`).
    Base.metadata.create_all(bind=engine)
    # create_all never ALTERs existing tables — add post-release columns (context_json,
    # contact_id) to an existing dev database here.
    run_sqlite_migrations(engine)
    # Give the progress hub the running loop so worker threads can push to WebSockets.
    hub.set_loop(asyncio.get_running_loop())
    db = SessionLocal()
    try:
        # No analysis job survives a restart, so any call left "analyzing" is stale → reset to "new".
        db.query(models.Call).filter(models.Call.status == "analyzing").update({"status": "new"})
        db.commit()
        # Load editable settings into the in-memory cache.
        app_settings.load(db)
        _provision_agent_accounts(db)
    finally:
        db.close()


def _provision_agent_accounts(db):
    """Ensure every agent has a portal account (username = their identifier, or agent<id>;
    default password 'agent123' — demo convenience, change for production). Idempotent."""
    from .security import hash_password
    have = {u.agent_id for u in db.query(models.Admin).filter(models.Admin.role == "agent")}
    taken = {u.username for u in db.query(models.Admin).all()}
    created = []
    for agent in db.query(models.Agent).all():
        if agent.id in have:
            continue
        username = (agent.identifier or "").strip() or f"agent{agent.id}"
        if username in taken:
            username = f"agent{agent.id}"
        if username in taken:
            continue
        db.add(models.Admin(username=username, password_hash=hash_password("agent123"),
                            role="agent", agent_id=agent.id))
        taken.add(username)
        created.append(f"{agent.name} -> {username}")
    if created:
        db.commit()
        # ASCII-safe: the Windows console is cp1252 and a fancy char here kills startup.
        msg = f"[auth] comptes conseillers crees (mdp par defaut 'agent123'): {', '.join(created)}"
        print(msg.encode("ascii", "replace").decode())


@app.get("/health", tags=["meta"])
def health():
    return {"status": "ok"}


app.include_router(auth.router)
app.include_router(dashboard.router)
app.include_router(settings_router.router)
app.include_router(agents.router)
app.include_router(calls.router)
app.include_router(contacts.router)
app.include_router(me.router)
app.include_router(queue.router)
app.include_router(feedback.router)
app.include_router(notifications.router)
app.include_router(simulation.router)
app.include_router(ws.router)
