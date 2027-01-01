"""Idempotent seed: a default admin, a fixed set of agents, and the demo call pool.

Run:  python -m app.seed     (from dashboard/backend, with the venv active)
"""
import glob
import os
import random

from .config import settings
from .database import Base, SessionLocal, engine
from . import models
from .security import hash_password

AGENT_NAMES = [f"Demo Agent {i}" for i in range(1, 6)]

AUDIO_EXTS = ("*.wav", "*.mp3", "*.ogg", "*.flac")


def _audio_files() -> list[str]:
    pool = settings.audio_pool_dir
    files: list[str] = []
    for ext in AUDIO_EXTS:
        files.extend(glob.glob(os.path.join(pool, ext)))
    # skip the "(1)" duplicate files that exist in the dataset
    return sorted(f for f in files if "(" not in os.path.basename(f))


def seed():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        # 1) default admin
        if not db.query(models.Admin).filter_by(username=settings.admin_username).first():
            db.add(models.Admin(username=settings.admin_username,
                                password_hash=hash_password(settings.admin_password)))
            print(f"  + admin '{settings.admin_username}'")

        # 2) agents
        agents = db.query(models.Agent).all()
        if not agents:
            agents = [models.Agent(name=n, identifier=f"EXT-{1001 + i}")
                      for i, n in enumerate(AGENT_NAMES)]
            db.add_all(agents)
            db.flush()
            print(f"  + {len(agents)} agents")

        # 3) calls from the audio pool, randomly assigned to agents
        if not db.query(models.Call).first():
            files = _audio_files()
            if not files:
                print(f"  ! no audio found in {settings.audio_pool_dir} — no calls seeded")
            rng = random.Random(42)  # deterministic assignment for a reproducible demo
            for f in files:
                ag = rng.choice(agents)
                db.add(models.Call(agent_id=ag.id, audio_path=f, status="new"))
            print(f"  + {len(files)} calls")

        db.commit()
        print("Seed complete.")
    finally:
        db.close()


if __name__ == "__main__":
    seed()
