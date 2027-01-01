"""SQLAlchemy engine/session + a portable JSON column type.

JSONVariant renders as JSONB on PostgreSQL (submission) and plain JSON on SQLite
(local dev), so the same models run on both."""
from sqlalchemy import create_engine, JSON
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy.dialects.postgresql import JSONB

from .config import settings

_is_sqlite = settings.database_url.startswith("sqlite")
engine = create_engine(
    settings.database_url,
    # timeout=30: SQLite allows ONE writer at a time; the pipeline worker, the context
    # executor, and API requests all write from their own threads, so give the busy-wait
    # enough room instead of failing with "database is locked" after the 5s default.
    connect_args={"check_same_thread": False, "timeout": 30} if _is_sqlite else {},
    future=True,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
Base = declarative_base()

# JSONB on Postgres, JSON elsewhere.
JSONVariant = JSON().with_variant(JSONB(), "postgresql")


def get_db():
    """FastAPI dependency: a request-scoped DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
