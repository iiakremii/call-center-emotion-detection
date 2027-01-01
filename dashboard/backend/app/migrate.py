"""Tiny idempotent schema migrations for the dev SQLite database.

`Base.metadata.create_all` (main.py startup) creates NEW tables but never adds columns to
EXISTING ones. There is no Alembic in this project, so the few columns added after the first
release are handled here: check `PRAGMA table_info`, `ALTER TABLE … ADD COLUMN` only if
missing. Safe to run on every startup. On PostgreSQL (submission), manage schema with a real
migration instead.
"""
from sqlalchemy import text

# (table, column, SQL type/constraint) — append new entries here, never remove.
_COLUMNS = [
    ("reports", "context_json", "JSON"),
    ("calls", "contact_id", "INTEGER REFERENCES contacts(id)"),
    ("admins", "role", "TEXT DEFAULT 'admin'"),
    ("admins", "agent_id", "INTEGER REFERENCES agents(id)"),
]


def run_sqlite_migrations(engine):
    if engine.dialect.name != "sqlite":
        return
    with engine.begin() as conn:
        for table, column, ddl in _COLUMNS:
            rows = conn.execute(text(f"PRAGMA table_info({table})")).fetchall()
            if not rows:                       # table doesn't exist yet → create_all handles it
                continue
            if any(r[1] == column for r in rows):
                continue
            conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"))
            print(f"[migrate] {table}.{column} added")
