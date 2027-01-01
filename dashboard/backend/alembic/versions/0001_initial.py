"""initial schema: admins, agents, calls, reports, segments

Revision ID: 0001
Revises:
Create Date: 2026-06-17
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

# JSONB on Postgres, JSON elsewhere — mirrors app.database.JSONVariant.
JSONV = sa.JSON().with_variant(JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "admins",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("username", sa.String(64), nullable=False),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("created_at", sa.DateTime()),
    )
    op.create_index("ix_admins_username", "admins", ["username"], unique=True)

    op.create_table(
        "agents",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("identifier", sa.String(64), unique=True),
        sa.Column("created_at", sa.DateTime()),
    )

    op.create_table(
        "calls",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("agent_id", sa.Integer(),
                  sa.ForeignKey("agents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("audio_path", sa.String(500), nullable=False),
        sa.Column("started_at", sa.DateTime()),
        sa.Column("duration", sa.Float()),
        sa.Column("status", sa.String(20)),
    )
    op.create_index("ix_calls_agent_id", "calls", ["agent_id"])

    op.create_table(
        "reports",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("call_id", sa.Integer(),
                  sa.ForeignKey("calls.id", ondelete="CASCADE"), nullable=False, unique=True),
        sa.Column("summary_fr", sa.Text()),
        sa.Column("narrative_fr", sa.Text()),
        sa.Column("summary_json", JSONV),
        sa.Column("complaint_json", JSONV),
        sa.Column("models_json", JSONV),
        sa.Column("created_at", sa.DateTime()),
    )

    op.create_table(
        "segments",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("call_id", sa.Integer(),
                  sa.ForeignKey("calls.id", ondelete="CASCADE"), nullable=False),
        sa.Column("idx", sa.Integer(), nullable=False),
        sa.Column("start_ts", sa.Float()),
        sa.Column("end_ts", sa.Float()),
        sa.Column("text", sa.Text()),
        sa.Column("emotion", sa.String(20)),
        sa.Column("intensity", sa.String(20)),
        sa.Column("sentiment", sa.String(20)),
        sa.Column("sentiment_conf", sa.Float()),
        sa.Column("complaint_score", sa.Float()),
        sa.Column("prosody_json", JSONV),
        sa.Column("fine_emotion", sa.String(40)),
        sa.Column("fine_method", sa.String(20)),
        sa.Column("xai_justification", sa.Text()),
    )
    op.create_index("ix_segments_call_id", "segments", ["call_id"])


def downgrade() -> None:
    op.drop_index("ix_segments_call_id", table_name="segments")
    op.drop_table("segments")
    op.drop_table("reports")
    op.drop_index("ix_calls_agent_id", table_name="calls")
    op.drop_table("calls")
    op.drop_table("agents")
    op.drop_index("ix_admins_username", table_name="admins")
    op.drop_table("admins")
