"""SQLAlchemy models — the dashboard schema (admins, agents, calls, reports, segments)."""
import datetime

from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Text, Boolean
from sqlalchemy.orm import relationship

from .database import Base, JSONVariant


def _utcnow():
    return datetime.datetime.utcnow()


class Admin(Base):
    """User account. Historically supervisor-only (hence the table name); now also carries
    AGENT accounts: role='agent' + agent_id → a read-only portal scoped to that agent's own
    calls and performance (Mes appels / Ma performance). Admin accounts see everything."""
    __tablename__ = "admins"
    id = Column(Integer, primary_key=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(16), default="admin")       # "admin" | "agent"
    agent_id = Column(Integer, ForeignKey("agents.id", ondelete="CASCADE"), nullable=True)
    created_at = Column(DateTime, default=_utcnow)

    agent = relationship("Agent")


class Agent(Base):
    __tablename__ = "agents"
    id = Column(Integer, primary_key=True)
    name = Column(String(120), nullable=False)
    identifier = Column(String(64), unique=True)          # phone extension / agent code
    created_at = Column(DateTime, default=_utcnow)

    calls = relationship("Call", back_populates="agent",
                         cascade="all, delete-orphan", order_by="Call.started_at")


class Contact(Base):
    """A client/customer. Calls are linked to a contact either manually (supervisor, from the
    call page) or automatically (phone parsed from the filename / calls_metadata.csv sidecar).
    Both name and phone are nullable — real deployments have caller-ID, the demo may not."""
    __tablename__ = "contacts"
    id = Column(Integer, primary_key=True)
    name = Column(String(120))
    phone = Column(String(32), unique=True)
    note = Column(Text)
    created_at = Column(DateTime, default=_utcnow)

    calls = relationship("Call", back_populates="contact", order_by="Call.started_at")


class Call(Base):
    __tablename__ = "calls"
    id = Column(Integer, primary_key=True)
    agent_id = Column(Integer, ForeignKey("agents.id", ondelete="CASCADE"),
                      nullable=False, index=True)
    contact_id = Column(Integer, ForeignKey("contacts.id", ondelete="SET NULL"),
                        nullable=True, index=True)
    audio_path = Column(String(500), nullable=False)
    started_at = Column(DateTime, default=_utcnow)
    duration = Column(Float)                               # seconds (set after analysis)
    status = Column(String(20), default="new")            # new | analyzing | analyzed | error

    agent = relationship("Agent", back_populates="calls")
    contact = relationship("Contact", back_populates="calls")
    report = relationship("Report", back_populates="call", uselist=False,
                          cascade="all, delete-orphan")
    segments = relationship("Segment", back_populates="call",
                            cascade="all, delete-orphan", order_by="Segment.idx")


class Report(Base):
    __tablename__ = "reports"
    id = Column(Integer, primary_key=True)
    call_id = Column(Integer, ForeignKey("calls.id", ondelete="CASCADE"),
                     unique=True, nullable=False)
    summary_fr = Column(Text)            # Qwen French supervisor report (experimental)
    narrative_fr = Column(Text)          # Qwen emotion narrative (experimental)
    summary_json = Column(JSONVariant)   # emotion_counts, dominant_emotion, stress_arc…
    complaint_json = Column(JSONVariant) # aggregated complaint info
    models_json = Column(JSONVariant)    # which ASR/NLI/fusion models were used
    context_json = Column(JSONVariant)   # LLM call context: topic/category/summary/resolution/tags
    created_at = Column(DateTime, default=_utcnow)

    call = relationship("Call", back_populates="report")


class Setting(Base):
    """Editable key/value app settings (see app_settings.py). Auto-created on startup."""
    __tablename__ = "settings"
    key = Column(String(64), primary_key=True)
    value = Column(String(255))


class Feedback(Base):
    """Human-in-the-loop verdict from the supervisor on one call's analysis.

    Closes the ML loop: the supervisor confirms or corrects the model's verdict, giving us
    fresh, in-domain ground truth that can be exported and fed back into training.
    One row per call (call_id is the primary key)."""
    __tablename__ = "call_feedback"
    call_id = Column(Integer, ForeignKey("calls.id", ondelete="CASCADE"), primary_key=True)
    verdict = Column(String(12))               # "correct" | "incorrect"
    corrected_emotion = Column(String(20))     # Negative/Neutral/Positive — set when incorrect
    note = Column(Text)                         # optional free-text supervisor note
    created_at = Column(DateTime, default=_utcnow)

    call = relationship("Call", backref="feedback")


class Notification(Base):
    """A flag raised when a freshly analyzed call comes back 'à examiner'. Polled by the
    top-bar bell so a supervisor doesn't have to hunt for newly-flagged calls."""
    __tablename__ = "notifications"
    id = Column(Integer, primary_key=True)
    call_id = Column(Integer, ForeignKey("calls.id", ondelete="CASCADE"), index=True)
    agent_name = Column(String(120))
    dominant_emotion = Column(String(20))
    created_at = Column(DateTime, default=_utcnow)
    read = Column(Boolean, default=False)


class Segment(Base):
    __tablename__ = "segments"
    id = Column(Integer, primary_key=True)
    call_id = Column(Integer, ForeignKey("calls.id", ondelete="CASCADE"),
                     nullable=False, index=True)
    idx = Column(Integer, nullable=False)         # 1-based window index within the call
    start_ts = Column(Float)
    end_ts = Column(Float)
    text = Column(Text)                           # ASR transcript
    emotion = Column(String(20))                  # coarse_emotion (Neg/Neu/Pos) — VALIDATED
    intensity = Column(String(20))
    sentiment = Column(String(20))                # TuniBERT label
    sentiment_conf = Column(Float)
    complaint_score = Column(Float)               # NLI
    prosody_json = Column(JSONVariant)            # pitch/energy/jitter/speaking_rate/stress
    fine_emotion = Column(String(40))             # Qwen XAI fine emotion — EXPERIMENTAL
    fine_method = Column(String(20))              # qwen | rule_based | …
    xai_justification = Column(Text)              # Qwen per-segment reasoning — EXPERIMENTAL

    call = relationship("Call", back_populates="segments")
