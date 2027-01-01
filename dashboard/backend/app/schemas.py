"""Pydantic response/request schemas."""
from datetime import datetime
from typing import Optional, Any

from pydantic import BaseModel


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str = "admin"                      # "admin" | "agent" — drives the frontend shell
    name: Optional[str] = None               # display name (agent name / admin username)
    agent_id: Optional[int] = None           # set for agent accounts


class AdminOut(BaseModel):
    id: int
    username: str
    model_config = {"from_attributes": True}


class AgentOut(BaseModel):
    id: int
    name: str
    identifier: Optional[str] = None
    call_count: int = 0
    analyzed_count: int = 0
    score: Optional[int] = None              # heuristic 0–100 composite (None if no data)
    review_rate: Optional[float] = None      # share of analyzed calls flagged "à examiner"
    model_config = {"from_attributes": True}


class CallOut(BaseModel):
    id: int
    agent_id: int
    agent_name: Optional[str] = None
    audio_path: str
    started_at: Optional[datetime] = None
    duration: Optional[float] = None
    status: str
    dominant_emotion: Optional[str] = None   # filled from the report once analyzed
    review_worthy: bool = False              # "à examiner" — computed from the report
    review_reason: Optional[str] = None      # WHY it's flagged (French), None if not flagged
    category: Optional[str] = None           # call context category (LLM or keywords), if any
    contact_id: Optional[int] = None         # linked client, if any
    contact_name: Optional[str] = None
    model_config = {"from_attributes": True}


class SegmentOut(BaseModel):
    idx: int
    start_ts: Optional[float] = None
    end_ts: Optional[float] = None
    text: Optional[str] = None
    emotion: Optional[str] = None
    intensity: Optional[str] = None
    sentiment: Optional[str] = None
    sentiment_conf: Optional[float] = None
    complaint_score: Optional[float] = None
    prosody_json: Optional[Any] = None
    fine_emotion: Optional[str] = None
    fine_method: Optional[str] = None
    xai_justification: Optional[str] = None
    model_config = {"from_attributes": True}


class ReportOut(BaseModel):
    summary_fr: Optional[str] = None
    narrative_fr: Optional[str] = None
    summary_json: Optional[Any] = None
    complaint_json: Optional[Any] = None
    models_json: Optional[Any] = None
    context_json: Optional[Any] = None       # LLM call context (assistive, unvalidated)
    model_config = {"from_attributes": True}


class FeedbackOut(BaseModel):
    verdict: str                              # "correct" | "incorrect"
    corrected_emotion: Optional[str] = None
    note: Optional[str] = None
    model_config = {"from_attributes": True}


class CallDetailOut(CallOut):
    report: Optional[ReportOut] = None
    segments: list[SegmentOut] = []
    feedback: Optional[FeedbackOut] = None    # supervisor's human-in-the-loop verdict, if any
    verdict_factors: list[Any] = []           # measured signals behind the "à examiner" verdict
    context: Optional[Any] = None             # call context: topic/category/summary/resolution/tags
    arousal_valence: Optional[Any] = None     # dimensional emotion: per-segment + mean A/V points
    conversation_dynamics: Optional[Any] = None  # talk/silence ratio + speaking pace (caller window)
    speaker_dynamics: Optional[Any] = None    # two-channel talk-share / overtalk / agent latency
    contact: Optional[Any] = None             # linked client {id,name,phone,recent_calls}, if any
    repeat: Optional[Any] = None              # repeat-call info (same problem within 14 days)
