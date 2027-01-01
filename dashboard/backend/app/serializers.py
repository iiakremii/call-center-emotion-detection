"""Small helpers to turn ORM rows into response schemas."""
from . import models, schemas, analytics


def call_to_out(c: "models.Call") -> schemas.CallOut:
    dominant = None
    if c.report and c.report.summary_json:
        dominant = c.report.summary_json.get("dominant_emotion")
    category = None
    if c.report and c.report.context_json:
        category = c.report.context_json.get("category")
    return schemas.CallOut(
        id=c.id, agent_id=c.agent_id, agent_name=(c.agent.name if c.agent else None),
        audio_path=c.audio_path, started_at=c.started_at, duration=c.duration,
        status=c.status, dominant_emotion=dominant,
        review_worthy=analytics.is_review(c.report),
        review_reason=analytics.review_reason(c.report),
        category=category,
        contact_id=c.contact_id,
        contact_name=(c.contact.name or c.contact.phone) if c.contact else None,
    )
