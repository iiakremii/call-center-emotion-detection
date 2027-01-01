"""Export the human-in-the-loop supervisor feedback as CSV — the fresh, in-domain ground
truth for re-evaluating / retraining the emotion model (closes the ML loop)."""
import csv
import io

from fastapi import APIRouter, Depends
from fastapi.responses import Response
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_current_admin
from .. import models

router = APIRouter(prefix="/feedback", tags=["feedback"],
                   dependencies=[Depends(get_current_admin)])


@router.get("/export.csv")
def export_feedback_csv(db: Session = Depends(get_db)):
    rows = (db.query(models.Feedback)
              .order_by(models.Feedback.created_at.desc())
              .all())
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["call_id", "agent", "audio_file", "predicted_dominant",
                "verdict", "corrected_emotion", "note", "created_at"])
    for f in rows:
        call = f.call
        predicted = None
        if call and call.report and call.report.summary_json:
            predicted = call.report.summary_json.get("dominant_emotion")
        audio = (call.audio_path or "").replace("\\", "/").split("/")[-1] if call else ""
        w.writerow([
            f.call_id,
            call.agent.name if call and call.agent else "",
            audio,
            predicted or "",
            f.verdict or "",
            f.corrected_emotion or "",
            (f.note or "").replace("\n", " "),
            f.created_at.isoformat() if f.created_at else "",
        ])
    return Response(
        content=buf.getvalue(), media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="feedback_superviseur.csv"'},
    )
