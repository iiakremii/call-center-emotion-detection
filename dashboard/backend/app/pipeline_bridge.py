"""Bridge between the web layer and the (blocking, GPU-bound) ML pipeline.

  * JobManager  — a single-worker ThreadPoolExecutor so analyses run ONE AT A TIME
                  (4 GB VRAM; never two pipelines concurrently). Non-blocking submit.
  * ProgressHub — fan-out of pipeline ProgressEvents to the WebSocket clients watching
                  a given call. publish() is thread-safe (called from the worker thread).

The pipeline itself lives in scripts/pipeline_runner.py and is imported lazily (it pulls
torch) on the first analysis, so the API starts up fast.
"""
import os
import sys
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from .config import settings
from .database import SessionLocal
from . import models, app_settings, analytics

# Fully offline + deterministic for the demo (no HuggingFace network calls), and make the
# existing pipeline importable.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
if settings.scripts_dir not in sys.path:
    sys.path.insert(0, settings.scripts_dir)


# ── progress fan-out ─────────────────────────────────────────────────────────────
class ProgressHub:
    def __init__(self):
        self._conns: dict[int, set] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock = threading.Lock()

    def set_loop(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop

    async def register(self, call_id: int, ws):
        with self._lock:
            self._conns.setdefault(call_id, set()).add(ws)

    async def unregister(self, call_id: int, ws):
        with self._lock:
            conns = self._conns.get(call_id)
            if conns:
                conns.discard(ws)
                if not conns:
                    self._conns.pop(call_id, None)

    async def _broadcast(self, call_id: int, message: dict):
        with self._lock:
            targets = list(self._conns.get(call_id, ()))
        for ws in targets:
            try:
                await ws.send_json(message)
            except Exception:
                pass

    def publish(self, call_id: int, message: dict):
        """Thread-safe: schedule the async broadcast on the event loop from a worker thread."""
        if self._loop is None:
            return
        try:
            asyncio.run_coroutine_threadsafe(self._broadcast(call_id, message), self._loop)
        except Exception:
            pass


hub = ProgressHub()


def push_llm_env():
    """Point the in-process LLM layer (scripts/llm_provider.py) at the provider chosen in
    Paramètres. Keys come from the backend env/.env. Callers run one at a time (single job
    worker / context executor), so mutating os.environ here is safe. Shared by the analysis
    job below and the context-extraction step (context_extract.py)."""
    os.environ["LLM_PROVIDER"] = app_settings.llm_provider()
    if settings.llm_model:
        os.environ["LLM_MODEL"] = settings.llm_model
    for env_key, value in (("GEMINI_API_KEY", settings.gemini_api_key),
                           ("OPENROUTER_API_KEY", settings.openrouter_api_key),
                           ("GROQ_API_KEY", settings.groq_api_key),
                           ("CEREBRAS_API_KEY", settings.cerebras_api_key),
                           # per-provider model choices from .env (pydantic reads the .env
                           # file, so they are NOT in os.environ unless pushed here)
                           ("OLLAMA_MODEL", settings.ollama_model),
                           ("OPENROUTER_MODEL", settings.openrouter_model),
                           ("GROQ_MODEL", settings.groq_model),
                           ("CEREBRAS_MODEL", settings.cerebras_model)):
        if value:
            os.environ[env_key] = value


# ── persistence: PipelineResult → reports + segments ─────────────────────────────
def persist_result(db, call: "models.Call", result: dict):
    """Write a PipelineResult into the DB (idempotent: clears any previous report/segments)."""
    db.query(models.Segment).filter_by(call_id=call.id).delete()
    old = db.query(models.Report).filter_by(call_id=call.id).first()
    if old:
        db.delete(old)
    db.flush()

    call.duration = result.get("duration_sec")
    call.status = "analyzed"
    db.add(models.Report(
        call_id=call.id,
        summary_fr=result.get("supervisor_report_fr"),
        narrative_fr=result.get("narrative_fr"),
        summary_json=result.get("summary"),
        complaint_json=result.get("complaint"),
        models_json=result.get("models"),
    ))
    for s in result.get("segments", []):
        if s.get("skipped"):
            db.add(models.Segment(call_id=call.id, idx=s["idx"],
                                  start_ts=s.get("start"), end_ts=s.get("end")))
            continue
        sent = s.get("sentiment") or {}
        db.add(models.Segment(
            call_id=call.id, idx=s["idx"], start_ts=s.get("start"), end_ts=s.get("end"),
            text=s.get("transcript"), emotion=s.get("coarse_emotion"),
            intensity=s.get("intensity"),
            sentiment=sent.get("label"), sentiment_conf=sent.get("confidence"),
            complaint_score=s.get("complaint_score"), prosody_json=s.get("prosody"),
            fine_emotion=s.get("fine_emotion"), fine_method=s.get("fine_method"),
            xai_justification=s.get("xai_justification"),
        ))
    db.commit()

    # Raise a flag notification if this freshly analyzed call is "à examiner".
    db.refresh(call)
    if analytics.is_review(call.report):
        db.add(models.Notification(
            call_id=call.id,
            agent_name=call.agent.name if call.agent else None,
            dominant_emotion=(call.report.summary_json or {}).get("dominant_emotion"),
        ))
        db.commit()


# ── job manager ──────────────────────────────────────────────────────────────────
class JobManager:
    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pipeline")

    def submit(self, call_id: int, *, with_xai: bool = True, with_report: bool = True):
        """Queue an analysis; returns immediately (jobs run one at a time)."""
        self._pool.submit(self._run, call_id, with_xai, with_report)

    def _run(self, call_id: int, with_xai: bool, with_report: bool):
        db = SessionLocal()
        try:
            call = db.get(models.Call, call_id)
            if call is None:
                return
            call.status = "analyzing"
            db.commit()
            hub.publish(call_id, {"type": "progress", "stage": "queued",
                                  "status": "start", "message": "Initialisation du pipeline…"})

            push_llm_env()

            # Lazy import (pulls torch) INSIDE the try, so an import failure is caught and
            # reported with the DB session available — otherwise the except below crashes.
            import pipeline_runner

            def on_event(ev):
                hub.publish(call_id, {"type": "progress", **ev.to_dict()})

            result = pipeline_runner.run_pipeline(
                call.audio_path, client_channel=0,
                with_xai=with_xai, with_report=with_report, on_event=on_event,
            )
            persist_result(db, call, result)

            # Conversation-context extraction (topic/category/summary/resolution/tags).
            # Assistive LLM step with keyword fallback — a failure here must NEVER flip an
            # analyzed call to "error", hence the guard. Lazy import: context_extract
            # imports this module (push_llm_env).
            try:
                hub.publish(call_id, {"type": "progress", "stage": "context", "status": "start",
                                      "message": "Extraction du contexte de l'appel…"})
                from . import context_extract
                db.refresh(call)
                call.report.context_json = context_extract.extract_context(call.segments)
                db.commit()
            except Exception as e:
                db.rollback()
                # NB: print goes through demo.py's rewrapped (buffered) stdout once the
                # pipeline has been imported — log to a file so failures are never invisible.
                import traceback
                with open("context_errors.log", "a", encoding="utf-8") as fh:
                    fh.write(f"call {call_id}: {e!r}\n{traceback.format_exc()}\n")
                print(f"[context] échec extraction appel {call_id}: {e!r}", flush=True)

            hub.publish(call_id, {"type": "done", "call_id": call_id,
                                  "dominant": result["summary"]["dominant_emotion"]})
        except Exception as e:
            db.rollback()
            c = db.get(models.Call, call_id)
            if c:
                c.status = "error"
                db.commit()
            hub.publish(call_id, {"type": "error", "message": str(e)})
        finally:
            db.close()


jobs = JobManager()
