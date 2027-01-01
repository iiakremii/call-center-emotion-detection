# Supervisor Emotion Dashboard (PFE)

A web dashboard for the Tunisian call-center **emotion + complaint** pipeline. A supervisor
logs in, browses agents, opens a call, and runs the full analysis with **live stage-by-stage
progress**; the result (emotion timeline, complaint flag, per-segment breakdown with an
expandable XAI justification, and an optional French supervisor report) is stored and shown
instantly on re-open.

- **Backend:** FastAPI + SQLAlchemy + Alembic (PostgreSQL; SQLite works for local dev)
- **Frontend:** React (plain JS/JSX) + Tailwind + Vite
- **Live progress:** WebSocket · **Async pipeline:** single-worker `ThreadPoolExecutor` (4 GB GPU → one call at a time)
- **It wraps the existing ML pipeline** in `../scripts/` (it does not retrain or modify it). The
  entry point is `../scripts/pipeline_runner.py`.

> **Validated vs experimental:** the deployed model outputs a **coarse emotion** (Negative /
> Neutral / Positive) + a **complaint** score — this is the validated part. The per-segment
> **fine emotion + Qwen justification** and the **French report** are an *experimental* XAI layer
> and are labelled as such in the UI.

```
dashboard/
  backend/   FastAPI app, models, auth, pipeline bridge, Alembic, seed
  frontend/  Vite + React + Tailwind
```

---

## Prerequisites
- Python 3.12 and Node 20+
- **The ML pipeline must be runnable** (the project's main `venv` with torch / faster-whisper /
  TuniBERT / openSMILE, plus `ffmpeg` on PATH). The trained
  model and the call recordings are not included: see the main README.
- **Ollama** running (`ollama serve`) with `qwen2.5:3b` — only needed for the XAI / French report
  stages. The fast (core-only) analysis does not need it.
- **PostgreSQL** (or use SQLite for a quick local run).

---

## 1. Backend

```bash
cd dashboard/backend
# activate the pipeline's venv first: the backend runs the pipeline in the same process
pip install -r requirements.txt
# then create a .env file here (see below)
```

### Configure `.env`
- **PostgreSQL:** create the database, then set `DATABASE_URL`:
  ```sql
  CREATE DATABASE emotion_dashboard;
  ```
  ```
  DATABASE_URL=postgresql+psycopg2://postgres:postgres@localhost:5432/emotion_dashboard
  ```
- **Quick local test (no Postgres):** use SQLite instead:
  ```
  DATABASE_URL=sqlite:///./dashboard.db
  ```
- Set a real `JWT_SECRET` and your own `ADMIN_PASSWORD`. `AUDIO_POOL_DIR` defaults to `../../data/raw_calls`.

### Create the tables and seed
```bash
python -m app.seed            # tables + admin + 5 demo agents + the call pool
```

### Run
```bash
uvicorn app.main:app     # http://localhost:8000   (Swagger UI at /docs)
```

Sign in with the `ADMIN_USERNAME` and `ADMIN_PASSWORD` you set in `.env`.

---

## 2. Frontend

```bash
cd dashboard/frontend
npm install
echo VITE_API_BASE=http://localhost:8000 > .env
npm run dev                    # http://localhost:5173
```

---

## 3. Demo flow
1. Open http://localhost:5173 → sign in.
2. **Agent list** → click an agent → its **calls**.
3. Open a call → **Générer le rapport** (or **Analyse rapide** to skip the slow Qwen stages).
   Watch the live stages (`ASR → modèles → segments i/N → résumé → XAI → rapport`).
4. The report renders inline: dominant emotion, complaint flag, French summary, and a
   **per-segment table** — click any segment to expand its prosody + XAI justification.
5. **+ Appel entrant (simulation)** drops a new call into a random agent's queue.

> **For a smooth demo, pre-analyze 2–3 calls beforehand** (run `analyze` on them once).
> Re-opening an analyzed call shows the saved report **instantly** (no GPU wait). Keep one call
> un-analyzed to show the live streaming on demand. The pipeline runs **one call at a time**.

---

## Notes
- **Offline / deterministic:** the bridge sets `HF_HUB_OFFLINE=1` so no HuggingFace network calls
  happen during a demo (models load from the local cache).
- **Schema:** the tables are created by the seed and at startup. The Alembic migration only holds the
  first version of the schema, so do not use it for a new database.
- **Auth on WebSocket:** the progress WS is unauthenticated for the demo (it only streams progress
  for a call id). For production, pass the JWT as a `?token=` query param and validate before accept.
