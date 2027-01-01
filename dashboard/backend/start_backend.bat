@echo off
REM Start the dashboard backend THE RIGHT WAY:
REM   * from the project ML venv (..\..\venv) — the pipeline needs its torch/whisper stack;
REM     the system Python must NEVER run this (VRAM conflicts, missing deps).
REM   * WITHOUT --reload — the in-memory analysis queue dies on every reload, and the
REM     pipeline worker must not be restarted mid-analysis.
REM   * ONE instance only — if port 8000 is busy, another backend is already running.
cd /d "%~dp0"
"%~dp0..\..\venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
