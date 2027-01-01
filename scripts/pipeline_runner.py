"""
pipeline_runner.py
Thin orchestration wrapper around the existing pipeline so a backend (FastAPI) can run it.

It RE-ORCHESTRATES the building-block functions already defined in:
  - demo.py            (ASR, sentiment, prosody, eGeMAPS, learned-RF fusion, summary, report I/O)
  - llm_agent.py       (French supervisor report — Qwen/Ollama, slow)
  - emotion_reasoner.py(per-segment XAI justification + 6 fine emotions — Qwen/Ollama, slow)

Design notes
------------
* demo.py internals are NOT modified — we call its public functions and own the loop here so we
  can emit stage-by-stage progress (a pure black-box call could only give a spinner).
* The two Qwen stages (xai, report) are SLOW (~1-4 min) and OPTIONAL via flags, so a live run can
  be core-only (~30 s) while pre-analyzed demo data carries the full output.
* GPU is single-tenant on 4 GB: this is NOT thread-safe — call it from one serialized worker
  (ThreadPoolExecutor(max_workers=1)).

Public API
----------
    run_pipeline(audio_path, *, client_channel=0, denoise=True,
                 with_xai=True, with_report=True, on_event=None) -> dict   # the PipelineResult

CLI test (before any web layer):
    python scripts/pipeline_runner.py --file <audio> [--channel 0] [--no-xai] [--no-report]
"""
from __future__ import annotations

import os
import sys
import json
import time
from dataclasses import dataclass, asdict
from typing import Callable, Optional

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:           # so `import demo` etc. work from any caller
    sys.path.insert(0, SCRIPT_DIR)

import numpy as np
import soundfile as sf
import demo   # importing wraps stdout in UTF-8 and defines all the building blocks (no model load)


# ── progress event ───────────────────────────────────────────────────────────────
@dataclass
class ProgressEvent:
    stage: str                 # convert|asr|models|segments|summary|xai|report|done|error
    status: str                # start|progress|done|error
    index: Optional[int] = None    # per-segment stages: current
    total: Optional[int] = None    # per-segment stages: total
    message: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


OnEvent = Optional[Callable[[ProgressEvent], None]]


def _emit(on_event: OnEvent, stage, status, message="", index=None, total=None):
    if on_event is not None:
        try:
            on_event(ProgressEvent(stage, status, index, total, message))
        except Exception:
            pass   # a misbehaving listener must never break the pipeline


# ── helpers: aggregate complaint, run XAI, run French report ─────────────────────
def _aggregate_complaint(report_segments: list, threshold: float = 0.5) -> dict:
    """Roll the per-segment NLI complaint scores up to a call-level complaint summary."""
    scored = []
    for s in report_segments:
        if s.get("skipped"):
            continue
        sc = float(s.get("nli_complaint_score") or 0.0)
        if sc >= threshold or s.get("fusion_rule") == "rule_nli_complaint":
            scored.append({
                "idx":  s.get("segment"),
                "start": s.get("time_start"),
                "score": round(sc, 3),
                "text":  (s.get("asr_transcript") or "")[:140],
            })
    scored.sort(key=lambda x: x["score"], reverse=True)
    return {"is_complaint": bool(scored), "count": len(scored), "top_segments": scored[:3]}


def _run_xai(report_path: str, on_event: OnEvent):
    """Per-segment fine emotion + justification via emotion_reasoner (Qwen). Returns
    (by_segment_index: dict, narrative_fr: str|None). Never raises — degrades to ({}, None)."""
    try:
        import emotion_reasoner
        reasoned_path = emotion_reasoner.run_emotion_reasoning(report_path)
        if not reasoned_path or not os.path.exists(reasoned_path):
            return {}, None
        data = json.load(open(reasoned_path, encoding="utf-8"))
        by_idx = {}
        for e in data.get("full_timeline", []):
            by_idx[e.get("segment")] = {
                "fine_emotion": e.get("inferred_emotion"),
                "fine_method":  e.get("label_method"),       # qwen | qwen_escalated | rule_based | skipped
                "justification": e.get("reasoning"),
                "evidence":     e.get("lexical_evidence"),
                "confidence":   e.get("confidence"),
            }
        return by_idx, data.get("emotion_narrative")
    except Exception as e:
        _emit(on_event, "xai", "progress", f"XAI indisponible ({e}) — segments sans justification")
        return {}, None


def _run_report(report_dict: dict, on_event: OnEvent):
    """French supervisor report via llm_agent (Qwen). Returns a dict or None. Never raises."""
    try:
        import llm_agent
        segs = llm_agent.get_segments(report_dict)
        if not segs:
            return None
        seg_analysis = llm_agent.analyze_segments(segs)
        call_summary = llm_agent.summarize_call(segs, report_dict)
        supervisor   = llm_agent.generate_supervisor_report(seg_analysis, call_summary, report_dict, segs)
        return {
            "segment_analysis":  seg_analysis,
            "call_summary":      call_summary,
            "supervisor_report": supervisor,
        }
    except Exception as e:
        _emit(on_event, "report", "progress", f"Rapport indisponible ({e})")
        return None


def _result_segment(s: dict, xai: dict) -> dict:
    """Map one canonical demo-report segment → the DB-ready PipelineResult segment shape."""
    if s.get("skipped"):
        return {"idx": s.get("segment"), "start": s.get("time_start"), "end": s.get("time_end"),
                "skipped": True}
    pf = s.get("prosody_features", {}) or {}
    x  = xai.get(s.get("segment"), {})
    return {
        "idx":            s.get("segment"),
        "start":          s.get("time_start"),
        "end":            s.get("time_end"),
        "skipped":        False,
        "transcript":     s.get("asr_transcript", ""),
        # VALIDATED output (the hero)
        "coarse_emotion": s.get("final_emotion", "Neutral"),
        "intensity":      s.get("intensity", "low"),
        "sentiment":      {"label": s.get("tunibert_label", "N/A"),
                           "confidence": s.get("tunibert_confidence")},
        "complaint_score": round(float(s.get("nli_complaint_score") or 0.0), 3),
        "prosody": {
            "pitch_mean":    pf.get("pitch_mean"),
            "energy_db":     pf.get("energy_db_mean"),
            "jitter":        pf.get("jitter"),
            "speaking_rate": pf.get("speaking_rate"),
            "stress_score":  s.get("stress_score", 0.0),
            "hint":          s.get("prosody_hint", "Unknown"),
        },
        # EXPERIMENTAL output (Qwen XAI; None when with_xai=False)
        "fine_emotion":      x.get("fine_emotion"),
        "fine_method":       x.get("fine_method"),
        "xai_justification": x.get("justification"),
        "xai_evidence":      x.get("evidence"),
    }


# ── the entry point ──────────────────────────────────────────────────────────────
def run_pipeline(
    audio_path: str,
    *,
    client_channel: Optional[int] = 0,
    denoise: bool = True,
    with_xai: bool = True,
    with_report: bool = True,
    on_event: OnEvent = None,
) -> dict:
    """Run the full pipeline on one audio file. Emits ProgressEvents via on_event and returns
    a single DB-ready PipelineResult dict. Raises on hard failures (after emitting an error event)."""
    t0 = time.time()
    try:
        # Reclaim any GPU memory the previous run left fragmented, so ASR (loaded first, below)
        # always has maximum free VRAM on the 4 GB card. Best-effort; never fatal.
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        # 0 ── convert / extract caller channel ──────────────────────────────────
        _emit(on_event, "convert", "start", "Préparation de l'audio…")
        wav_path = demo.convert_to_wav(audio_path, client_channel=client_channel)
        _emit(on_event, "convert", "done", "Audio prêt")

        # 1 ── ASR (GPU to itself) ───────────────────────────────────────────────
        _emit(on_event, "asr", "start", "Chargement du modèle ASR…")
        whisper_model, _ = demo.load_whisper()
        audio_float, sr  = demo.preprocess_audio(wav_path, denoise=denoise)
        total_sec     = len(audio_float) / sr
        total_windows = int(np.ceil(len(audio_float) / demo.WINDOW_SAMPLES))
        _emit(on_event, "asr", "progress", "Transcription (passe complète)…")
        asr_words = demo.transcribe_full(audio_float, whisper_model)
        demo.unload_whisper()
        _emit(on_event, "asr", "done", f"{len(asr_words)} mots reconnus")

        # raw (un-preprocessed) channel audio for eGeMAPS (must match training)
        try:
            raw_audio, raw_sr = sf.read(wav_path, dtype="float32")
            if raw_audio.ndim > 1:
                raw_audio = raw_audio[:, 0]
        except Exception:
            raw_audio, raw_sr = audio_float, sr

        # 2 ── emotion models (now that the GPU is free) ─────────────────────────
        _emit(on_event, "models", "start", "Chargement des modèles d'émotion…")
        tunibert     = demo.load_tunibert()
        nli          = demo.load_nli()
        fusion_model = demo.load_fusion_model()
        _emit(on_event, "models", "done",
              "Modèles chargés" + (" (fusion RF)" if fusion_model is not None else " (règles)"))

        # 3 ── per-segment loop: sentiment + prosody + complaint + eGeMAPS + fusion
        _emit(on_event, "segments", "start", f"Analyse de {total_windows} segments…",
              total=total_windows)
        results = []
        for i in range(total_windows):
            start = i * demo.WINDOW_SAMPLES
            end   = min(start + demo.WINDOW_SAMPLES, len(audio_float))
            chunk = audio_float[start:end]
            t_start = i * demo.WINDOW_SEC
            t_end   = t_start + (end - start) / sr

            rms = float(np.sqrt(np.mean(chunk ** 2))) if len(chunk) else 0.0
            if rms < 0.005:
                results.append({"segment": i + 1, "time_start": round(t_start, 1),
                                "time_end": round(t_end, 1), "skipped": True,
                                "skip_reason": "silence"})
                _emit(on_event, "segments", "progress", f"Segment {i+1}/{total_windows} (silence)",
                      index=i + 1, total=total_windows)
                continue

            transcript = demo.text_for_window(asr_words, t_start, t_end)
            text_emotion, confidence, raw_label, rule, nli_score, tb_probs = demo.classify_text(
                transcript, tunibert, nli_pipe=nli)
            prosody = demo.extract_prosody(chunk, sr)
            stress  = prosody.get("tonal_stress_score", 0.0)
            hint    = prosody.get("prosody_hint", "Unknown")
            ege_chunk = raw_audio[int(t_start * raw_sr): int(t_end * raw_sr)]
            egemaps   = demo.extract_egemaps(ege_chunk, raw_sr)

            if fusion_model is not None:
                final_emotion, intensity, fusion_rule = demo.fuse_learned(
                    fusion_model, text_emotion, confidence, nli_score, stress, prosody,
                    probs=tb_probs, egemaps=egemaps)
            elif text_emotion:
                final_emotion, intensity, fusion_rule = demo.fuse(
                    text_emotion, hint, stress, confidence, transcript=transcript or "")
            else:
                if hint in {"Frustrated", "Angry/Stressed", "Sad/Distressed"}:
                    final_emotion, intensity, fusion_rule = "Negative", "medium", "prosody_only"
                elif hint == "Calm/Neutral":
                    final_emotion, intensity, fusion_rule = "Positive", "low", "prosody_only"
                else:
                    final_emotion, intensity, fusion_rule = "Neutral", "low", "prosody_only"

            # internal seg dict — identical keys to demo.analyze_audio so demo.save_report works
            results.append({
                "segment": i + 1, "time_start": round(t_start, 1), "time_end": round(t_end, 1),
                "skipped": False, "transcript": transcript or "",
                "text_emotion": text_emotion or "N/A",
                "confidence": round(confidence, 3) if confidence else None,
                "raw_label": raw_label or "N/A", "pp_rule": rule or "N/A",
                "nli_score": nli_score, "tb_probs": tb_probs, "egemaps": egemaps,
                "prosody": prosody, "prosody_hint": hint, "stress_score": stress,
                "final_emotion": final_emotion, "intensity": intensity, "fusion_rule": fusion_rule,
            })
            _emit(on_event, "segments", "progress", f"Segment {i+1}/{total_windows}",
                  index=i + 1, total=total_windows)
        _emit(on_event, "segments", "done", "Segments analysés")

        # 4 ── summary + persist canonical report (used by XAI + report stages) ──
        _emit(on_event, "summary", "start", "Calcul du résumé…")
        summary = demo.compute_summary(results)
        report_path = demo.save_report(results, summary, audio_path)
        report_dict = json.load(open(report_path, encoding="utf-8"))
        report_dict["call_duration"] = round(total_sec, 1)
        _emit(on_event, "summary", "done", "Résumé prêt")

        # 5 ── XAI per-segment justification (optional, slow) ────────────────────
        xai_by_idx, narrative_fr = {}, None
        if with_xai:
            _emit(on_event, "xai", "start", "Raisonnement par segment (Qwen)…")
            xai_by_idx, narrative_fr = _run_xai(report_path, on_event)
            _emit(on_event, "xai", "done", "Raisonnement terminé")

        # 6 ── French supervisor report (optional, slow) ────────────────────────
        report_out = None
        if with_report:
            _emit(on_event, "report", "start", "Génération du rapport superviseur (Qwen)…")
            report_out = _run_report(report_dict, on_event)
            _emit(on_event, "report", "done", "Rapport prêt")

        # 7 ── assemble the DB-ready PipelineResult ─────────────────────────────
        seg_objs = [_result_segment(s, xai_by_idx) for s in report_dict.get("segments", [])]
        result = {
            "source_file":  audio_path,
            "generated_at": report_dict.get("generated_at"),
            "duration_sec": round(total_sec, 1),
            "elapsed_sec":  round(time.time() - t0, 1),
            "report_path":  report_path,
            "models": {"asr": demo.WHISPER_MODEL_ID, "nli": demo.NLI_MODEL_ID,
                       "fusion": "learned_rf" if fusion_model is not None else "rules"},
            "summary":     summary,
            "complaint":   _aggregate_complaint(report_dict.get("segments", [])),
            "narrative_fr":         narrative_fr,
            "supervisor_report_fr": (report_out or {}).get("supervisor_report"),
            "segment_analysis_fr":  (report_out or {}).get("segment_analysis"),
            "segments":    seg_objs,
        }
        _emit(on_event, "done", "done", f"Analyse complète en {result['elapsed_sec']}s")
        return result

    except Exception as e:
        _emit(on_event, "error", "error", f"Échec du pipeline: {e}")
        raise
    finally:
        # Free TuniBERT/NLI from the GPU: in the long-lived backend process the cached
        # models would otherwise starve the NEXT run's faster-whisper (empty transcripts
        # on long calls). Reload cost per run is the price of a deterministic ASR.
        demo.unload_emotion_models()


# ── CLI smoke test (run BEFORE the web layer exists) ─────────────────────────────
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Run the pipeline on one audio file and dump the result.")
    ap.add_argument("--file", required=True, help="path to a call audio file")
    ap.add_argument("--channel", type=int, default=0, help="caller channel (default 0; -1/None = mono)")
    ap.add_argument("--no-xai", action="store_true", help="skip the slow Qwen per-segment XAI")
    ap.add_argument("--no-report", action="store_true", help="skip the slow Qwen French report")
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "outputs", "pipeline_result.json"))
    args = ap.parse_args()

    def show(ev: ProgressEvent):
        bar = f"[{ev.index}/{ev.total}] " if ev.index else ""
        print(f"  ({ev.stage:<8} {ev.status:<8}) {bar}{ev.message}")

    ch = None if args.channel < 0 else args.channel
    res = run_pipeline(args.file, client_channel=ch,
                       with_xai=not args.no_xai, with_report=not args.no_report,
                       on_event=show)
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nResult → {args.out}")
    print(f"  segments={len(res['segments'])}  dominant={res['summary']['dominant_emotion']}  "
          f"complaint={res['complaint']['is_complaint']}  elapsed={res['elapsed_sec']}s")
