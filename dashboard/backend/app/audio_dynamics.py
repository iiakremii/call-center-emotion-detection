"""Two-speaker conversation dynamics from the STEREO call file (channel 0 = client, 1 = agent).

Energy-based voice-activity detection per channel → talk-share, overtalk (both speaking at once),
silence, and average agent response latency. These are OBJECTIVE measurements (not agent scoring),
so they need no ground-truth validation. CPU-only (ffmpeg + numpy); computed on demand and cached.
"""
import json
import subprocess
from pathlib import Path

import numpy as np

# Cached dyn JSONs live beside the converted-audio cache (audio is immutable → so is this).
_CACHE_DIR = Path(__file__).resolve().parents[1] / "audio_cache"

_SR = 8000          # telephone audio
_FRAME_MS = 30      # VAD frame
_VAD_REL = 0.10     # active if frame RMS > 10% of the channel's peak RMS
_MAX_LATENCY_S = 8.0  # gaps longer than this are holds/IVR, not a "response"


def _empty(stereo: bool) -> dict:
    return {"stereo": stereo}


def _vad(sig: np.ndarray, sr: int):
    """Boolean speech mask per frame + the frame length in samples."""
    f = int(sr * _FRAME_MS / 1000)
    n = len(sig) // f
    if n == 0:
        return np.zeros(0, dtype=bool), f
    frames = sig[: n * f].reshape(n, f).astype(np.float64)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-9)
    thr = max(float(rms.max()) * _VAD_REL, 1e-3)
    return rms > thr, f


def _metrics_from_channels(client: np.ndarray, agent: np.ndarray, sr: int) -> dict:
    """Pure: talk/overtalk/silence shares + agent response latency from two mono signals."""
    ca, f = _vad(client, sr)
    aa, _ = _vad(agent, sr)
    n = min(len(ca), len(aa))
    if n == 0:
        return {"stereo": True, "duration_s": 0.0, "client_only_pct": 0, "agent_only_pct": 0,
                "overtalk_pct": 0, "silence_pct": 0, "client_talk_pct": 0, "agent_talk_pct": 0,
                "agent_response_latency_s": None}
    ca, aa = ca[:n], aa[:n]
    frame_s = f / sr
    both = ca & aa
    pct = lambda mask: round(100 * int(mask.sum()) / n)

    # Agent response latency: at each agent onset (silent→speaking), time since the client last spoke.
    latencies, last_client_t, prev_agent = [], None, False
    for i in range(n):
        t = i * frame_s
        if ca[i]:
            last_client_t = t
        if aa[i] and not prev_agent and last_client_t is not None:
            gap = t - last_client_t
            if 0.0 <= gap <= _MAX_LATENCY_S:
                latencies.append(gap)
        prev_agent = bool(aa[i])

    return {
        "stereo": True,
        "duration_s": round(n * frame_s, 1),
        "client_only_pct": pct(ca & ~aa),
        "agent_only_pct": pct(aa & ~ca),
        "overtalk_pct": pct(both),
        "silence_pct": pct(~ca & ~aa),
        "client_talk_pct": pct(ca),
        "agent_talk_pct": pct(aa),
        "agent_response_latency_s": round(sum(latencies) / len(latencies), 2) if latencies else None,
    }


def _decode_stereo(path: str, sr: int = _SR):
    """Decode the call to two channels via ffmpeg. Returns (client, agent, sr) or None if the
    source is mono (─ac 2 duplicates a mono source → identical channels)."""
    dec = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-ar", str(sr), "-ac", "2",
         "-f", "s16le", "-acodec", "pcm_s16le", "-"],
        capture_output=True,
    )
    if dec.returncode != 0 or not dec.stdout:
        return None
    data = np.frombuffer(dec.stdout, dtype=np.int16).astype(np.float32)
    if data.size < 4:
        return None
    data = data[: (data.size // 2) * 2].reshape(-1, 2)
    c0, c1 = data[:, 0], data[:, 1]
    if float(np.mean(np.abs(c0 - c1))) < 1.0:   # mono duplicated → no real agent channel
        return None
    return c0, c1, sr


def stereo_dynamics(path: str) -> dict:
    """Compute two-speaker dynamics for a call file. {'stereo': False} if mono or on any failure."""
    try:
        ch = _decode_stereo(path)
        if ch is None:
            return _empty(False)
        client, agent, sr = ch
        return _metrics_from_channels(client, agent, sr)
    except Exception:
        return _empty(False)


def cached_stereo_dynamics(call, compute: bool = True) -> dict | None:
    """Dynamics for a Call row, disk-cached by call id. compute=False reads the cache ONLY
    (for list endpoints / scorecards that must not decode dozens of files); the call-detail
    path uses compute=True, so every viewed call fills the cache. Never raises."""
    cache = _CACHE_DIR / f"{call.id}.dyn.json"
    if cache.exists():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            pass
    if not compute:
        return None
    result = stereo_dynamics(call.audio_path)
    try:
        _CACHE_DIR.mkdir(exist_ok=True)
        cache.write_text(json.dumps(result), encoding="utf-8")
    except Exception:
        pass
    return result
