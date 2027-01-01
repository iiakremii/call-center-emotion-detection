"""Pluggable LLM backend for the narrative / XAI layer (NOT the validated RF classifier).

Default is the local Ollama (Qwen) — fully offline, no key. Set LLM_PROVIDER to swap in a
hosted model for a quality comparison (PoC): "groq", "cerebras", "gemini" or "openrouter".
Groq/Cerebras serve OPEN-WEIGHTS models (Llama 3.3 70B) on generous free tiers — far above
OpenRouter's 50 req/day — so they are the preferred cloud path. API keys come from the
environment, never hard-coded. Any failure returns "" so callers degrade gracefully (same as
the old Ollama-only behaviour).

Environment:
  LLM_PROVIDER        ollama | groq | cerebras | gemini | openrouter   (default: ollama)
  LLM_MODEL           optional model id override
  OLLAMA_URL          default http://localhost:11434/api/generate
  GROQ_API_KEY        required for groq      (free: https://console.groq.com/keys)
  CEREBRAS_API_KEY    required for cerebras  (free: https://cloud.cerebras.ai)
  GEMINI_API_KEY      required for gemini
  OPENROUTER_API_KEY  required for openrouter
"""
import os
import re
import time
import threading
import requests

# Client-side pacing for cloud free tiers (per-minute request caps). The pipeline calls the LLM
# sequentially, so a simple min-interval gate keeps us under e.g. 10–15 req/min.
_last_call_ts = 0.0
_throttle_lock = threading.Lock()


def _throttle():
    global _last_call_ts
    try:
        interval = float(os.environ.get("LLM_MIN_INTERVAL", "4.5"))
    except ValueError:
        interval = 4.5
    if interval <= 0:
        return
    with _throttle_lock:
        wait = interval - (time.time() - _last_call_ts)
        if wait > 0:
            time.sleep(wait)
        _last_call_ts = time.time()

_DEFAULT_MODELS = {
    "ollama": "qwen3:4b",                 # better reasoning than qwen2.5:3b, still fits 4 GB
    "groq": "llama-3.3-70b-versatile",
    "cerebras": "llama3.3-70b",
    "gemini": "gemini-2.5-flash",
    "openrouter": "meta-llama/llama-3.3-70b-instruct:free",
}
# Last-resort local model if the default isn't pulled yet (`ollama pull qwen3:4b`).
_OLLAMA_LEGACY_MODEL = "qwen2.5:3b"

# OpenAI-compatible chat-completions endpoints (one implementation covers them all).
_OPENAI_COMPAT = {
    "groq": {"url": "https://api.groq.com/openai/v1/chat/completions",
             "key_env": "GROQ_API_KEY"},
    "cerebras": {"url": "https://api.cerebras.ai/v1/chat/completions",
                 "key_env": "CEREBRAS_API_KEY"},
}
_announced = False


def active_provider() -> str:
    return (os.environ.get("LLM_PROVIDER") or "ollama").strip().lower()


def _looks_like_provider(model: str, provider: str) -> bool:
    """Guess whether a model id belongs to a provider, so a stale generic LLM_MODEL meant for
    one provider is never sent to another (e.g. a 'gemini-*' id going to Ollama → 404)."""
    m = model.lower()
    if provider == "gemini":
        return "gemini" in m
    if provider == "openrouter":
        return "/" in m                                  # org/model[:tag]
    if provider in ("ollama", "groq", "cerebras"):
        return "gemini" not in m and "/" not in m        # plain tags: qwen3:4b, llama-3.3-70b…
    return True


def _model(provider: str) -> str:
    # 1) provider-specific override wins: OLLAMA_MODEL / GEMINI_MODEL / OPENROUTER_MODEL
    specific = os.environ.get(f"{provider.upper()}_MODEL")
    if specific:
        return specific
    # 2) the generic LLM_MODEL only if it plausibly belongs to THIS provider (avoids the 404 when
    #    the provider was switched in Paramètres but a mismatched LLM_MODEL lingers in .env)
    generic = (os.environ.get("LLM_MODEL") or "").strip()
    if generic and _looks_like_provider(generic, provider):
        return generic
    # 3) the provider's safe default
    return _DEFAULT_MODELS.get(provider, "qwen2.5:3b")


def active_label() -> str:
    """e.g. 'gemini:gemini-2.5-flash' — stored in the report so it's clear who wrote it."""
    p = active_provider()
    return f"{p}:{_model(p)}"


def _announce(provider, model):
    global _announced
    if not _announced:
        print(f"    [LLM] provider={provider}  model={model}")
        _announced = True


def generate(prompt: str, *, max_tokens: int = 512, temperature: float = 0.0,
             top_p: float = 0.9) -> str:
    provider = active_provider()
    model = _model(provider)
    _announce(provider, model)
    if provider in ("gemini", "openrouter", "groq", "cerebras"):
        _throttle()
    try:
        if provider == "gemini":
            return _gemini(prompt, model, max_tokens, temperature, top_p)
        if provider == "openrouter":
            return _openrouter(prompt, model, max_tokens, temperature, top_p)
        if provider in _OPENAI_COMPAT:
            return _openai_compat(provider, prompt, model, max_tokens, temperature, top_p)
        return _ollama(prompt, model, max_tokens, temperature, top_p)
    except Exception as e:  # never let the LLM layer crash the pipeline
        print(f"    [LLM:{provider}] erreur: {e}")
        return ""


def _strip_think(text: str) -> str:
    """Remove <think>…</think> reasoning blocks that thinking models (qwen3…) may emit."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _ollama(prompt, model, max_tokens, temperature, top_p):
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
    # keep_alive=0 → Ollama unloads the model from VRAM as soon as it answers. On a 4 GB GPU this
    # is essential: a lingering Qwen (~2 GB) would starve the NEXT analysis's faster-whisper ASR,
    # causing OOM/garbled transcripts and a different (wrong) complaint/emotion verdict. The small
    # reload cost per call is worth a deterministic result. Overridable via OLLAMA_KEEP_ALIVE.
    # "think": False disables qwen3's hidden reasoning (Ollama ≥0.9; older versions ignore it).
    payload = {"model": model, "prompt": prompt, "stream": False, "think": False,
               "keep_alive": os.environ.get("OLLAMA_KEEP_ALIVE", "0"),
               "options": {"num_predict": max_tokens, "temperature": temperature, "top_p": top_p}}
    for attempt in range(3):
        try:
            r = requests.post(url, json=payload, timeout=180)
            r.raise_for_status()
            return _strip_think(r.json().get("response") or "")
        except requests.exceptions.ConnectionError:
            if attempt < 2:
                time.sleep(3)
                continue
            print("    [Ollama] indisponible (lancez: ollama serve)")
            return ""
        except requests.exceptions.HTTPError as e:
            # 404 = model not pulled. Fall back once to the legacy local model so an
            # un-pulled qwen3:4b never silently kills the XAI/report layer.
            if (getattr(e.response, "status_code", None) == 404
                    and model != _OLLAMA_LEGACY_MODEL):
                print(f"    [Ollama] modèle '{model}' absent (ollama pull {model}) — "
                      f"repli sur {_OLLAMA_LEGACY_MODEL}")
                return _ollama(prompt, _OLLAMA_LEGACY_MODEL, max_tokens, temperature, top_p)
            raise
    return ""


def _openai_compat(provider, prompt, model, max_tokens, temperature, top_p):
    """Groq / Cerebras — any OpenAI-compatible chat-completions endpoint (open-weights models,
    generous free tiers). One implementation, per-provider url + key from _OPENAI_COMPAT."""
    cfg = _OPENAI_COMPAT[provider]
    key = os.environ.get(cfg["key_env"], "").strip()
    if not key:
        print(f"    [{provider.capitalize()}] {cfg['key_env']} manquante")
        return ""
    headers = {"Authorization": f"Bearer {key}"}
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens}
    for attempt in range(3):
        try:
            r = requests.post(cfg["url"], headers=headers, json=body, timeout=120)
            r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            return _strip_think(msg.get("content") or msg.get("reasoning") or "")
        except requests.exceptions.ConnectionError:
            if attempt < 2:
                time.sleep(3)
                continue
            return ""
        except requests.exceptions.HTTPError as e:
            code = getattr(e.response, "status_code", None)
            if code == 429 and attempt < 2:   # free-tier rate limit — back off and retry
                retry_after = (e.response.headers or {}).get("retry-after")
                try:
                    wait = min(max(float(retry_after), 2.0), 60.0) if retry_after else 10.0
                except (TypeError, ValueError):
                    wait = 10.0
                print(f"    [{provider.capitalize()}] limite de débit (429) — pause {wait:.0f}s…")
                time.sleep(wait)
                continue
            print(f"    [{provider.capitalize()}] HTTP {code}: {e.response.text[:160]}")
            return ""
    return ""


def _gemini(prompt, model, max_tokens, temperature, top_p):
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        print("    [Gemini] GEMINI_API_KEY manquante")
        return ""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature, "topP": top_p,
                # Headroom so a long report isn't truncated (free tier, generous is fine).
                "maxOutputTokens": max(max_tokens, 2048),
                # Gemini 2.5 Flash "thinks" by default and spends the whole output budget on
                # hidden reasoning → empty visible text. We want factual generation, so turn it
                # off (supported on Flash/Flash-Lite). Ignored by models that don't support it.
                "thinkingConfig": {"thinkingBudget": 0},
            }}
    for attempt in range(3):
        try:
            r = requests.post(url, params={"key": key}, json=body, timeout=120)
            r.raise_for_status()
            cands = (r.json().get("candidates") or [])
            if not cands:
                return ""
            parts = cands[0].get("content", {}).get("parts", [])
            return "".join(p.get("text", "") for p in parts).strip()
        except requests.exceptions.ConnectionError:
            if attempt < 2:
                time.sleep(3)
                continue
            return ""
        except requests.exceptions.HTTPError as e:
            code = e.response.status_code
            if code == 429 and attempt < 2:   # free-tier rate limit (10/min) — back off and retry
                print("    [Gemini] limite de débit (429) — pause 20 s puis nouvelle tentative…")
                time.sleep(20)
                continue
            print(f"    [Gemini] HTTP {code}: {e.response.text[:160]}")
            return ""
    return ""


# Free model pools are rate-limited (429) intermittently and rotate, so on 429 we back off and
# then fall back across these alternates. Order = roughly strongest first. Override via
# OPENROUTER_FALLBACKS (comma-separated).
_OR_FALLBACKS = [
    "openai/gpt-oss-120b:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "qwen/qwen3-next-80b-a3b-instruct:free",
    "google/gemma-4-31b-it:free",
    "meta-llama/llama-3.3-70b-instruct:free",
]


def _openrouter(prompt, model, max_tokens, temperature, top_p):
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        print("    [OpenRouter] OPENROUTER_API_KEY manquante")
        return ""
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {"Authorization": f"Bearer {key}"}
    extra = [m.strip() for m in os.environ.get("OPENROUTER_FALLBACKS", "").split(",") if m.strip()]
    candidates, seen = [], set()
    for m in [model, *extra, *_OR_FALLBACKS]:          # chosen model first, then fallbacks
        if m and m not in seen:
            seen.add(m); candidates.append(m)

    busy = []
    for m in candidates:
        body = {"model": m, "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens}
        for attempt in range(3):
            try:
                r = requests.post(url, headers=headers, json=body, timeout=120)
                # Free tier may return 429 either as an HTTP status OR a 200 with an error body.
                if r.status_code == 429:
                    raise requests.exceptions.HTTPError(response=r)
                r.raise_for_status()
                data = r.json()
                if isinstance(data, dict) and data.get("error"):
                    code = (data["error"] or {}).get("code")
                    if code == 429:
                        raise requests.exceptions.HTTPError(response=r)
                    print(f"    [OpenRouter] {m}: {str(data['error'])[:140]}")
                    break                                # non-429 error → next model
                msg = data["choices"][0]["message"]
                # Reasoning models sometimes return their answer only in "reasoning"
                # (content empty) when the output budget runs out mid-thought.
                txt = _strip_think(msg.get("content") or msg.get("reasoning") or "")
                if txt:
                    return txt
                break                                    # empty → next model
            except requests.exceptions.HTTPError as e:
                code = getattr(e.response, "status_code", None)
                if code == 429:
                    if attempt < 2:
                        time.sleep(8); continue          # back off, retry SAME model
                    busy.append(m); break                # exhausted → next free model
                print(f"    [OpenRouter] {m}: HTTP {code}")
                break
            except requests.exceptions.ConnectionError:
                if attempt < 2:
                    time.sleep(3); continue
                break
    if busy:
        print(f"    [OpenRouter] modèles gratuits occupés (429): {busy}")
    return ""
