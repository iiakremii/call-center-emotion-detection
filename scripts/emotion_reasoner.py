"""
=============================================================
  Contextual Emotion Reasoner — XAI Layer
  PFE 2025 | Tunisian Call Center Emotion Analysis
=============================================================
Usage (standalone):
    python scripts/emotion_reasoner.py outputs/demo_report_<timestamp>.json

Usage (chained from llm_agent.py):
    from emotion_reasoner import run_emotion_reasoning
    reasoning_result = run_emotion_reasoning(report_path)

What this module does:
  - Reads the JSON report produced by demo.py
  - Selects "priority" segments (high stress, complaint, emotion shift) → Qwen XAI
  - Maps remaining segments via deterministic rule_based_emotion()
  - Ambiguous rule-based results (confidence < 0.60) → Qwen fallback
  - Skipped/short segments → neutral, included in timeline
  - Produces a call-level emotion narrative
  - Saves an enriched JSON: outputs/reasoned_<original_report_name>

Changelog v1.2:
  - NEW: rule_based_emotion() — deterministic mapper for non-priority segments.
    Covers all coarse×prosody×NLI combinations; returns (fine_emotion, confidence).
  - NEW: sanitize_transcript() — escapes quotes and special chars before prompt
    injection, fixing the segment 40 JSON parse failure.
  - NEW: normalize_prosodic_evidence() — coerces dict or string from Qwen into
    a consistent string so downstream code never crashes on type mismatch.
  - NEW: Hybrid pipeline — priority segments (up to 12) get full Qwen XAI;
    non-priority segments get rule_based_emotion(); ambiguous rule-based results
    (confidence < 0.60) are escalated to Qwen.
  - NEW: full_timeline — top-level list covering ALL segments in chronological
    order with label_method field ("qwen" | "rule_based" | "skipped").
  - NEW: reasoned_segments preserved for backward compatibility with llm_agent.py
    (Qwen-only segments, same schema as v1.1).
  - NEW: Narrative prompt samples full_timeline (every ~10th segment) instead of
    only the 12 reasoned segments.
  - NEW: Output JSON includes segments_total, segments_in_timeline, segments_qwen,
    segments_rules, segments_skipped, label_method_counts.
  - INHERITED from v1.1: taxonomy echo guard, lexical evidence validation,
    neutral/satisfaction affirmation rules, peak stress anchor in narrative.
=============================================================
"""

import os
import re
import sys
import json
import time
import datetime
import requests

# ── Paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUTPUTS_DIR  = os.path.join(PROJECT_ROOT, "outputs")

# ── Ollama config ──────────────────────────────────────────────────────────────
OLLAMA_URL   = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:3b"

# ── Emotion taxonomy — zero-shot, no training needed ──────────────────────────
EMOTION_TAXONOMY = {
    "frustration":  "Client bloqué dans son objectif, répétition du problème, ton tendu mais contrôlé",
    "anger":        "Client accusateur, ton élevé, langage direct et confrontationnel, stress prosodique élevé",
    "resignation":  "Client qui abandonne, énergie basse, ton plat, acceptation forcée",
    "anxiety":      "Client incertain, questions multiples, hésitation, peur des conséquences",
    "satisfaction": "Problème résolu ou partiellement résolu, ton positif, expressions de remerciement",
    "neutral":      "Échange informationnel, aucune charge émotionnelle notable",
}

# ── Segment selection thresholds ───────────────────────────────────────────────
STRESS_THRESHOLD      = 0.55   # segments above this are always notable
NLI_THRESHOLD         = 0.45   # NLI complaint score above this → notable
CONFIDENCE_THRESHOLD  = 0.80   # low-confidence TuniBERT + high stress → notable
MAX_SEGMENTS          = 12     # cap Qwen calls for RTX 3050 Ti
MIN_WORDS             = 4      # skip segments too short to reason about
RULE_AMBIG_THRESHOLD  = 0.60   # rule-based confidence below this → escalate to Qwen

# ── Taxonomy echo detection ────────────────────────────────────────────────────
_TAXONOMY_PHRASES = [
    phrase.strip().lower()
    for desc in EMOTION_TAXONOMY.values()
    for phrase in desc.split(",")
]


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — TERMINAL UI
# ══════════════════════════════════════════════════════════════════════════════

COLORS = {
    "reset":   "\033[0m",
    "bold":    "\033[1m",
    "cyan":    "\033[96m",
    "green":   "\033[92m",
    "yellow":  "\033[93m",
    "red":     "\033[91m",
    "magenta": "\033[95m",
    "white":   "\033[97m",
    "gray":    "\033[90m",
}

def c(text, color):
    return f"{COLORS.get(color, '')}{text}{COLORS['reset']}"

def section(title):
    print()
    print(c(f"▶  {title}", "bold"))
    print(c("─" * 50, "gray"))

def info(msg):    print(c(f"   {msg}", "white"))
def success(msg): print(c(f"   ✔  {msg}", "green"))
def warn(msg):    print(c(f"   ⚠  {msg}", "yellow"))
def error(msg):   print(c(f"   ✘  {msg}", "red"))
def step(msg):    print(c(f"   →  {msg}", "cyan"))


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — OLLAMA INTERFACE
# ══════════════════════════════════════════════════════════════════════════════

def call_ollama(prompt: str, max_tokens: int = 300) -> str:
    # Name kept for compatibility. Delegates to the pluggable provider (Ollama/Qwen by default;
    # Gemini/OpenRouter if LLM_PROVIDER is set). temperature=0.2 as before for the XAI layer.
    import llm_provider
    return llm_provider.generate(prompt, max_tokens=max_tokens, temperature=0.2, top_p=0.9)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — INPUT SANITIZATION  (NEW v1.2)
# ══════════════════════════════════════════════════════════════════════════════

def sanitize_transcript(text: str) -> str:
    """
    Escape characters in transcript text that would break Qwen's JSON output.

    Root cause of segment 40 parse failure: transcript contained unescaped
    double-quotes and backslashes that Qwen embedded raw into its JSON string
    value, producing malformed JSON.

    Escapes applied (in order):
      1. Backslash → \\\\ (must be first to avoid double-escaping)
      2. Double-quote → \\"
      3. Newline / carriage return → space (JSON strings cannot contain raw newlines)
      4. Tab → space
      5. Control characters (U+0000–U+001F) → stripped

    Returns the sanitized string, or empty string if input is None/empty.
    """
    if not text:
        return ""
    text = str(text)
    text = text.replace("\\", "\\\\")
    text = text.replace('"', '\\"')
    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    # Strip remaining ASCII control characters
    text = "".join(ch for ch in text if ord(ch) >= 0x20 or ch == " ")
    return text.strip()


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — RULE-BASED EMOTION MAPPER  (NEW v1.2)
# ══════════════════════════════════════════════════════════════════════════════

def rule_based_emotion(seg: dict) -> tuple:
    """
    Deterministic fine-grained emotion mapper for non-priority segments.

    Decision table (coarse × prosody_hint × nli_score × stress_score):

    coarse      | prosody_hint          | extra condition      | → emotion      | conf
    ------------|-----------------------|----------------------|----------------|-----
    Positive    | any                   | any                  | satisfaction   | 0.85
    Negative    | Angry/Stressed        | stress ≥ 0.70        | anger          | 0.85
    Negative    | Angry/Stressed        | stress < 0.70        | frustration    | 0.80
    Negative    | Frustrated            | any                  | frustration    | 0.85
    Negative    | Flat/Low/Calm/Neutral | any                  | resignation    | 0.80
    Negative    | any                   | nli < 0.30           | anxiety        | 0.70
    Neutral     | Frustrated            | stress ≥ 0.55        | frustration    | 0.75
    Neutral     | Angry/Stressed        | stress ≥ 0.65        | → Qwen         | 0.55 (ambiguous)
    Neutral     | any                   | stress < 0.55, nli < 0.30 | neutral   | 0.88
    (fallback)  | any                   | any                  | neutral        | 0.70

    Returns:
        (fine_emotion: str, confidence: float)
        confidence < RULE_AMBIG_THRESHOLD (0.60) signals "escalate to Qwen".
    """
    coarse  = seg.get("final_emotion", "Neutral")
    hint    = seg.get("prosody_hint", "Unknown")
    stress  = seg.get("stress_score", 0.0)
    nli     = seg.get("nli_complaint_score", 0.0)

    STRESSED = {"Angry/Stressed"}
    FRUSTRATED = {"Frustrated"}
    CALM = {"Calm/Neutral", "Neutral", "Flat", "Low"}

    if coarse == "Positive":
        return "satisfaction", 0.85

    if coarse == "Negative":
        if hint in STRESSED:
            if stress >= 0.70:
                return "anger", 0.85
            else:
                return "frustration", 0.80
        if hint in FRUSTRATED:
            return "frustration", 0.85
        if hint in CALM:
            return "resignation", 0.80
        # Negative but calm + low NLI → anxiety (uncertainty, not hostility)
        if nli < 0.30:
            return "anxiety", 0.70
        return "frustration", 0.72  # generic negative fallback

    if coarse == "Neutral":
        if hint in FRUSTRATED and stress >= 0.55:
            return "frustration", 0.75
        if hint in STRESSED and stress >= 0.65:
            # Genuinely ambiguous — signal escalation to Qwen
            return "neutral", 0.55
        if stress < 0.55 and nli < 0.30:
            return "neutral", 0.88
        return "neutral", 0.65  # mild ambiguity but not worth Qwen call

    # Fallback
    return "neutral", 0.70


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — SEGMENT SELECTION
# ══════════════════════════════════════════════════════════════════════════════

def select_priority_segments(segments: list) -> tuple:
    """
    Split segments into priority (→ Qwen) and non-priority (→ rule-based).

    Priority criteria (any one is sufficient):
      1. High stress score (≥ STRESS_THRESHOLD)
      2. High NLI complaint score (≥ NLI_THRESHOLD)
      3. Emotion shift from previous segment
      4. Low TuniBERT confidence on a non-neutral result
      5. First and last active segments (call bookends)

    Priority list is capped at MAX_SEGMENTS.

    Returns:
        priority_ids: set of segment indices that are priority
        active: list of all active (non-skipped, sufficient words) segments
    """
    active = [
        s for s in segments
        if not s.get("skipped", False)
        and len((s.get("asr_transcript") or "").split()) >= MIN_WORDS
    ]

    if not active:
        return set(), active

    scored = []
    prev_emotion = None

    for i, seg in enumerate(active):
        score   = 0
        stress  = seg.get("stress_score", 0.0)
        nli     = seg.get("nli_complaint_score", 0.0)
        conf    = seg.get("tunibert_confidence") or 1.0
        emotion = seg.get("final_emotion", "Neutral")

        if stress >= STRESS_THRESHOLD:
            score += 3
        if nli >= NLI_THRESHOLD:
            score += 2
        if prev_emotion and emotion != prev_emotion:
            score += 2
        if conf < CONFIDENCE_THRESHOLD and emotion != "Neutral":
            score += 1
        if i == 0 or i == len(active) - 1:
            score += 1

        scored.append((score, i, seg))
        prev_emotion = emotion

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:MAX_SEGMENTS]
    priority_ids = {seg.get("segment") for (_, _, seg) in top}

    return priority_ids, active


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — EVIDENCE BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def build_evidence(seg: dict) -> dict:
    prosody   = seg.get("prosody_features", {})
    stress    = seg.get("stress_score", 0.0)
    hint      = seg.get("prosody_hint", "Unknown")
    rate      = prosody.get("speaking_rate", 0.0)
    pitch_std = prosody.get("pitch_std", 0.0)
    energy_db = prosody.get("energy_db_mean", -50.0)
    nli       = seg.get("nli_complaint_score", 0.0)
    conf      = seg.get("tunibert_confidence") or 0.0

    rate_desc = (
        "débit vocal rapide (tension)" if rate > 1.5 else
        "débit vocal lent (hésitation ou résignation)" if rate < 0.5 else
        "débit vocal modéré"
    )
    pitch_desc = (
        "variation de hauteur élevée (instabilité émotionnelle)" if pitch_std > 80 else
        "variation de hauteur modérée" if pitch_std > 40 else
        "hauteur vocale stable"
    )
    energy_desc = (
        "volume élevé (intensité émotionnelle)" if energy_db > -30 else
        "volume modéré" if energy_db > -40 else
        "volume faible (résignation ou calme)"
    )

    return {
        "coarse_emotion": seg.get("final_emotion", "Neutral"),
        "tunibert_label": seg.get("tunibert_label", "N/A"),
        "tunibert_conf":  f"{conf:.0%}",
        "fusion_rule":    seg.get("fusion_rule", "default"),
        "stress_score":   f"{stress:.2f}/1.00",
        "prosody_hint":   hint,
        "nli_complaint":  f"{nli:.2f}" if nli > 0 else "non détecté",
        "rate_desc":      rate_desc,
        "pitch_desc":     pitch_desc,
        "energy_desc":    energy_desc,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 7 — PROSODIC EVIDENCE NORMALIZER  (NEW v1.2)
# ══════════════════════════════════════════════════════════════════════════════

def normalize_prosodic_evidence(raw) -> str:
    """
    Coerce the prosodic_evidence field returned by Qwen into a plain string.

    Qwen 2.5:3b sometimes returns this field as a dict (e.g. when it confuses
    the field with the evidence builder's dict structure) and sometimes as a
    proper string. This normalizer ensures downstream code always receives str.

    Conversion rules:
      - str  → returned as-is (strip whitespace)
      - dict → formatted as "key: value" pairs joined by "; "
      - list → joined by "; "
      - None / other → empty string
    """
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, dict):
        parts = []
        for k, v in raw.items():
            parts.append(f"{k}: {v}")
        return "; ".join(parts)
    if isinstance(raw, list):
        return "; ".join(str(item) for item in raw)
    return ""


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 8 — PER-SEGMENT REASONING PROMPT
# ══════════════════════════════════════════════════════════════════════════════

def build_segment_prompt(seg: dict, evidence: dict, call_context: str) -> str:
    """
    Build the Qwen prompt for a single segment.
    Uses sanitize_transcript() on the transcript before embedding (v1.2).
    Taxonomy labels and descriptions are kept separate (v1.1 bug fix).
    Segment transcript is wrapped in ###TRANSCRIPTION_DEBUT### delimiter
    to prevent Qwen from confusing call context lines with the segment text.
    """
    taxonomy_labels = "\n".join(
        f"  - {label}" for label in EMOTION_TAXONOMY.keys()
    )
    taxonomy_guide = "\n".join(
        f"  {label}: {desc}"
        for label, desc in EMOTION_TAXONOMY.items()
    )

    safe_transcript = sanitize_transcript(seg.get("asr_transcript", ""))

    prompt = f"""Tu es un système expert d'analyse émotionnelle pour centres d'appels tunisiens.
Tu analyses des transcriptions en dialecte tunisien (darija) mélangé avec du français.

CONTEXTE DE L'APPEL:
{call_context}

SEGMENT À ANALYSER:
Temps: {seg.get('time_start', 0):.0f}s - {seg.get('time_end', 0):.0f}s

###TRANSCRIPTION_DEBUT###
{safe_transcript}
###TRANSCRIPTION_FIN###

DONNÉES MESURÉES (obligatoire — ne pas ignorer):
- Émotion détectée (TuniBERT): {evidence['tunibert_label']} (confiance: {evidence['tunibert_conf']})
- Score stress prosodique: {evidence['stress_score']}
- Signal prosodique: {evidence['prosody_hint']}
- Score plainte NLI: {evidence['nli_complaint']}
- {evidence['rate_desc']}
- {evidence['pitch_desc']}
- {evidence['energy_desc']}
- Règle de fusion appliquée: {evidence['fusion_rule']}

CHOIX D'ÉMOTION (choisir UNE seule parmi ces 6 labels exacts):
{taxonomy_labels}

GUIDE DE RÉFÉRENCE — NE PAS CITER DANS LA RÉPONSE:
{taxonomy_guide}

RÈGLES IMPÉRATIVES:
1. Le champ "lexical_evidence" doit OBLIGATOIREMENT citer ou paraphraser un mot,
   une expression ou une phrase extraite UNIQUEMENT du texte entre ###TRANSCRIPTION_DEBUT###
   et ###TRANSCRIPTION_FIN### ci-dessus.
   Il est INTERDIT de citer le contexte de l'appel ou le guide de référence dans ce champ.
   Si la transcription ne contient pas de cue lexical clair, écris "aucun cue lexical clair".
2. "neutral" et "satisfaction" sont des réponses valides et souvent correctes.
   Ne choisis "anger" ou "frustration" que si la transcription contient un indice
   lexical concret (accusation directe, plainte explicite, ton revendicatif).
3. Si ton inférence diverge de l'émotion TuniBERT, note-le dans "reasoning"
   et explique pourquoi les données te poussent à diverger.
4. Évalue la confiance honnêtement : utilise "faible" si les indices sont ambigus.
5. Réponds UNIQUEMENT en JSON valide, sans texte avant ou après.

FORMAT DE RÉPONSE (JSON strict):
{{
  "inferred_emotion": "<un des 6 labels exacts>",
  "confidence": "<haute|moyenne|faible>",
  "lexical_evidence": "<citation ou paraphrase tirée UNIQUEMENT de la transcription ci-dessus>",
  "prosodic_evidence": "<données mesurées qui confirment>",
  "reasoning": "<justification en français, 1-2 phrases, citant la transcription ET les données>"
}}"""
    return prompt


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 9 — CALL NARRATIVE PROMPT
# ══════════════════════════════════════════════════════════════════════════════

def build_narrative_prompt(full_timeline: list, summary: dict, call_context: str) -> str:
    """
    Build the narrative prompt sampling full_timeline (every ~10th segment).
    This gives Qwen a representative arc of the whole call, not just 12 segments.
    Peak stress is computed from full_timeline for accuracy.
    """
    # Sample every ~10th entry, but always include first and last
    n = len(full_timeline)
    if n == 0:
        sampled = []
    elif n <= 20:
        sampled = full_timeline
    else:
        step_size = max(n // 10, 1)
        indices = list(range(0, n, step_size))
        if (n - 1) not in indices:
            indices.append(n - 1)
        sampled = [full_timeline[i] for i in indices]

    emotion_sequence = []
    for entry in sampled:
        t  = entry.get("time_start", 0)
        em = entry.get("inferred_emotion", "neutral")
        method = entry.get("label_method", "")
        emotion_sequence.append(f"  {t:.0f}s: {em} [{method}]")

    arc = summary.get("stress_arc", {})
    arc_str = (
        f"début={arc.get('start', 0):.2f} → "
        f"milieu={arc.get('middle', 0):.2f} → "
        f"fin={arc.get('end', 0):.2f}"
    )

    # Find actual peak-stress entry in the full timeline
    active_entries = [e for e in full_timeline if e.get("label_method") != "skipped"]
    if active_entries:
        peak = max(active_entries, key=lambda s: s.get("stress_score", 0.0))
        peak_str = (
            f"Segment le plus stressant: t={peak['time_start']:.0f}s "
            f"(stress={peak['stress_score']:.2f}, émotion={peak.get('inferred_emotion', '?')})"
        )
    else:
        peak_str = "Aucun segment de pic identifié."

    sequence_str = "\n".join(emotion_sequence) if emotion_sequence else "  (aucun segment analysé)"

    prompt = f"""Tu es un système expert d'analyse émotionnelle pour centres d'appels tunisiens.

CONTEXTE DE L'APPEL:
{call_context}

SÉQUENCE ÉMOTIONNELLE DÉTECTÉE (échantillon représentatif):
{sequence_str}

MÉTRIQUES GLOBALES:
- Émotion dominante: {summary.get('dominant_emotion', 'N/A')}
- Arc de stress: {arc_str}
- {peak_str}
- Escalade de stress: {'oui' if summary.get('stress_escalation') else 'non'}
- Répartition: Positif={summary.get('emotion_counts', {}).get('Positive', 0)} | Neutre={summary.get('emotion_counts', {}).get('Neutral', 0)} | Négatif={summary.get('emotion_counts', {}).get('Negative', 0)} segments

INSTRUCTIONS:
Rédige une narration émotionnelle de l'appel en 3-4 phrases en français.
Décris: (1) l'état émotionnel initial, (2) l'évolution durant l'appel,
(3) le moment de stress maximal (cite le timestamp et le score exacts fournis ci-dessus),
(4) l'état final.
Base-toi UNIQUEMENT sur les données fournies. Sois précis et factuel.
Réponds avec le texte narratif directement, sans JSON, sans titre."""

    return prompt


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 10 — JSON PARSER (robust)
# ══════════════════════════════════════════════════════════════════════════════

# The reasoning/evidence fields are shown in the (French) UI — quoted Arabic transcript
# snippets are stripped deterministically, whatever the LLM was instructed to do.
_ARABIC_QUOTED = re.compile(r"""\s*[|—–:-]?\s*['«"“][^'"«»“”]*[؀-ۿ][^'"«»“”]*['»"”]""")
_ARABIC_RUN = re.compile(r'[؀-ۿ][؀-ۿ\s،؟؛]*')


def strip_arabic(text: str) -> str:
    if not text:
        return text
    out = _ARABIC_QUOTED.sub("", str(text))
    out = _ARABIC_RUN.sub("", out)
    out = re.sub(r'\s+([,;.!?])', r'\1', out)
    out = re.sub(r'[ \t]{2,}', ' ', out)
    return out.strip()


def parse_reasoning_json(raw_text: str, seg_idx: int) -> dict:
    if not raw_text:
        return _fallback_reasoning(seg_idx, "réponse vide")

    text = raw_text.strip()
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            if part.startswith("{"):
                text = part
                break

    start = text.find("{")
    end   = text.rfind("}")
    if start == -1 or end == -1:
        return _fallback_reasoning(seg_idx, "JSON non trouvé dans la réponse")

    try:
        parsed = json.loads(text[start:end+1])

        valid_emotions = set(EMOTION_TAXONOMY.keys())
        emotion = parsed.get("inferred_emotion", "neutral").lower().strip()
        if emotion not in valid_emotions:
            for valid in valid_emotions:
                if valid in emotion or emotion in valid:
                    emotion = valid
                    break
            else:
                emotion = "neutral"

        return {
            "inferred_emotion":  emotion,
            "confidence":        parsed.get("confidence", "faible"),
            "lexical_evidence":  strip_arabic(parsed.get("lexical_evidence", "")),
            "prosodic_evidence": normalize_prosodic_evidence(parsed.get("prosodic_evidence", "")),
            "reasoning":         strip_arabic(parsed.get("reasoning", "")),
        }

    except json.JSONDecodeError as e:
        return _fallback_reasoning(seg_idx, f"JSON invalide: {e}")


def _fallback_reasoning(seg_idx: int, reason: str) -> dict:
    warn(f"Segment {seg_idx}: parsing échoué ({reason}) — fallback appliqué")
    return {
        "inferred_emotion":  "neutral",
        "confidence":        "faible",
        "lexical_evidence":  "",
        "prosodic_evidence": "",
        "reasoning":         f"Analyse indisponible ({reason})",
    }


def validate_lexical_evidence(parsed: dict, seg_idx: int) -> dict:
    """Detect taxonomy echo in lexical_evidence and replace with fallback."""
    evidence = parsed.get("lexical_evidence", "").lower().strip()
    if not evidence:
        return parsed

    for phrase in _TAXONOMY_PHRASES:
        if len(phrase) > 10 and phrase in evidence:
            warn(
                f"Segment {seg_idx}: lexical_evidence contient du texte de la taxonomie "
                f"('{phrase[:40]}') — remplacé par fallback."
            )
            parsed = dict(parsed)
            parsed["lexical_evidence"] = "[cue lexical non extrait — voir transcription brute]"
            parsed["confidence"] = "faible"
            break

    return parsed


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 11 — CALL CONTEXT EXTRACTOR
# ══════════════════════════════════════════════════════════════════════════════

def extract_call_context(report: dict) -> str:
    segments = report.get("segments", [])
    excerpts = []
    for seg in segments:
        if seg.get("skipped"):
            continue
        txt = (seg.get("asr_transcript") or "").strip()
        if txt and len(txt.split()) >= 3:
            excerpts.append(txt)
        if len(excerpts) >= 3:
            break

    summary    = report.get("summary", {})
    dominant   = summary.get("dominant_emotion", "N/A")
    n_seg      = summary.get("active_segments", 0)
    avg_stress = summary.get("avg_stress", 0.0)

    context_parts = [
        f"Appel centre d'appel tunisien — {n_seg} segments analysés.",
        f"Émotion dominante: {dominant} | Stress moyen: {avg_stress:.2f}/1.00",
    ]
    if excerpts:
        context_parts.append(
            "Début de l'appel (transcriptions initiales):\n" +
            "\n".join(f"  • {e}" for e in excerpts)
        )

    return "\n".join(context_parts)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 12 — QWEN CALL HELPER
# ══════════════════════════════════════════════════════════════════════════════

def run_qwen_on_segment(seg: dict, call_context: str) -> dict:
    """
    Run full Qwen XAI reasoning on a single segment.
    Returns a flat dict with all inferred fields.
    """
    seg_num    = seg.get("segment", 0)
    transcript = seg.get("asr_transcript", "")
    t_start    = seg.get("time_start", 0)
    t_end      = seg.get("time_end", 0)

    step(f"Segment {seg_num} [{t_start:.0f}s-{t_end:.0f}s] → Qwen XAI")
    info(f"Transcription: {transcript[:80]}{'...' if len(transcript) > 80 else ''}")

    evidence = build_evidence(seg)
    prompt   = build_segment_prompt(seg, evidence, call_context)
    raw      = call_ollama(prompt, max_tokens=300)
    parsed   = parse_reasoning_json(raw, seg_num)
    parsed   = validate_lexical_evidence(parsed, seg_num)

    em_color = {
        "frustration": "yellow", "anger": "red", "resignation": "gray",
        "anxiety": "magenta", "satisfaction": "green", "neutral": "cyan",
    }.get(parsed["inferred_emotion"], "white")

    print(c(
        f"   → Émotion affinée: {parsed['inferred_emotion'].upper()} "
        f"(confiance: {parsed['confidence']})",
        em_color
    ))
    if parsed["reasoning"]:
        print(c(f"   → {parsed['reasoning']}", "white"))

    return parsed


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 13 — MAIN REASONING LOOP  (v1.2 hybrid pipeline)
# ══════════════════════════════════════════════════════════════════════════════

def run_emotion_reasoning(report_path: str) -> str:
    """
    Main entry point. Reads a demo.py JSON report, runs the v1.2 hybrid
    emotion reasoning pipeline, saves enriched report.

    Pipeline:
      1. Select priority segments → Qwen XAI (up to MAX_SEGMENTS)
      2. Non-priority active segments → rule_based_emotion()
         2a. Ambiguous rule-based (conf < RULE_AMBIG_THRESHOLD) → Qwen fallback
      3. Skipped / too-short segments → neutral entry in timeline
      4. Assemble full_timeline (all segments, chronological)
      5. Generate narrative from full_timeline sample
      6. Save enriched JSON

    Returns the path to the saved reasoned report.
    """
    section("Contextual Emotion Reasoning (XAI Layer v1.2)")

    # ── Load report ────────────────────────────────────────────────────────────
    try:
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
    except Exception as e:
        error(f"Impossible de lire le rapport: {e}")
        return ""

    segments = report.get("segments", [])
    summary  = report.get("summary", {})

    if not segments:
        warn("Aucun segment trouvé dans le rapport.")
        return ""

    # ── Build call context ─────────────────────────────────────────────────────
    call_context = extract_call_context(report)
    step(f"Contexte extrait — {summary.get('active_segments', 0)} segments actifs")

    # ── Select priority segments ───────────────────────────────────────────────
    priority_ids, active_segments = select_priority_segments(segments)
    active_set = {s.get("segment") for s in active_segments}

    step(f"{len(priority_ids)} segments prioritaires (Qwen) sur {len(segments)} total")

    # ── Build a lookup from segment number to segment dict ─────────────────────
    seg_by_num = {s.get("segment"): s for s in segments}

    # ── Process all segments ───────────────────────────────────────────────────
    section("Analyse hybride des segments")

    full_timeline    = []   # all segments, ordered
    reasoned_segments = []  # Qwen-only, for backward compat

    qwen_count  = 0
    rule_count  = 0
    skip_count  = 0

    for seg_num in sorted(seg_by_num.keys()):
        seg = seg_by_num[seg_num]

        # ── Skipped segment ────────────────────────────────────────────────────
        if seg.get("skipped", False):
            entry = {
                "segment":          seg_num,
                "time_start":       seg.get("time_start", 0),
                "time_end":         seg.get("time_end", 0),
                "asr_transcript":   "",
                "coarse_emotion":   "Neutral",
                "inferred_emotion": "neutral",
                "confidence":       "haute",
                "stress_score":     0.0,
                "prosody_hint":     "Unknown",
                "nli_complaint_score": 0.0,
                "label_method":     "skipped",
                "reasoning":        "Segment silencieux — ignoré.",
            }
            full_timeline.append(entry)
            skip_count += 1
            continue

        # ── Too-short segment (not in active list) ─────────────────────────────
        word_count = len((seg.get("asr_transcript") or "").split())
        if seg_num not in active_set:
            entry = {
                "segment":          seg_num,
                "time_start":       seg.get("time_start", 0),
                "time_end":         seg.get("time_end", 0),
                "asr_transcript":   seg.get("asr_transcript", ""),
                "coarse_emotion":   seg.get("final_emotion", "Neutral"),
                "inferred_emotion": "neutral",
                "confidence":       "haute",
                "stress_score":     seg.get("stress_score", 0.0),
                "prosody_hint":     seg.get("prosody_hint", "Unknown"),
                "nli_complaint_score": seg.get("nli_complaint_score", 0.0),
                "label_method":     "skipped",
                "reasoning":        f"Transcription trop courte ({word_count} mots) — neutre par défaut.",
            }
            full_timeline.append(entry)
            skip_count += 1
            continue

        # ── Priority segment → Qwen XAI ────────────────────────────────────────
        if seg_num in priority_ids:
            print()
            parsed = run_qwen_on_segment(seg, call_context)
            qwen_count += 1

            entry = {
                "segment":             seg_num,
                "time_start":          seg.get("time_start", 0),
                "time_end":            seg.get("time_end", 0),
                "asr_transcript":      seg.get("asr_transcript", ""),
                "coarse_emotion":      seg.get("final_emotion", "Neutral"),
                "stress_score":        seg.get("stress_score", 0.0),
                "prosody_hint":        seg.get("prosody_hint", "Unknown"),
                "nli_complaint_score": seg.get("nli_complaint_score", 0.0),
                "selection_reasons":   [],
                "inferred_emotion":    parsed["inferred_emotion"],
                "confidence":          parsed["confidence"],
                "lexical_evidence":    parsed["lexical_evidence"],
                "prosodic_evidence":   parsed["prosodic_evidence"],
                "reasoning":           parsed["reasoning"],
                "label_method":        "qwen",
            }
            full_timeline.append(entry)
            reasoned_segments.append(entry)
            continue

        # ── Non-priority active segment → rule-based ───────────────────────────
        fine_emotion, rb_conf = rule_based_emotion(seg)

        if rb_conf < RULE_AMBIG_THRESHOLD:
            # Ambiguous → escalate to Qwen
            print()
            step(f"Segment {seg_num} [{seg.get('time_start', 0):.0f}s] → escalade Qwen (conf={rb_conf:.2f})")
            parsed = run_qwen_on_segment(seg, call_context)
            qwen_count += 1

            entry = {
                "segment":             seg_num,
                "time_start":          seg.get("time_start", 0),
                "time_end":            seg.get("time_end", 0),
                "asr_transcript":      seg.get("asr_transcript", ""),
                "coarse_emotion":      seg.get("final_emotion", "Neutral"),
                "stress_score":        seg.get("stress_score", 0.0),
                "prosody_hint":        seg.get("prosody_hint", "Unknown"),
                "nli_complaint_score": seg.get("nli_complaint_score", 0.0),
                "selection_reasons":   ["escalade_ambigüité_règle"],
                "inferred_emotion":    parsed["inferred_emotion"],
                "confidence":          parsed["confidence"],
                "lexical_evidence":    parsed["lexical_evidence"],
                "prosodic_evidence":   parsed["prosodic_evidence"],
                "reasoning":           parsed["reasoning"],
                "label_method":        "qwen_escalated",
            }
        else:
            # Clean rule-based result
            conf_label = "haute" if rb_conf >= 0.80 else "moyenne" if rb_conf >= 0.65 else "faible"
            entry = {
                "segment":             seg_num,
                "time_start":          seg.get("time_start", 0),
                "time_end":            seg.get("time_end", 0),
                "asr_transcript":      seg.get("asr_transcript", ""),
                "coarse_emotion":      seg.get("final_emotion", "Neutral"),
                "stress_score":        seg.get("stress_score", 0.0),
                "prosody_hint":        seg.get("prosody_hint", "Unknown"),
                "nli_complaint_score": seg.get("nli_complaint_score", 0.0),
                "inferred_emotion":    fine_emotion,
                "confidence":          conf_label,
                "lexical_evidence":    "",
                "prosodic_evidence":   f"stress={seg.get('stress_score', 0):.2f}, hint={seg.get('prosody_hint', 'Unknown')}",
                "reasoning":           f"Règle déterministe: {seg.get('final_emotion', 'Neutral')} × {seg.get('prosody_hint', 'Unknown')} → {fine_emotion} (conf={rb_conf:.2f})",
                "label_method":        "rule_based",
            }
            rule_count += 1

        full_timeline.append(entry)

    # Sort full_timeline by segment number (should already be in order but be safe)
    full_timeline.sort(key=lambda e: e.get("segment", 0))

    # ── Call-level narrative ───────────────────────────────────────────────────
    section("Narration émotionnelle de l'appel")
    step("Génération de la narration globale (depuis la timeline complète)...")

    narrative_prompt = build_narrative_prompt(full_timeline, summary, call_context)
    narrative        = call_ollama(narrative_prompt, max_tokens=200)

    if narrative:
        print()
        info(narrative)
    else:
        narrative = "Narration indisponible (Ollama non accessible)."
        warn(narrative)

    # ── Fine-grained emotion distribution ─────────────────────────────────────
    fine_counts = {}
    label_method_counts = {"qwen": 0, "qwen_escalated": 0, "rule_based": 0, "skipped": 0}

    for entry in full_timeline:
        if entry.get("label_method") != "skipped":
            em = entry["inferred_emotion"]
            fine_counts[em] = fine_counts.get(em, 0) + 1
        method = entry.get("label_method", "rule_based")
        if method in label_method_counts:
            label_method_counts[method] += 1

    # ── Build output ───────────────────────────────────────────────────────────
    output = {
        "generated_at":       datetime.datetime.now().isoformat(),
        "source_report":      report_path,
        "source_file":        report.get("source_file", ""),
        "model_used":         __import__("llm_provider").active_label(),
        "xai_layer":          "emotion_reasoner v1.2",
        # Coverage stats
        "segments_total":     len(segments),
        "segments_in_timeline": len(full_timeline),
        "segments_qwen":      qwen_count,
        "segments_rules":     rule_count,
        "segments_skipped":   skip_count,
        "label_method_counts": label_method_counts,
        # Content
        "call_context":       call_context,
        "emotion_narrative":  narrative,
        "fine_emotion_counts": fine_counts,
        "coarse_summary":     summary,
        # Full timeline (all segments)
        "full_timeline":      full_timeline,
        # Backward compat — Qwen-only segments (same schema as v1.1 reasoned_segments)
        "reasoned_segments":  reasoned_segments,
    }

    # ── Save ───────────────────────────────────────────────────────────────────
    base_name    = os.path.basename(report_path).replace("demo_report_", "").replace("full_analysis_", "")
    out_filename = f"reasoned_{base_name}"
    out_path     = os.path.join(OUTPUTS_DIR, out_filename)

    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        section("Rapport de raisonnement sauvegardé")
        success(f"{out_path}")
    except Exception as e:
        error(f"Impossible de sauvegarder: {e}")
        return ""

    # ── Terminal summary ───────────────────────────────────────────────────────
    section("Résumé pipeline v1.2")
    info(f"Timeline complète: {len(full_timeline)}/{len(segments)} segments")
    info(f"Qwen (prioritaires): {qwen_count} | Règle déterministe: {rule_count} | Ignorés: {skip_count}")
    print()

    section("Distribution des émotions affinées")
    for emotion, count in sorted(fine_counts.items(), key=lambda x: -x[1]):
        color = {
            "frustration": "yellow", "anger": "red", "resignation": "gray",
            "anxiety": "magenta", "satisfaction": "green", "neutral": "cyan",
        }.get(emotion, "white")
        print(c(f"   {emotion:<15} {count:3d} segment(s)", color))

    return out_path


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 14 — STANDALONE ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print()
        print(c("Usage: python scripts/emotion_reasoner.py <path_to_report.json>", "cyan"))
        print()
        sys.exit(1)

    report_path = sys.argv[1]
    if not os.path.isfile(report_path):
        error(f"Fichier introuvable: {report_path}")
        sys.exit(1)

    result_path = run_emotion_reasoning(report_path)
    if result_path:
        print()
        print(c("═" * 62, "cyan"))
        success(f"Analyse terminée → {result_path}")
        print(c("═" * 62, "cyan"))
        print()
    else:
        sys.exit(1)