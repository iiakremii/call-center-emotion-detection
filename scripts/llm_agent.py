"""
llm_agent.py
Analyzes emotion detection demo reports using Qwen 2.5:3b via Ollama.
Generates a structured French report with:
  1. Per-segment analysis (grounded: must quote the transcript, or "pas de contenu")
  2. Overall call summary (topic + emotion evolution + measured peak moment)
  3. Recommendations for the supervisor
  4. XAI Contextual Emotion Reasoning (emotion_reasoner.py)
Agent evaluation is DISABLED — the pipeline analyzes the caller channel only, so there is
no agent audio to assess (running it made the model fabricate the agent's behaviour).
"""

import json
import re
import sys
import os
import time
import requests
from datetime import datetime

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:3b"

# ── Script directory (needed for emotion_reasoner import) ─────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _trim_text(text, max_chars):
    """Keep prompt payload compact to avoid token-limit truncation."""
    if not text:
        return ""
    text = str(text).strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n[...]"


# ─────────────────────────────────────────────
# 1. Load demo report
# ─────────────────────────────────────────────

def load_report(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_segments(report):
    """Extract all non-skipped segments from report."""
    segments = []
    if isinstance(report, list):
        raw = report
    elif "segments" in report:
        raw = report["segments"]
    else:
        raw = [v for k, v in report.items() if isinstance(v, dict) and "final_emotion" in v]

    for seg in raw:
        if isinstance(seg, dict) and not seg.get("skipped", False):
            segments.append(seg)

    segments.sort(key=lambda x: x.get("segment", 0))
    return segments


def get_transcript(seg):
    """
    FIX: demo.py saves transcripts as 'asr_transcript' in the JSON report.
    This helper checks both field names so llm_agent works with old and new reports.
    """
    return (
        seg.get("asr_transcript")
        or seg.get("transcript")
        or ""
    )


# ─────────────────────────────────────────────
# 2. Call Ollama
# ─────────────────────────────────────────────

def call_qwen(prompt, max_tokens=1024):
    # Delegates to the pluggable provider (Ollama/Qwen by default; Gemini/OpenRouter if
    # LLM_PROVIDER is set). temperature=0.0 → factual report, less invention.
    import llm_provider
    return llm_provider.generate(prompt, max_tokens=max_tokens, temperature=0.0, top_p=0.9)


# ─────────────────────────────────────────────
# 3. Tool 1 — Per-segment analysis
# ─────────────────────────────────────────────

def analyze_segments(segments):
    """Analyze only notable segments that actually have text to reason about.

    A segment is notable if it is Negative / high-stress / a fusion override AND has at
    least 4 words. The word gate matters: empty or near-silent segments (often selected
    for high stress alone) have nothing to analyze and previously forced the model to emit
    "pas de contenu" filler — or worse, to invent content (e.g. the greeting segment)."""
    def has_text(s):
        return len((get_transcript(s) or "").split()) >= 4

    notable = []
    for s in segments:
        if not has_text(s):
            continue
        is_negative    = s.get("final_emotion") == "Negative"
        is_high_stress = s.get("stress_score", 0) > 0.55
        is_override    = s.get("fusion_rule", "") not in ("rule7_both_neutral", "default", "")

        if is_negative or is_high_stress or is_override:
            notable.append(s)

    if not notable:
        notable = [s for s in segments if has_text(s)][:5]

    notable = notable[:5]

    segments_blocks = []
    for i, s in enumerate(notable, 1):
        t = get_transcript(s)
        if len(t) > 120:
            t = t[:120] + "..."

        block = f"""--- SEGMENT {i} (ID: {s.get('segment', 'N/A')} | Temps: {s.get('time_start', s.get('start', 0)):.1f}s) ---
Transcription tunisienne: "{t}"
Émotion finale: {s.get('final_emotion', 'N/A')} | Intensité: {s.get('intensity', 'N/A')}
Score stress: {s.get('stress_score', s.get('prosody', {}).get('tonal_stress_score', 0)):.2f}
Prosodie: {s.get('prosody_hint', s.get('prosody', {}).get('prosody_hint', 'N/A'))}
Règle fusion: {s.get('fusion_rule', 'N/A')}
"""
        segments_blocks.append(block)

    segments_text = "\n\n".join(segments_blocks)

    prompt = f"""Tu es un expert en analyse d'appels de centre d'appel tunisien. Tu maîtrises parfaitement la darija tunisienne (dialecte tunisien).

Tu dois analyser {len(notable)} segments d'appel ci-dessous. Chaque segment contient une transcription en arabe tunisien et ses données émotionnelles.

{segments_text}

INSTRUCTIONS CRITIQUES (respecte-les STRICTEMENT):
1. RÈGLE DE PREUVE — ton analyse de chaque segment doit s'appuyer UNIQUEMENT sur les mots
   réellement présents dans la transcription de CE segment.
2. INTERDICTION D'INVENTER — n'ajoute JAMAIS de salutation, de politesse, ni aucun fait
   absent du texte.
3. SEUIL DE REFUS — réponds EXACTEMENT "Pas de contenu exploitable." UNIQUEMENT si la
   transcription est vide ou fait moins de 3 mots. Sinon, même si le texte est bruité,
   analyse les mots réellement présents (un mot financier, une négation, une plainte...).
4. Ne copie pas la même phrase pour plusieurs segments.
5. Relie le CONTENU au STRESS et à la PROSODIE fournis, sans inventer de chiffres.
6. Indique le NIVEAU DE TENSION: faible / moyen / élevé.
7. Maximum 24 mots par ligne. Pas de traduction mot-à-mot.

FORMAT OBLIGATOIRE (un par ligne):
[Segment 1] Votre analyse fondée sur le texte (ou "Pas de contenu exploitable.")...
[Segment 2] ...
etc.

Réponds uniquement en français, avec une analyse distincte pour chaque segment:"""

    print(f"\n[1/4] Analyse de {len(notable)} segments notables...")
    return call_qwen(prompt, max_tokens=1000)


# ─────────────────────────────────────────────
# 4. Tool 2 — Overall call summary
# ─────────────────────────────────────────────

def summarize_call(segments, report):
    emotions    = [s.get("final_emotion", "") for s in segments]
    stresses    = [s.get("stress_score", s.get("prosody", {}).get("tonal_stress_score", 0)) for s in segments]
    transcripts = [get_transcript(s) for s in segments if get_transcript(s)]

    total = len(segments)
    neg   = emotions.count("Negative")
    pos   = emotions.count("Positive")
    neu   = emotions.count("Neutral")
    avg_stress = sum(stresses) / len(stresses) if stresses else 0
    max_stress = max(stresses) if stresses else 0

    duration = (
        report.get("call_duration")
        or report.get("duration")
        or (segments[-1].get("time_end") if segments else None)
        or (segments[-1].get("end") if segments else None)
    )
    if not duration:
        last_start = segments[-1].get("time_start", segments[-1].get("start", 0)) if segments else 0
        duration = last_start + 10

    third = max(1, total // 3)
    start_stress = sum(stresses[:third]) / third if stresses else 0
    end_stress   = sum(stresses[-third:]) / third if stresses else 0

    if end_stress > start_stress + 0.1:
        trend = "croissante (tension montante)"
    elif end_stress < start_stress - 0.1:
        trend = "décroissante (tension descendante)"
    else:
        trend = "stable"

    # Ground the "critical moment" in the actually-measured peak-stress segment instead of
    # letting the model guess it (it previously wrongly guessed "the end of the call").
    def _stress(s):
        return float(s.get("stress_score", s.get("prosody", {}).get("tonal_stress_score", 0)) or 0)
    if segments:
        peak_seg  = max(segments, key=_stress)
        peak_t    = peak_seg.get("time_start", peak_seg.get("start", 0))
        peak_text = (get_transcript(peak_seg) or "").strip()[:120] or "(transcription vide)"
        peak_line = f"t={peak_t:.0f}s — \"{peak_text}\" (stress {_stress(peak_seg):.2f})"
    else:
        peak_line = "non disponible"

    # Sample the most INFORMATIVE transcripts (negative / high-stress / longer) for topic
    # detection — the first segments are usually just the greeting, which led the model to
    # answer "sujet incertain" while the real topic sat in the high-stress segments.
    informative = sorted(
        [s for s in segments if get_transcript(s)],
        key=lambda s: (s.get("final_emotion") == "Negative", _stress(s), len(get_transcript(s))),
        reverse=True,
    )
    sample = [get_transcript(s) for s in informative[:12]] or transcripts[:10]
    full_transcript = " | ".join(sample)

    prompt = f"""Tu es un expert en analyse d'appels de centre d'appel tunisien.

Données globales de l'appel:
- Durée: {duration:.0f} secondes
- Segments analysés: {total}
- Répartition émotionnelle: {neg} négatifs ({neg/total*100:.0f}%), {pos} positifs ({pos/total*100:.0f}%), {neu} neutres ({neu/total*100:.0f}%)
- Stress moyen: {avg_stress:.2f}/1.0
- Stress maximum: {max_stress:.2f}/1.0
- Tendance du stress: {trend} (début: {start_stress:.2f} → fin: {end_stress:.2f})
- MOMENT DE STRESS MAXIMAL MESURÉ (à utiliser tel quel pour la question 3): {peak_line}

Extraits de transcription (arabe tunisien) — SEULE SOURCE AUTORISÉE pour deviner le sujet:
{full_transcript}

Génère en français:
1. Le sujet probable de l'appel, déduit UNIQUEMENT des extraits ci-dessus (facturation?
   installation? réclamation technique? résiliation?). Si les extraits ne permettent pas
   de trancher, écris exactement "sujet incertain".
2. Comment l'émotion a évolué durant l'appel (termes qualitatifs: calme, frustration,
   colère, désespoir, apaisement).
3. Le moment le plus critique: utilise EXACTEMENT le moment de stress maximal mesuré
   ci-dessus (reprends son timestamp). N'invente pas un autre moment.
4. Le ton général du client (agressif, patient, désespéré, etc.).

Règles STRICTES:
- N'invente AUCUN fait absent des extraits (pas de salutation ni politesse inventée).
- Ne cite jamais les chiffres bruts de segments; reste qualitatif.
- Réponds uniquement en français."""

    print("[2/4] Résumé global de l'appel...")
    return call_qwen(prompt, max_tokens=550)


# ─────────────────────────────────────────────
# 5. Tool 3 — Agent evaluation
# ─────────────────────────────────────────────

def evaluate_agent(segments):
    # DISABLED (Tier 1): the pipeline analyzes the CALLER channel only, so there is no agent
    # audio to judge — calling this made the model invent the agent's behaviour. Kept here to
    # be re-enabled once the agent channel is transcribed and fed in (Tier 2). Not called from main().
    emotions = [s.get("final_emotion", "") for s in segments]
    stresses = [s.get("stress_score", s.get("prosody", {}).get('tonal_stress_score', 0)) for s in segments]
    total    = len(segments)

    neg_count  = emotions.count("Negative")
    pos_count  = emotions.count("Positive")
    neu_count  = emotions.count("Neutral")
    neg_ratio  = neg_count / total if total else 0
    pos_ratio  = pos_count / total if total else 0
    avg_stress = sum(stresses) / len(stresses) if stresses else 0

    third        = max(1, total // 3)
    start_stress = sum(stresses[:third]) / third if stresses else 0
    end_stress   = sum(stresses[-third:]) / third if stresses else 0
    calmed       = end_stress < start_stress - 0.1

    if neg_ratio < 0.3 and calmed:
        rating = "Excellente"
    elif neg_ratio < 0.5 and calmed:
        rating = "Bonne"
    elif neg_ratio < 0.7:
        rating = "Moyenne"
    else:
        rating = "Mauvaise"

    prompt = f"""Tu es un superviseur expert en centre d'appel tunisien.

Statistiques de l'appel:
- Total segments: {total}
- Émotions négatives: {neg_count} ({neg_ratio:.0%})
- Émotions positives: {pos_count} ({pos_ratio:.0%})
- Émotions neutres: {neu_count} ({neu_count/total:.0%})
- Stress moyen client: {avg_stress:.2f}/1.0
- Stress début: {start_stress:.2f} → Stress fin: {end_stress:.2f}
- Client calmé par l'agent: {"Oui" if calmed else "Non"}
- Durée estimée: {total * 10} secondes

Évalue la performance de l'agent:
1. Note globale: {rating} (justifie ce choix)
2. Points positifs (2-3 éléments concrets)
3. Points négatifs (2-3 éléments à améliorer)
4. Recommandation principale (formation spécifique suggérée)

IMPORTANT: Les statistiques montrent {neg_ratio:.0%} d'émotions négatives. Adapte ton évaluation à cette réalité.
Sois constructif et professionnel. Réponds uniquement en français."""

    print("[3/4] Évaluation de la performance de l'agent...")
    return call_qwen(prompt, max_tokens=500)


# ─────────────────────────────────────────────
# 6. Tool 4 — Supervisor report
# ─────────────────────────────────────────────

def generate_supervisor_report(segment_analysis, call_summary, report, segments):
    duration = (
        report.get("call_duration")
        or report.get("duration")
        or (segments[-1].get("time_end", segments[-1].get("end", 0)) if segments else 0)
    )
    if not duration:
        duration = len(segments) * 10

    call_summary = _trim_text(call_summary, 900)

    notable = []
    for s in segments:
        stress = float(s.get("stress_score", s.get("prosody", {}).get("tonal_stress_score", 0)) or 0)
        if s.get("final_emotion") == "Negative" or stress >= 0.58:
            notable.append(s)
    if not notable:
        notable = segments[:3]
    notable = notable[:3]

    key_moments = []
    for s in notable:
        transcript = get_transcript(s).replace("\n", " ").strip()
        transcript = _trim_text(transcript, 90)
        line = (f"- Segment {s.get('segment', 'N/A')} ({s.get('time_start', s.get('start', 0)):.0f}s): "
                f"{s.get('final_emotion', 'N/A')} | stress {float(s.get('stress_score', 0) or 0):.2f}")
        # The transcript is CONTEXT for the LLM (helps it name the topic) but must never be
        # quoted verbatim in the French report — the raw Arabic is stripped again post-hoc
        # by _strip_arabic() as a deterministic guarantee.
        if transcript:
            line += f' | contexte (à paraphraser en français, ne pas citer): "{transcript}"'
        key_moments.append(line)
    key_moments_text = "\n".join(key_moments)

    date_str = datetime.now().strftime("%d/%m/%Y à %H:%M")

    prompt = f"""Tu es un système d'analyse automatique de centre d'appel tunisien.
Génère un rapport superviseur professionnel en français (180-230 mots).

Date d'analyse: {date_str}
Durée de l'appel: {duration:.0f} secondes

Résumé de l'appel:
{call_summary}

Moments clés (max 3) — reprends segment, émotion et stress ; le « contexte » sert uniquement à
comprendre le sujet, PARAPHRASE-le en français, ne le cite jamais:
{key_moments_text}

NOTE IMPÉRATIVE: seul le canal CLIENT a été analysé. N'évalue PAS l'agent (aucune donnée
audio de l'agent n'existe). N'invente aucun fait absent des données ci-dessus.

STRUCTURE DU RAPPORT:
### Rapport d'Analyse d'Appel (canal client)

#### Section 1: Résumé Exécutif
(2-3 phrases: sujet de l'appel et gravité émotionnelle, uniquement d'après les données)

#### Section 2: Analyse Émotionnelle
(Évolution émotionnelle + les 3 moments clés ci-dessus — segment, émotion, stress ;
décris leur contenu en français, sans citation brute)

#### Section 3: Actions Recommandées au superviseur
(exactement 3 actions concrètes: ex. rappeler le client, prioriser le dossier, vérifier la facturation)

Style: professionnel, structuré avec Markdown, actionnable.
Langue: français uniquement — n'écris JAMAIS de texte arabe ni de citation brute de la
transcription (paraphrase toujours en français).
Interdiction de lister plus de 3 segments.
N'évalue pas l'agent. N'écris jamais de phrase inachevée."""

    print("[4/4] Génération du rapport superviseur...")
    return _strip_arabic(call_qwen(prompt, max_tokens=650))


# Deterministic post-processing: whatever the LLM does, no Arabic reaches the French report.
_ARABIC_QUOTED = re.compile(r'\s*[|—–-]?\s*[«"“][^"«»“”]*[؀-ۿ][^"«»“”]*[»"”]')
_ARABIC_RUN = re.compile(r'[؀-ۿ][؀-ۿ\s،؟؛]*')


def _strip_arabic(text: str) -> str:
    """Remove quoted Arabic snippets (and any stray Arabic runs) from a generated report,
    tidying leftover separators/spaces. French content is untouched."""
    if not text:
        return text
    out = _ARABIC_QUOTED.sub("", text)
    out = _ARABIC_RUN.sub("", out)
    out = re.sub(r'[ \t]*\|[ \t]*(?=\n|$)', "", out)   # trailing "|" left by a removed quote
    out = re.sub(r'[ \t]{2,}', " ", out)
    return out.strip()


# ─────────────────────────────────────────────
# 7. XAI — Contextual Emotion Reasoning
# ─────────────────────────────────────────────

def run_xai_reasoning(report_path, full_analysis_path):
    """
    Calls emotion_reasoner.py to run the XAI contextual emotion reasoning layer.
    Optionally merges the path to the reasoned report into full_analysis.json.
    """
    print(f"\n{'='*60}")
    print("  RAISONNEMENT ÉMOTIONNEL CONTEXTUEL (XAI)")
    print(f"{'='*60}")

    reply = input("\n  Lancer le raisonnement émotionnel XAI? (o/n): ").strip().lower()
    if reply not in {"o", "oui", "y", "yes"}:
        print("  Raisonnement XAI ignoré.\n")
        return

    try:
        # Add scripts/ dir to path so emotion_reasoner can be imported directly
        if SCRIPT_DIR not in sys.path:
            sys.path.insert(0, SCRIPT_DIR)

        from emotion_reasoner import run_emotion_reasoning

        print("\n  → Analyse XAI en cours (peut prendre 2-4 minutes)...")
        reasoned_path = run_emotion_reasoning(report_path)

        if reasoned_path:
            print(f"\n  ✅ Rapport XAI sauvegardé: {reasoned_path}")

            # Merge reference into full_analysis.json (non-critical)
            try:
                with open(full_analysis_path, "r", encoding="utf-8") as f:
                    fa = json.load(f)
                fa["xai_reasoned_report"] = reasoned_path
                with open(full_analysis_path, "w", encoding="utf-8") as f:
                    json.dump(fa, f, ensure_ascii=False, indent=2)
                print("  ✅ Référence XAI ajoutée à l'analyse complète.")
            except Exception:
                pass  # non-critical — full_analysis still valid without it
        else:
            print("  ⚠  Raisonnement XAI incomplet — vérifiez Ollama.")

    except ImportError:
        print("  ⚠  emotion_reasoner.py introuvable dans scripts/. XAI ignoré.")
        print("     Placez emotion_reasoner.py dans le même dossier que llm_agent.py.")
    except Exception as e:
        print(f"  ⚠  Erreur XAI: {e}")


# ─────────────────────────────────────────────
# 8. Main
# ─────────────────────────────────────────────

def main():
    if len(sys.argv) > 1:
        report_path = sys.argv[1]
    else:
        outputs_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
        if not os.path.exists(outputs_dir):
            outputs_dir = os.path.join(os.path.dirname(__file__), "outputs")

        reports = sorted([
            f for f in os.listdir(outputs_dir)
            if f.startswith("demo_report_") and f.endswith(".json")
        ])
        if not reports:
            print("[ERREUR] Aucun demo_report_*.json trouvé dans outputs/")
            sys.exit(1)
        report_path = os.path.join(outputs_dir, reports[-1])

    print(f"\n{'='*60}")
    print(f"  ANALYSE LLM — Qwen 2.5:3b")
    print(f"{'='*60}")
    print(f"  Rapport: {os.path.basename(report_path)}")
    print(f"{'='*60}\n")

    try:
        report = load_report(report_path)
    except Exception as e:
        print(f"[ERREUR] Impossible de charger le rapport: {e}")
        sys.exit(1)

    segments = get_segments(report)

    if not segments:
        print("[ERREUR] Aucun segment valide trouvé dans le rapport.")
        sys.exit(1)

    print(f"  {len(segments)} segments chargés")

    sample_transcripts = [get_transcript(s) for s in segments[:5] if get_transcript(s)]
    unique_samples = set(sample_transcripts)
    print(f"  {len(unique_samples)} transcripts uniques sur {len(sample_transcripts)} premiers segments")

    if len(unique_samples) <= 1 and len(sample_transcripts) > 1:
        print("  [ATTENTION] Les transcripts semblent identiques — vérifiez le fichier source!")

    print()

    try:
        segment_analysis  = analyze_segments(segments)
        call_summary      = summarize_call(segments, report)
        # Agent evaluation intentionally NOT run: caller-channel-only audio means there is no
        # agent speech to assess (running it made the model fabricate). See evaluate_agent().
        supervisor_report = generate_supervisor_report(
            segment_analysis, call_summary, report, segments
        )
    except KeyboardInterrupt:
        print("\n\nInterrompu par l'utilisateur.")
        sys.exit(0)
    except Exception as e:
        print(f"\n[ERREUR] Pendant l'analyse: {e}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print("  RÉSULTATS DE L'ANALYSE")
    print(f"{'='*60}")

    print("\n📍 ANALYSE DES SEGMENTS NOTABLES")
    print("-" * 40)
    print(segment_analysis)

    print("\n📊 RÉSUMÉ GLOBAL DE L'APPEL")
    print("-" * 40)
    print(call_summary)

    print("\n📋 RAPPORT SUPERVISEUR")
    print("-" * 40)
    print(supervisor_report)

    # ── Save full_analysis ─────────────────────────────────────────────────────
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir  = os.path.dirname(report_path)
    output_path = os.path.join(output_dir, f"full_analysis_{timestamp}.json")

    full_analysis = {
        "report_analyzed":   os.path.basename(report_path),
        "analysis_date":     datetime.now().isoformat(),
        "model_used":        __import__("llm_provider").active_label(),
        "segment_count":     len(segments),
        "segment_analysis":  segment_analysis,
        "call_summary":      call_summary,
        "supervisor_report": supervisor_report,
    }

    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(full_analysis, f, ensure_ascii=False, indent=2)
        print(f"\n{'='*60}")
        print(f"  ✅ Analyse complète sauvegardée:")
        print(f"  {output_path}")
        print(f"{'='*60}\n")
    except Exception as e:
        print(f"\n[ERREUR] Impossible de sauvegarder: {e}")
        output_path = ""

    # ── XAI Layer ─────────────────────────────────────────────────────────────
    if output_path:
        run_xai_reasoning(report_path, output_path)


if __name__ == "__main__":
    main()