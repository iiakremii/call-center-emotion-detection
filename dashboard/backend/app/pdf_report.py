"""Render a call's supervisor report as a shareable, print-ready PDF (French).

Deliberately French-only: it reuses the French Qwen summary + the French per-segment XAI, plus
the validated metrics — so we never have to embed an Arabic font or shape RTL darija (the raw
transcript stays in the app, labelled approximate). Built with reportlab (already installed).
"""
import io
import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                ListFlowable, ListItem)

from . import analytics

_PRIMARY = colors.HexColor("#4648d4")
_ERROR = colors.HexColor("#ba1a1a")
_OK = colors.HexColor("#059669")
_MUTED = colors.HexColor("#464554")
_LINE = colors.HexColor("#c7c4d7")

_EMO_FR = {"Negative": "Négatif", "Neutral": "Neutre", "Positive": "Positif"}


def _fmt_dur(s):
    if s is None:
        return "—"
    s = int(s)
    return f"{s // 60}:{s % 60:02d}"


def _fmt_ts(t):
    t = int(t or 0)
    return f"{t // 60:02d}:{t % 60:02d}"


def _fmt_date(d):
    if not d:
        return "—"
    try:
        return d.strftime("%d/%m/%Y %H:%M")
    except Exception:
        return str(d)


def _trajectory(arc):
    start, end = arc.get("start", 0), arc.get("end", 0)
    if end > start + 0.15:
        return "Croissante"
    if end < start - 0.15:
        return "Apaisement"
    return "Stable"


def _recommendations(report, review, traj):
    c = report.complaint_json or {}
    actions = []
    if c.get("is_complaint"):
        actions.append("Vérifier le dossier du client (facturation / réclamation).")
    if traj == "Croissante":
        actions.append("Rappeler le client — la tension est montée sans apaisement.")
    if review and not actions:
        actions.append("Réécouter les moments critiques signalés ci-dessous.")
    if not review:
        actions.append("Aucune action requise — appel globalement neutre.")
    return actions


def build_call_pdf(call) -> bytes:
    r = call.report
    s = r.summary_json or {}
    counts = s.get("emotion_counts") or {}
    active = sum(counts.get(k, 0) for k in _EMO_FR)
    neg_pct = round(100 * counts.get("Negative", 0) / active) if active else 0
    dominant = s.get("dominant_emotion")
    review = analytics.is_review(r)
    traj = _trajectory(s.get("stress_arc") or {})
    moments = analytics.critical_moments(call.segments)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=18 * mm, bottomMargin=16 * mm,
                            leftMargin=18 * mm, rightMargin=18 * mm,
                            title=f"Rapport appel #{call.id}")
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Title"], fontSize=18, textColor=colors.HexColor("#0b1c30"),
                        spaceAfter=2, alignment=0)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12, textColor=_PRIMARY, spaceBefore=10,
                        spaceAfter=4)
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10, leading=15, textColor=colors.HexColor("#1f2937"))
    small = ParagraphStyle("small", parent=body, fontSize=8, textColor=_MUTED)

    el = []
    el.append(Paragraph(f"Rapport de supervision — Appel #{call.id}", h1))
    el.append(Paragraph("Supervision Émotion · centre d'appel", small))
    el.append(Spacer(1, 8))

    # Verdict banner
    verdict_txt = "⚠ Appel à examiner" if review else "✓ Rien à signaler"
    verdict_col = _ERROR if review else _OK
    vtable = Table([[Paragraph(f'<font color="white"><b>{verdict_txt}</b></font>', body)]], colWidths=[170 * mm])
    vtable.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), verdict_col),
        ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    el.append(vtable)

    # Contact facts
    el.append(Paragraph("Détails du contact", h2))
    fname = (call.audio_path or "").replace("\\", "/").split("/")[-1]
    contact = [
        ["Agent", call.agent.name if call.agent else f"#{call.agent_id}", "Date", _fmt_date(call.started_at)],
        ["Durée", _fmt_dur(call.duration), "Canal", "Voix (entrant)"],
        ["Fichier", fname, "Statut", "Analysé"],
    ]
    ct = Table(contact, colWidths=[22 * mm, 63 * mm, 22 * mm, 63 * mm])
    ct.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 9), ("TEXTCOLOR", (0, 0), (0, -1), _MUTED),
        ("TEXTCOLOR", (2, 0), (2, -1), _MUTED), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, _LINE),
    ]))
    el.append(ct)

    # Metrics
    el.append(Paragraph("Analyse de l'appel", h2))
    metrics = [
        ["Émotion dominante", "Segments négatifs", "Trajectoire tension", "Moments critiques"],
        [_EMO_FR.get(dominant, "—"), f"{neg_pct}%", traj, str(len(moments))],
    ]
    mt = Table(metrics, colWidths=[42.5 * mm] * 4)
    mt.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, 0), 7.5), ("TEXTCOLOR", (0, 0), (-1, 0), _MUTED),
        ("FONTSIZE", (0, 1), (-1, 1), 13), ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#0b1c30")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eff4ff")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.white),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    el.append(mt)

    # AI summary
    if r.summary_fr:
        el.append(Paragraph("Résumé IA de l'appel <font size=7 color='#6b7280'>(expérimental)</font>", h2))
        el.append(Paragraph(r.summary_fr.replace("\n", "<br/>"), body))

    # Recommendations
    el.append(Paragraph("Recommandations pour le superviseur", h2))
    recs = _recommendations(r, review, traj)
    el.append(ListFlowable([ListItem(Paragraph(a, body), leftIndent=10) for a in recs],
                           bulletType="bullet", start="•"))

    # Critical moments
    if moments:
        el.append(Paragraph("Moments critiques", h2))
        for m in moments:
            head = f"<b>{_fmt_ts(m['t'])}</b> · {m['reason']} " \
                   f"<font color='#6b7280' size=8>(tension {m['stress']:.2f}, réclamation {m['complaint']:.2f})</font>"
            el.append(Paragraph(head, body))
            if m.get("xai"):
                el.append(Paragraph(m["xai"], small))
            el.append(Spacer(1, 4))

    # Footer note
    el.append(Spacer(1, 10))
    note = ("Modèle d'émotion : RandomForest validé (κ de Cohen = 0,47 ; plafond humain inter-annotateurs = 0,62). "
            "La transcription darija/français est approximative (ASR) et n'est pas reproduite ici. "
            f"Document généré le {datetime.datetime.now().strftime('%d/%m/%Y %H:%M')}.")
    el.append(Paragraph(note, small))

    doc.build(el)
    return buf.getvalue()
