import Icon from './Icon.jsx'
import EmotionBadge from './EmotionBadge.jsx'

const fmt = (t) =>
  t == null ? '' : `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`

// Client-only timeline: one row per client turn (timestamp, émotion, chips, ▶ jump-to-audio).
// The raw ASR text is deliberately NOT displayed (telephone darija ASR is too noisy to show);
// the audio itself is one click away on each row.
export default function Transcription({ segments, onJump }) {
  const turns = segments.filter((s) => !s.skipped && (s.text || s.emotion))
  return (
    <div className="card p-5 flex flex-col gap-4">
      <div className="border-b border-outline-variant pb-3">
        <h3 className="font-semibold text-on-surface flex items-center gap-2">
          <Icon name="timeline" className="text-primary" /> Fil de l'appel — Focus Client
        </h3>
        <p className="text-xs text-on-surface-variant mt-1">
          Les interventions du client, minute par minute — cliquez ▶ pour écouter un moment.
        </p>
      </div>
      <div className="flex flex-col gap-4 max-h-[500px] overflow-y-auto pr-1">
        {turns.length === 0 && (
          <div className="text-sm text-on-surface-variant">Aucune parole détectée.</div>
        )}
        {turns.map((s) => (
          <Turn key={s.idx} s={s} onJump={onJump} />
        ))}
      </div>
    </div>
  )
}

const NEGATIVE_FINE = ['frustration', 'anger', 'colère', 'colere', 'anxiety', 'anxiété', 'résignation', 'resignation']

function Turn({ s, onJump }) {
  const stress = s.prosody_json?.stress_score ?? 0
  const complaint = s.complaint_score ?? 0
  const critical = s.emotion === 'Negative' && (stress >= 0.5 || complaint >= 0.5)
  // The final label is acoustics-driven (validated); the text model and the XAI narration can
  // disagree with it. On the POSITIVE class — the least reliable one (humans agree ~30%) —
  // surface that disagreement honestly instead of displaying a serene green chip next to a
  // justification that talks about frustration.
  const conflicting =
    s.emotion === 'Positive' &&
    ((s.sentiment === 'Negative' && (s.sentiment_conf ?? 0) >= 0.7) ||
      NEGATIVE_FINE.includes((s.fine_emotion || '').toLowerCase()))

  // Emotion-coloured left edge replaces the old text bubble (raw ASR text is not shown).
  const edge =
    s.emotion === 'Negative'
      ? critical && complaint >= 0.5 ? 'border-error' : 'border-error/60'
      : s.emotion === 'Positive'
        ? 'border-emerald-500/60'
        : 'border-outline-variant'

  return (
    <div className={`flex flex-col gap-1 pl-3 border-l-2 ${edge}`}>
      <div className="flex items-center gap-2 flex-wrap">
        <button
          onClick={() => onJump?.(s.start_ts)}
          className="text-primary hover:bg-primary/10 rounded px-1.5 py-0.5 flex items-center gap-1 text-xs font-medium transition-colors border border-transparent hover:border-primary/20"
          title="Écouter ce moment"
        >
          <Icon name="play_arrow" fill className="text-[14px]" /> {fmt(s.start_ts)}
        </button>
        <span className="text-xs font-bold text-on-surface">Client</span>
        <span title={s.emotion === 'Positive'
          ? 'Classe la moins fiable du modèle — les humains eux-mêmes ne s\'accordent que ~30% sur le Positif.'
          : undefined}>
          <EmotionBadge emotion={s.emotion} />
        </span>
        {conflicting && (
          <span
            className="text-[10px] px-1.5 py-0.5 rounded-full bg-amber-100 text-amber-700 border border-amber-300/50"
            title="La voix (signal validé) sonne positive/calme, mais le texte et/ou le raisonnement IA suggèrent le contraire — segment ambigu, étiquette à prendre avec prudence."
          >
            signaux contradictoires
          </span>
        )}
        {critical && (
          <span
            className={`text-[10px] px-1.5 py-0.5 rounded-full border ${
              complaint >= 0.5
                ? 'bg-error-container text-on-error-container border-error/30'
                : 'bg-amber-400/15 text-amber-400 border-amber-400/40'
            }`}
          >
            {complaint >= 0.5 ? 'réclamation' : 'tension'}
          </span>
        )}
      </div>
      {s.xai_justification && (
        <div className="text-[11px] text-on-surface-variant mt-0.5 pl-1 flex items-start gap-1">
          <Icon name="psychology" className="text-[14px] mt-px shrink-0" />
          <span>
            <span className="font-semibold text-on-surface-variant/80">Narration IA : </span>
            {s.xai_justification}
          </span>
        </div>
      )}
    </div>
  )
}
