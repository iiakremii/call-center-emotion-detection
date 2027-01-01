import Icon from './Icon.jsx'
import EmotionBadge from './EmotionBadge.jsx'

function Tile({ label, children, danger }) {
  return (
    <div className={`rounded-lg p-4 border ${danger ? 'border-error-container bg-error-container/10' : 'border-outline-variant/50 bg-surface-container'}`}>
      <p className="section-label mb-1.5">{label}</p>
      <div className="text-lg font-semibold text-on-surface">{children}</div>
    </div>
  )
}

// Overall, supervisor-facing analysis — derived from the VALIDATED signals (emotion + stress +
// complaint), not the unreliable transcript. Recommandations are generated from real measures.
export default function CallOverview({ report, criticalCount, review: reviewProp, factors = [], repeat = null }) {
  const s = report.summary_json || {}
  const counts = s.emotion_counts || {}
  const active = (counts.Negative || 0) + (counts.Neutral || 0) + (counts.Positive || 0)
  const negPct = active ? Math.round(((counts.Negative || 0) / active) * 100) : 0
  const complaint = report.complaint_json || {}
  const arc = s.stress_arc || {}

  const traj =
    arc.end > arc.start + 0.15
      ? { label: 'Croissante', tone: 'text-error', icon: 'trending_up' }
      : arc.end < arc.start - 0.15
        ? { label: 'Apaisement', tone: 'text-emerald-600', icon: 'trending_down' }
        : { label: 'Stable', tone: 'text-on-surface-variant', icon: 'trending_flat' }

  // Prefer the backend verdict (respects the configurable threshold); fall back to local rule.
  const review = reviewProp ?? (s.dominant_emotion === 'Negative' || complaint.is_complaint || negPct >= 30)

  // Recommandations must respect the verdict: a "Rien à signaler" call gets no action items,
  // even if it happens to carry a (calm) complaint flag or a mild rising trajectory.
  const actions = []
  if (repeat?.is_repeat)
    actions.push('Client récurrent : il a déjà appelé pour le même problème — prioriser la résolution.')
  if (review) {
    if (complaint.is_complaint)
      actions.push('Vérifier le dossier du client (facturation / réclamation).')
    if (traj.label === 'Croissante')
      actions.push('Rappeler le client — la tension est montée sans apaisement.')
    if (actions.length === 0)
      actions.push('Réécouter les moments critiques signalés ci-dessous.')
  } else if (actions.length === 0) {
    actions.push('Aucune action requise — appel globalement neutre.')
  }

  return (
    <div className="card p-5 space-y-5">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <h3 className="font-semibold text-on-surface flex items-center gap-2">
          <Icon name="bar_chart" className="text-secondary" /> Analyse de l'appel
        </h3>
        <span className="inline-flex items-center gap-2 flex-wrap">
          {repeat?.is_repeat && (
            <span
              className="inline-flex items-center gap-1 px-3 py-1 rounded-full text-sm font-medium bg-amber-100 text-amber-700"
              title={`Le client a rappelé au sujet du même problème (${repeat.matched_on}) — appel précédent #${repeat.prev_call_id}`}
            >
              <Icon name="replay" className="text-[16px]" /> Appel récurrent
            </span>
          )}
          <span
            className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-sm font-medium ${
              review ? 'bg-error text-on-error' : 'bg-emerald-600 text-white'
            }`}
          >
            <Icon name={review ? 'warning' : 'check_circle'} className="text-[16px]" />
            {review ? 'Appel à examiner' : 'Rien à signaler'}
          </span>
        </span>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <Tile label="Émotion globale">
          {s.dominant_emotion ? <EmotionBadge emotion={s.dominant_emotion} /> : '—'}
        </Tile>
        <Tile label="Segments négatifs">{negPct}%</Tile>
        <Tile label="Trajectoire tension">
          <span className={`inline-flex items-center gap-1.5 ${traj.tone}`}>
            {traj.label} <Icon name={traj.icon} className="text-[20px]" />
          </span>
        </Tile>
        <Tile label="Moments critiques" danger={criticalCount > 0}>
          <span className={criticalCount > 0 ? 'text-error' : ''}>{criticalCount}</span>
        </Tile>
      </div>

      {factors.length > 0 && (
        <div className="border-t border-outline-variant pt-4">
          <h4 className="text-xs font-semibold uppercase tracking-[0.05em] text-on-surface mb-2 flex items-center gap-2">
            <Icon name="rule" className="text-secondary text-[18px]" /> Facteurs déterminants du verdict
          </h4>
          <ul className="space-y-1.5">
            {factors.map((f, i) => (
              <li key={i} className="flex items-start gap-2 text-sm">
                <Icon
                  name={f.contributes ? 'warning' : 'remove'}
                  className={`text-[18px] mt-0.5 ${f.contributes ? 'text-error' : 'text-on-surface-variant/40'}`}
                />
                <div className="min-w-0">
                  <span className="text-on-surface font-medium">{f.label} : </span>
                  <span className={f.contributes ? 'text-error font-semibold' : 'text-on-surface-variant'}>
                    {f.value}
                  </span>
                  {f.detail && (
                    <span className="block text-xs text-on-surface-variant/80">{f.detail}</span>
                  )}
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="border-t border-outline-variant pt-4">
        <h4 className="text-xs font-semibold uppercase tracking-[0.05em] text-on-surface mb-2 flex items-center gap-2">
          <Icon name="lightbulb" className="text-primary text-[18px]" /> Recommandations pour le superviseur
        </h4>
        <ul className="text-sm text-on-surface-variant space-y-1.5">
          {actions.map((a, i) => (
            <li key={i} className="flex gap-2">
              <span className="text-primary mt-0.5">•</span>
              <span>{a}</span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}
