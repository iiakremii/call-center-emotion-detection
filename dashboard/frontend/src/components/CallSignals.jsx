import Icon from './Icon.jsx'

const EMO_COLOR = { Negative: '#ba1a1a', Neutral: '#64748b', Positive: '#059669' }

// Arousal–valence plane: each analyzed window plotted by tension (y) × emotion polarity (x),
// plus the call-level mean. Frames our acoustic emotion in the standard affective-computing axes.
function EmotionPlane({ av }) {
  if (!av || !av.points || av.points.length === 0) return null
  const w = 264, h = 236, L = 30, R = 12, T = 14, B = 36
  const pw = w - L - R, ph = h - T - B
  const px = (v) => L + ((v + 1) / 2) * pw           // valence −1..+1
  const py = (a) => T + (1 - a) * ph                 // arousal 0..1 (top = tendu)

  return (
    <div className="card p-5">
      <h3 className="font-semibold text-on-surface flex items-center gap-2 mb-1">
        <Icon name="scatter_plot" className="text-secondary" /> Émotion dimensionnelle
      </h3>
      <p className="text-xs text-on-surface-variant mb-3">
        Tension (arousal, prosodie mesurée) × polarité (valence). Le Positif reste la dimension la moins fiable.
      </p>
      <div className="flex flex-col sm:flex-row items-center gap-4">
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full max-w-[300px] h-auto" role="img"
             aria-label="Plan arousal-valence">
          <rect x={L} y={T} width={pw} height={ph} rx="6" className="fill-surface-container" />
          {/* axes */}
          <line x1={px(0)} x2={px(0)} y1={T} y2={T + ph} className="stroke-outline-variant" strokeWidth="1" />
          <line x1={L} x2={L + pw} y1={py(0.5)} y2={py(0.5)} className="stroke-outline-variant" strokeWidth="1" />
          {/* points */}
          {av.points.map((p, i) => (
            <circle key={i} cx={px(p.valence)} cy={py(p.arousal)} r="3.5"
                    fill={EMO_COLOR[p.emotion] || '#64748b'} fillOpacity="0.65" />
          ))}
          {/* call mean */}
          <circle cx={px(av.valence_mean)} cy={py(av.arousal_mean)} r="7" fill="none"
                  className="stroke-primary" strokeWidth="2.5" />
          {/* labels */}
          <text x={L + 2} y={T + 11} className="fill-on-surface-variant" fontSize="9">Tendu</text>
          <text x={L + 2} y={T + ph - 4} className="fill-on-surface-variant" fontSize="9">Calme</text>
          <text x={L} y={h - 6} className="fill-on-surface-variant" fontSize="9">Négatif</text>
          <text x={L + pw} y={h - 6} textAnchor="end" className="fill-on-surface-variant" fontSize="9">Positif</text>
        </svg>
        <div className="text-sm space-y-1.5 min-w-[120px]">
          <div className="section-label">Profil moyen</div>
          <div className="text-base font-semibold text-on-surface">{av.quadrant}</div>
          <div className="text-on-surface-variant tabular-nums">Arousal&nbsp;: {av.arousal_mean.toFixed(2)}</div>
          <div className="text-on-surface-variant tabular-nums">Valence&nbsp;: {av.valence_mean.toFixed(2)}</div>
        </div>
      </div>
    </div>
  )
}

// Rolling "ressenti" curve: per-window valence over the call timeline.
function SentimentCurve({ points }) {
  if (!points || points.length < 2) return null
  const w = 480, h = 70, padX = 6, padY = 10
  const n = points.length
  const x = (i) => padX + (i * (w - 2 * padX)) / (n - 1)
  const y = (v) => padY + ((1 - v) / 2) * (h - 2 * padY)   // valence +1 top .. −1 bottom
  const d = points.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(p.valence).toFixed(1)}`).join(' ')
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto" role="img" aria-label="Courbe du ressenti">
      <line x1={padX} x2={w - padX} y1={y(0)} y2={y(0)} className="stroke-outline-variant" strokeWidth="1" strokeDasharray="4 4" />
      <path d={d} fill="none" stroke="#4648d4" strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
      {points.map((p, i) => (
        <circle key={i} cx={x(i)} cy={y(p.valence)} r="2.5" fill={EMO_COLOR[p.emotion] || '#64748b'} />
      ))}
    </svg>
  )
}

function Seg({ pct, color, title }) {
  if (!pct) return null
  return <div className="h-full" style={{ width: `${pct}%`, background: color }} title={title} />
}

function Legend({ color, label }) {
  return (
    <span className="flex items-center gap-1.5">
      <span className="w-2.5 h-2.5 rounded-sm shrink-0" style={{ background: color }} />
      <span className="text-on-surface-variant">{label}</span>
    </span>
  )
}

// Conversation dynamics. When the call is stereo, show the two-speaker breakdown (client vs agent,
// overtalk, silence, agent response latency) — objective VAD measurements, not agent scoring.
// Falls back to the caller-only window estimate for mono sources.
function ConversationDynamics({ dyn, sd, points }) {
  if (!dyn || !dyn.total_windows) return null
  const stereo = sd && sd.stereo
  const talkPct = dyn.talk_ratio != null ? Math.round(dyn.talk_ratio * 100) : 0
  const pace = dyn.avg_speaking_rate != null ? `${dyn.avg_speaking_rate} mots/s` : '—'

  return (
    <div className="card p-5">
      <h3 className="font-semibold text-on-surface flex items-center gap-2 mb-1">
        <Icon name="graphic_eq" className="text-secondary" /> Dynamique de la conversation
      </h3>
      <p className="text-xs text-on-surface-variant mb-4">
        {stereo
          ? 'Deux canaux (client / agent) — mesures objectives (VAD), pas une évaluation de l’agent.'
          : 'Approximatif — fenêtres de 10 s, canal client uniquement.'}
      </p>

      {stereo ? (
        <>
          <div className="flex h-5 rounded overflow-hidden mb-2 bg-surface-container">
            <Seg pct={sd.client_only_pct} color="#4648d4" title={`Client seul ${sd.client_only_pct}%`} />
            <Seg pct={sd.overtalk_pct} color="#d97706" title={`Chevauchement ${sd.overtalk_pct}%`} />
            <Seg pct={sd.agent_only_pct} color="#0891b2" title={`Agent seul ${sd.agent_only_pct}%`} />
            <Seg pct={sd.silence_pct} color="#cbd5e1" title={`Silence ${sd.silence_pct}%`} />
          </div>
          <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs mb-4">
            <Legend color="#4648d4" label={`Client ${sd.client_only_pct}%`} />
            <Legend color="#d97706" label={`Chevauchement ${sd.overtalk_pct}%`} />
            <Legend color="#0891b2" label={`Agent ${sd.agent_only_pct}%`} />
            <Legend color="#cbd5e1" label={`Silence ${sd.silence_pct}%`} />
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-4">
            <Stat label="Client parle" value={`${sd.client_talk_pct}%`} />
            <Stat label="Agent parle" value={`${sd.agent_talk_pct}%`} />
            <Stat label="Réponse agent" value={sd.agent_response_latency_s != null ? `${sd.agent_response_latency_s}s` : '—'} />
            <Stat label="Débit client" value={pace} />
          </div>
        </>
      ) : (
        <>
          <div className="flex items-center gap-3 text-sm mb-3">
            <span className="w-16 shrink-0 text-on-surface-variant">Parole</span>
            <div className="flex-1 h-5 rounded bg-surface-container overflow-hidden flex">
              <div className="h-full bg-primary" style={{ width: `${talkPct}%` }} />
            </div>
            <span className="w-28 text-right tabular-nums font-medium text-on-surface">
              {talkPct}% parole · {100 - talkPct}% silence
            </span>
          </div>
          <div className="grid grid-cols-3 gap-3 mb-4">
            <Stat label="Fenêtres parole" value={dyn.speech_windows} />
            <Stat label="Fenêtres silence" value={dyn.silent_windows} />
            <Stat label="Débit moyen" value={pace} />
          </div>
        </>
      )}

      {points && points.length >= 2 && (
        <>
          <div className="section-label mb-1">Courbe du ressenti (valence)</div>
          <SentimentCurve points={points} />
        </>
      )}
    </div>
  )
}

function Stat({ label, value }) {
  return (
    <div className="rounded-lg border border-outline-variant/50 bg-surface-container p-3 text-center">
      <div className="text-lg font-semibold text-on-surface tabular-nums">{value}</div>
      <div className="text-[11px] text-on-surface-variant mt-0.5">{label}</div>
    </div>
  )
}

// The two derived-signal cards for a call detail. Renders nothing if there's no usable data.
export default function CallSignals({ call }) {
  const av = call.arousal_valence
  const dyn = call.conversation_dynamics
  const sd = call.speaker_dynamics
  const hasAv = av && av.points && av.points.length > 0
  const hasDyn = dyn && dyn.total_windows
  if (!hasAv && !hasDyn) return null
  return (
    <div className="grid lg:grid-cols-2 gap-4 items-start">
      <EmotionPlane av={av} />
      <ConversationDynamics dyn={dyn} sd={sd} points={hasAv ? av.points : null} />
    </div>
  )
}
