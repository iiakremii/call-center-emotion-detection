import { useEffect, useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import * as api from '../api.js'
import Icon from './Icon.jsx'
import EmotionBadge from './EmotionBadge.jsx'
import StatusBadge from './StatusBadge.jsx'
import { ScoreRing, scoreTone } from './AgentList.jsx'

// Tiny inline sparkline for the weekly score trend.
function Sparkline({ points, width = 160, height = 40 }) {
  const scores = points.map((p) => p.score).filter((s) => s != null)
  if (scores.length < 2) return null
  const min = Math.min(...scores, 0)
  const max = Math.max(...scores, 100)
  const xy = points
    .filter((p) => p.score != null)
    .map((p, i, arr) => {
      const x = 4 + (i * (width - 8)) / Math.max(1, arr.length - 1)
      const y = height - 4 - ((p.score - min) / Math.max(1, max - min)) * (height - 8)
      return `${x},${y}`
    })
  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`}>
      <polyline points={xy.join(' ')} fill="none" stroke="currentColor"
                strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"
                className="text-primary" />
    </svg>
  )
}

// The objective scorecard panel: composite score + transparent factor breakdown + trend.
// endpoint override lets the agent portal reuse it with its scoped /me/performance route.
export function PerformancePanel({ agentId, endpoint }) {
  const [perf, setPerf] = useState(null)
  const [open, setOpen] = useState(true)
  const url = endpoint || `/agents/${agentId}/performance`

  useEffect(() => {
    setPerf(null)
    api.apiGet(url).then(setPerf).catch(() => setPerf(false))
  }, [url])

  if (perf === false) return null
  if (!perf) return <div className="card p-5 text-sm text-on-surface-variant">Calcul du score…</div>

  const avail = perf.factors.filter((f) => f.available)
  const totalW = avail.reduce((s, f) => s + f.weight, 0)

  return (
    <div className="card p-5 space-y-4">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <h2 className="font-semibold text-on-surface flex items-center gap-2">
          <Icon name="speed" className="text-primary" /> Performance
        </h2>
        <button onClick={() => setOpen((v) => !v)}
                className="text-on-surface-variant hover:text-primary text-xs flex items-center gap-1">
          {open ? 'Réduire' : 'Détails'} <Icon name={open ? 'expand_less' : 'expand_more'} className="text-[16px]" />
        </button>
      </div>

      <div className="flex items-center gap-6 flex-wrap">
        <ScoreRing score={perf.score} size={84} />
        <div className="text-sm">
          <div className={`font-semibold ${scoreTone(perf.score).text}`}>
            {perf.score == null ? 'Pas assez de données'
              : perf.score >= 75 ? 'Bon' : perf.score >= 50 ? 'Moyen' : 'À surveiller'}
          </div>
          <div className="text-xs text-on-surface-variant mt-0.5">
            {perf.totals.analyzed} appels analysés · {perf.totals.review} à examiner ·{' '}
            {perf.totals.complaints} réclamations
            {perf.confidence === 'faible' && (
              <span className="text-amber-500 font-medium"> · confiance faible (&lt;5 appels)</span>
            )}
          </div>
        </div>
        {perf.trend.length >= 2 && (
          <div className="ml-auto text-right">
            <div className="section-label mb-1">Tendance</div>
            <Sparkline points={perf.trend} />
            <div className="text-[10px] text-on-surface-variant tabular-nums">
              {perf.trend[0].period} → {perf.trend[perf.trend.length - 1].period}
            </div>
          </div>
        )}
      </div>

      {open && (
        <div className="border-t border-outline-variant pt-4 space-y-2.5">
          {perf.factors.map((f) => (
            <div key={f.key} className="flex items-center gap-3 text-sm" title={f.detail}>
              <span className={`w-56 shrink-0 truncate ${f.available ? 'text-on-surface-variant' : 'text-on-surface-variant/40'}`}>
                {f.label}
              </span>
              <div className="flex-1 h-4 rounded bg-surface-container overflow-hidden">
                {f.available && (
                  <div className="h-full rounded"
                       style={{ width: `${Math.round(100 * f.good)}%`,
                                background: scoreTone(Math.round(100 * f.good)).stroke }} />
                )}
              </div>
              <span className={`w-28 text-right text-xs tabular-nums ${f.available ? 'text-on-surface' : 'text-on-surface-variant/40'}`}>
                {f.available ? f.value : 'sans données'}
              </span>
              <span className="w-10 text-right text-[10px] text-on-surface-variant tabular-nums">
                ×{f.weight}
              </span>
            </div>
          ))}
          <p className="text-[10px] text-on-surface-variant/70 pt-1">
            Score = moyenne pondérée des facteurs disponibles (pondérations affichées ; les facteurs
            sans données sont exclus et les poids renormalisés). Signaux mesurés uniquement — aucun
            jugement LLM de l'agent.
          </p>
        </div>
      )}
    </div>
  )
}

const fmtDur = (s) =>
  s == null ? '—' : `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`

const iconTone = (c) => {
  if (c.status === 'error') return 'bg-error-container/40 text-error'
  if (c.dominant_emotion === 'Negative') return 'bg-error-container/40 text-error'
  if (c.dominant_emotion === 'Positive') return 'bg-emerald-100 text-emerald-600'
  return 'bg-primary/10 text-primary'
}

export default function AgentCalls() {
  const { agentId } = useParams()
  const [calls, setCalls] = useState(null)
  const [q, setQ] = useState('')
  const [emotion, setEmotion] = useState('')
  const [status, setStatus] = useState('')
  const [reviewOnly, setReviewOnly] = useState(false)

  useEffect(() => {
    api.apiGet(`/agents/${agentId}/calls`).then(setCalls).catch(() => setCalls([]))
  }, [agentId])

  const filtered = useMemo(() => {
    if (!calls) return []
    const needle = q.trim().toLowerCase()
    return calls.filter((c) => {
      if (emotion && c.dominant_emotion !== emotion) return false
      if (status && c.status !== status) return false
      if (reviewOnly && !c.review_worthy) return false
      if (needle) {
        const hay = `#${c.id} ${c.audio_path || ''}`.toLowerCase()
        if (!hay.includes(needle)) return false
      }
      return true
    })
  }, [calls, q, emotion, status, reviewOnly])

  if (!calls) return <p className="text-on-surface-variant">Chargement…</p>
  const agentName = calls[0]?.agent_name || `Conseiller #${agentId}`
  const reviewCount = calls.filter((c) => c.review_worthy).length

  return (
    <div className="space-y-5">
      <nav className="flex items-center gap-1.5 text-sm text-on-surface-variant">
        <Link to="/agents" className="hover:text-primary flex items-center gap-1">
          <Icon name="groups" className="text-[18px]" /> Conseillers
        </Link>
        <Icon name="chevron_right" className="text-[18px]" />
        <span className="text-on-surface font-medium">{agentName}</span>
      </nav>

      <div>
        <h1 className="text-2xl font-semibold text-on-surface">Appels — {agentName}</h1>
        <p className="text-sm text-on-surface-variant mt-0.5">
          Consultez l'historique et la qualité émotionnelle des appels récents.
        </p>
      </div>

      <PerformancePanel agentId={agentId} />

      {/* Triage toolbar */}
      <div className="flex flex-wrap items-center gap-2.5">
        <div className="relative flex-1 min-w-[200px]">
          <span className="absolute left-3 top-1/2 -translate-y-1/2 text-on-surface-variant pointer-events-none">
            <Icon name="search" className="text-[18px]" />
          </span>
          <input
            className="input pl-9"
            placeholder="Rechercher un appel (n° ou fichier)…"
            value={q}
            onChange={(e) => setQ(e.target.value)}
          />
        </div>
        <select className="input w-auto" value={emotion} onChange={(e) => setEmotion(e.target.value)}>
          <option value="">Toutes émotions</option>
          <option value="Negative">Négatif</option>
          <option value="Neutral">Neutre</option>
          <option value="Positive">Positif</option>
        </select>
        <select className="input w-auto" value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="">Tous statuts</option>
          <option value="new">Nouveau</option>
          <option value="analyzing">En analyse</option>
          <option value="analyzed">Analysé</option>
          <option value="error">Erreur</option>
        </select>
        <button
          onClick={() => setReviewOnly((v) => !v)}
          className={`btn ${reviewOnly ? 'bg-error text-on-error hover:bg-error/90' : 'btn-soft'}`}
          title="Afficher uniquement les appels à examiner"
        >
          <Icon name="flag" className="text-[18px]" />
          À examiner{reviewCount > 0 ? ` (${reviewCount})` : ''}
        </button>
      </div>

      <div className="card overflow-hidden">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left section-label border-b border-outline-variant bg-surface-container-low">
              <th className="px-5 py-3 font-semibold">Détails de l'appel</th>
              <th className="px-5 py-3 font-semibold">Durée</th>
              <th className="px-5 py-3 font-semibold">Émotion dominante</th>
              <th className="px-5 py-3 font-semibold">Statut</th>
              <th className="px-5 py-3" />
            </tr>
          </thead>
          <tbody>
            {filtered.length === 0 && (
              <tr>
                <td colSpan={5} className="px-5 py-8 text-center text-on-surface-variant">
                  {calls.length === 0 ? 'Aucun appel pour ce conseiller.' : 'Aucun appel ne correspond aux filtres.'}
                </td>
              </tr>
            )}
            {filtered.map((c) => (
              <tr key={c.id} className="border-b border-outline-variant/60 last:border-0 hover:bg-surface-container-low transition-colors">
                <td className="px-5 py-3">
                  <Link to={`/calls/${c.id}`} className="flex items-center gap-3 group">
                    <span className={`w-9 h-9 rounded-full flex items-center justify-center shrink-0 ${iconTone(c)}`}>
                      <Icon name="call" fill className="text-[18px]" />
                    </span>
                    <span className="min-w-0">
                      <span className="flex items-center gap-2 font-medium text-on-surface group-hover:text-primary transition-colors">
                        Appel #{c.id}
                        {c.review_worthy && (
                          <span
                            className="inline-flex items-center gap-0.5 text-[10px] font-medium text-error bg-error-container/40 px-1.5 py-0.5 rounded-full"
                            title={c.review_reason || 'À examiner'}
                          >
                            <Icon name="flag" className="text-[12px]" /> {c.review_reason || 'à examiner'}
                          </span>
                        )}
                      </span>
                      <span className="block text-xs text-on-surface-variant truncate max-w-[240px]">
                        {c.audio_path?.split(/[\\/]/).pop()}
                      </span>
                    </span>
                  </Link>
                </td>
                <td className="px-5 py-3 tabular-nums text-on-surface-variant">{fmtDur(c.duration)}</td>
                <td className="px-5 py-3">
                  {c.dominant_emotion ? <EmotionBadge emotion={c.dominant_emotion} /> : <span className="text-on-surface-variant">—</span>}
                </td>
                <td className="px-5 py-3"><StatusBadge status={c.status} /></td>
                <td className="px-5 py-3 text-right">
                  <Link to={`/calls/${c.id}`} className="inline-flex text-on-surface-variant hover:text-primary" title="Ouvrir">
                    <Icon name="chevron_right" />
                  </Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="px-5 py-3 border-t border-outline-variant text-xs text-on-surface-variant">
          {filtered.length} / {calls.length} appel{calls.length > 1 ? 's' : ''}
        </div>
      </div>
    </div>
  )
}
