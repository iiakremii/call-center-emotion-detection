import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import * as api from '../api.js'
import Icon from './Icon.jsx'
import Skeleton from './Skeleton.jsx'

const initials = (name = '') =>
  name.split(/\s+/).filter(Boolean).slice(0, 2).map((w) => w[0]?.toUpperCase()).join('') || '?'

export const scoreTone = (s) => {
  if (s == null) return { text: 'text-on-surface-variant', stroke: '#9ca3af' }
  if (s >= 75) return { text: 'text-emerald-500', stroke: '#10b981' }
  if (s >= 50) return { text: 'text-amber-500', stroke: '#f59e0b' }
  return { text: 'text-error', stroke: '#ef4444' }
}

// Small SVG score ring (0–100).
export function ScoreRing({ score, size = 64 }) {
  const tone = scoreTone(score)
  const r = (size - 8) / 2
  const circ = 2 * Math.PI * r
  const filled = score == null ? 0 : (score / 100) * circ
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} className="shrink-0">
      <circle cx={size / 2} cy={size / 2} r={r} fill="none"
              stroke="currentColor" strokeOpacity="0.12" strokeWidth="6" />
      <circle cx={size / 2} cy={size / 2} r={r} fill="none"
              stroke={tone.stroke} strokeWidth="6" strokeLinecap="round"
              strokeDasharray={`${filled} ${circ - filled}`}
              transform={`rotate(-90 ${size / 2} ${size / 2})`} />
      <text x="50%" y="50%" dominantBaseline="central" textAnchor="middle"
            className={`font-bold fill-current ${tone.text}`} fontSize={size / 3.4}>
        {score == null ? '—' : score}
      </text>
    </svg>
  )
}

// Agent directory as performance scorecards — the objective, transparent composite
// (heuristic indicator, labelled as such; details on each agent's page).
export default function AgentList() {
  const [agents, setAgents] = useState(null)

  useEffect(() => {
    api.apiGet('/agents').then(setAgents).catch(() => setAgents([]))
  }, [])

  if (!agents)
    return (
      <div className="space-y-6">
        <Skeleton className="h-7 w-56" />
        <div className="grid sm:grid-cols-2 xl:grid-cols-3 gap-4">
          {Array.from({ length: 4 }).map((_, i) => <Skeleton key={i} className="h-32 w-full" />)}
        </div>
      </div>
    )

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-on-surface">Conseillers</h1>
        <p className="text-sm text-on-surface-variant mt-0.5">
          Activité et score de performance par conseiller.
        </p>
      </div>

      {agents.length === 0 ? (
        <div className="card p-10 text-center text-on-surface-variant">
          Aucun conseiller enregistré.
        </div>
      ) : (
        <div className="grid sm:grid-cols-2 xl:grid-cols-3 gap-4">
          {agents.map((a) => (
            <Link key={a.id} to={`/agents/${a.id}`}
                  className="card p-5 flex items-center gap-4 hover:border-primary/40 transition-colors group">
              <ScoreRing score={a.score} />
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2">
                  <span className="w-7 h-7 rounded-full bg-primary/10 text-primary flex items-center justify-center text-[10px] font-semibold shrink-0">
                    {initials(a.name)}
                  </span>
                  <span className="font-medium text-on-surface group-hover:text-primary transition-colors truncate">
                    {a.name}
                  </span>
                </div>
                <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-on-surface-variant">
                  <span className="tabular-nums">{a.call_count} appels</span>
                  <span className="tabular-nums">{a.analyzed_count} analysés</span>
                  {a.review_rate != null && (
                    <span className={`tabular-nums ${a.review_rate >= 0.4 ? 'text-error' : ''}`}>
                      {Math.round(100 * a.review_rate)}% à examiner
                    </span>
                  )}
                </div>
              </div>
              <Icon name="chevron_right" className="text-on-surface-variant group-hover:text-primary shrink-0" />
            </Link>
          ))}
        </div>
      )}

      <p className="text-[11px] text-on-surface-variant/70 flex items-center gap-1">
        <Icon name="info" className="text-[13px]" />
        Score composite sur signaux mesurés (ton client, désescalade, latence…) — pondérations
        transparentes, détaillées sur la fiche du conseiller.
      </p>
    </div>
  )
}
