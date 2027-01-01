import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import * as api from '../api.js'
import Icon from './Icon.jsx'
import EmotionBadge from './EmotionBadge.jsx'
import StatusBadge from './StatusBadge.jsx'
import { DonutChart, MoodBars } from './charts.jsx'

const relTime = (iso) => {
  if (!iso) return '—'
  const diff = (Date.now() - new Date(iso).getTime()) / 1000
  if (diff < 60) return "À l'instant"
  if (diff < 3600) return `Il y a ${Math.floor(diff / 60)} min`
  if (diff < 86400) return `Il y a ${Math.floor(diff / 3600)} h`
  return new Date(iso).toLocaleDateString('fr-FR')
}

const ICON_TONE = {
  primary: 'text-primary',
  emerald: 'text-emerald-400',
  orange: 'text-orange-400',
  blue: 'text-blue-400',
}

function StatCard({ icon, label, value, sub, tone = 'primary', index = 0 }) {
  return (
    <div className="bento-card card-enter p-container-padding flex flex-col justify-between h-32"
         style={{ animationDelay: `${index * 40}ms` }}>
      <div className="flex items-start justify-between">
        <span className="section-label">{label}</span>
        <span className="bg-secondary-container/40 p-1.5 rounded-lg flex items-center justify-center">
          <Icon name={icon} className={`text-[20px] ${ICON_TONE[tone] || 'text-primary'}`} />
        </span>
      </div>
      <div>
        <div className="text-[32px] font-bold leading-none text-white tabular-nums">{value}</div>
        {sub && <div className="text-[11px] text-on-surface-variant mt-1">{sub}</div>}
      </div>
    </div>
  )
}

function ChartHead({ icon, title }) {
  return (
    <h2 className="font-display text-lg font-semibold text-white flex items-center gap-2">
      <Icon name={icon} className="text-primary" /> {title}
    </h2>
  )
}

export default function Dashboard() {
  const [stats, setStats] = useState(null)
  const [err, setErr] = useState(false)

  useEffect(() => {
    api.apiGet('/dashboard/stats').then(setStats).catch(() => setErr(true))
  }, [])

  if (err) return <p className="text-error">Impossible de charger le tableau de bord.</p>
  if (!stats) return <p className="text-on-surface-variant">Chargement…</p>

  const t = stats.totals
  const d = stats.emotion_distribution
  const hasData = (d.Negative + d.Neutral + d.Positive) > 0
  const donut = [
    { label: 'Positif', value: d.Positive, color: '#10b981' },
    { label: 'Négatif', value: d.Negative, color: '#ef4444' },
    { label: 'Neutre', value: d.Neutral, color: '#64748b' },
  ]
  const timeline = stats.mood_timeline.map((p) => ({ ...p, label: `#${p.call_id}` }))

  return (
    <div className="space-y-stack-lg">
      <div>
        <h1 className="font-display text-headline-lg text-on-surface mb-1">Tableau de bord</h1>
        <p className="text-sm text-on-surface-variant opacity-80">
          Vue d'ensemble de la qualité émotionnelle — calculée sur les appels analysés.
        </p>
      </div>

      {/* KPI cards (all real counts from the DB) */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-stack-md">
        <StatCard index={0} icon="phone_in_talk" label="Appels totaux" value={t.calls}
                  sub={`${t.analyzed} analysé${t.analyzed > 1 ? 's' : ''}`} />
        <StatCard index={1} icon="check_circle" label="Analysés" value={t.analyzed} tone="emerald"
                  sub="Rapports disponibles" />
        <StatCard index={2} icon="flag" label="À examiner" value={t.review_worthy} tone="orange"
                  sub="Appels négatifs / réclamations" />
        <StatCard index={3} icon="support_agent" label="Conseillers" value={t.agents} tone="blue"
                  sub="Équipe supervisée" />
      </div>

      {/* Trend + distribution */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-stack-md items-stretch">
        <div className="card card-enter p-container-padding lg:col-span-2" style={{ animationDelay: '160ms' }}>
          <div className="flex items-center justify-between mb-stack-md flex-wrap gap-2">
            <ChartHead icon="bar_chart" title="Humeur client par appel" />
            <div className="flex items-center gap-4 font-mono text-[10px] uppercase tracking-wide text-on-surface-variant">
              <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full bg-emerald-500 inline-block" /> Positif</span>
              <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full bg-slate-500 inline-block" /> Neutre</span>
              <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full bg-red-500 inline-block" /> Négatif</span>
            </div>
          </div>
          {timeline.length > 0 ? (
            <MoodBars points={timeline} />
          ) : (
            <EmptyChart label="Aucun appel analysé pour tracer la tendance." />
          )}
          <p className="text-[11px] text-on-surface-variant mt-stack-sm pt-stack-sm border-t border-card-border/60 leading-relaxed">
            Un appel = une barre. La zone <span className="text-red-400 font-medium">rouge</span> indique les segments
            négatifs, <span className="text-emerald-400 font-medium">verte</span> positifs,
            <span className="text-slate-400 font-medium"> grise</span> neutres.
          </p>
        </div>

        <div className="card card-enter p-container-padding flex flex-col" style={{ animationDelay: '200ms' }}>
          <div className="mb-stack-md"><ChartHead icon="pie_chart" title="Répartition des émotions" /></div>
          {hasData ? (
            <DonutChart data={donut} centerValue={t.analyzed} centerSub="Analyses" />
          ) : (
            <EmptyChart label="Aucun segment analysé." />
          )}
        </div>
      </div>

      {/* Recent calls */}
      <div className="card card-enter overflow-hidden" style={{ animationDelay: '240ms' }}>
        <div className="flex items-center justify-between p-container-padding border-b border-card-border">
          <ChartHead icon="history" title="Appels récents" />
          <Link to="/appels"
                className="font-mono text-[12px] text-primary rounded-md px-2 py-1 -mx-2 -my-1
                           transition-colors hover:bg-primary-container/10 active:bg-primary-container/20">
            Voir tout
          </Link>
        </div>
        {stats.recent_calls.length === 0 ? (
          <div className="px-6 py-8 text-center text-sm text-on-surface-variant">
            Aucun appel enregistré.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-surface-container-highest/30 section-label">
                <tr>
                  <th className="px-6 py-4">Appel</th>
                  <th className="px-6 py-4">Conseiller</th>
                  <th className="px-6 py-4">Émotion dominante</th>
                  <th className="px-6 py-4">Statut</th>
                  <th className="px-6 py-4">Date</th>
                  <th className="px-6 py-4 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-card-border/60">
                {stats.recent_calls.map((c) => (
                  <tr key={c.id} className="hover:bg-surface-container-high/40 active:bg-surface-container-high/60 transition-colors duration-150">
                    <td className="px-6 py-4 font-mono text-white">#{c.id}</td>
                    <td className="px-6 py-4">{c.agent_name || `#${c.agent_id}`}</td>
                    <td className="px-6 py-4">
                      {c.dominant_emotion ? <EmotionBadge emotion={c.dominant_emotion} /> : <span className="text-on-surface-variant">—</span>}
                    </td>
                    <td className="px-6 py-4"><StatusBadge status={c.status} /></td>
                    <td className="px-6 py-4 text-on-surface-variant">{relTime(c.started_at)}</td>
                    <td className="px-6 py-4 text-right">
                      <Link to={`/calls/${c.id}`}
                            className="inline-flex rounded-md p-1 -m-1 text-on-surface-variant
                                       transition-colors hover:bg-surface-container-high hover:text-primary active:bg-surface-container-highest"
                            title="Ouvrir l'appel">
                        <Icon name="visibility" />
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}

function EmptyChart({ label }) {
  return (
    <div className="h-48 flex flex-col items-center justify-center text-center gap-2 text-on-surface-variant">
      <Icon name="insights" className="text-3xl opacity-40" />
      <span className="text-sm">{label}</span>
    </div>
  )
}
