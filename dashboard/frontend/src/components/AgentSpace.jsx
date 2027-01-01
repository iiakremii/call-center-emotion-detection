import { useEffect, useMemo, useState } from 'react'
import { Link, Outlet, useNavigate, useParams } from 'react-router-dom'
import * as api from '../api.js'
import { useAuth } from '../auth.jsx'
import Icon from './Icon.jsx'
import EmotionBadge from './EmotionBadge.jsx'
import StatusBadge from './StatusBadge.jsx'
import Skeleton from './Skeleton.jsx'
import { PerformancePanel } from './AgentCalls.jsx'
import CallOverview from './CallOverview.jsx'
import CallSignals from './CallSignals.jsx'
import WaveformPlayer from './WaveformPlayer.jsx'
import Transcription from './Transcription.jsx'

const fmtDur = (s) =>
  s == null ? '—' : `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`
const fmtDate = (d) => {
  if (!d) return '—'
  try {
    return new Date(d).toLocaleString('fr-FR', { dateStyle: 'medium', timeStyle: 'short' })
  } catch {
    return d
  }
}

// ── The agent shell: minimal top bar, no management nav (queue/clients/settings are
//    supervisor artifacts — the corresponding APIs would refuse the agent token anyway). ──
export function AgentLayout() {
  const { name, logout } = useAuth()
  const nav = useNavigate()
  return (
    <div className="min-h-screen bg-surface">
      <header className="sticky top-0 z-30 bg-surface-container-lowest/95 backdrop-blur border-b border-outline-variant">
        <div className="max-w-5xl mx-auto px-4 h-14 flex items-center justify-between gap-3">
          <Link to="/" className="flex items-center gap-2.5">
            <Icon name="graphic_eq" className="text-primary" />
            <span className="font-display font-bold text-on-surface">Mon espace conseiller</span>
          </Link>
          <div className="flex items-center gap-3">
            <span className="text-sm text-on-surface-variant hidden sm:block">
              <Icon name="person" className="text-[16px] align-middle mr-1" />{name}
            </span>
            <button onClick={() => { logout(); nav('/login') }} className="btn btn-soft">
              <Icon name="logout" className="text-[18px]" /> Déconnexion
            </button>
          </div>
        </div>
      </header>
      <main className="max-w-5xl mx-auto p-4 md:p-6">
        <Outlet />
      </main>
    </div>
  )
}

// ── Home: my performance + my calls (read-only). ─────────────────────────────────────
export function AgentHome() {
  const [calls, setCalls] = useState(null)
  const [emotion, setEmotion] = useState('')

  useEffect(() => {
    api.apiGet('/me/calls').then(setCalls).catch(() => setCalls([]))
  }, [])

  const filtered = useMemo(
    () => (calls || []).filter((c) => !emotion || c.dominant_emotion === emotion),
    [calls, emotion],
  )

  if (!calls)
    return (
      <div className="space-y-5">
        <Skeleton className="h-8 w-64" />
        <Skeleton className="h-40 w-full" />
        <Skeleton className="h-64 w-full" />
      </div>
    )

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-on-surface">Ma performance</h1>
        <p className="text-sm text-on-surface-variant mt-0.5">
          Les mêmes indicateurs transparents que voit le superviseur — sur vos appels uniquement.
        </p>
      </div>

      <PerformancePanel endpoint="/me/performance" />

      <div className="flex items-center justify-between gap-3 flex-wrap">
        <h2 className="text-xl font-semibold text-on-surface">Mes appels</h2>
        <select className="input w-auto" value={emotion} onChange={(e) => setEmotion(e.target.value)}>
          <option value="">Toutes émotions</option>
          <option value="Negative">Négatif</option>
          <option value="Neutral">Neutre</option>
          <option value="Positive">Positif</option>
        </select>
      </div>

      <div className="card overflow-hidden">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left section-label border-b border-outline-variant bg-surface-container-low">
              <th className="px-5 py-3 font-semibold">Appel</th>
              <th className="px-5 py-3 font-semibold">Date</th>
              <th className="px-5 py-3 font-semibold">Durée</th>
              <th className="px-5 py-3 font-semibold">Émotion client</th>
              <th className="px-5 py-3 font-semibold">Statut</th>
              <th className="px-5 py-3" />
            </tr>
          </thead>
          <tbody>
            {filtered.length === 0 && (
              <tr>
                <td colSpan={6} className="px-5 py-8 text-center text-on-surface-variant">
                  Aucun appel.
                </td>
              </tr>
            )}
            {filtered.map((c) => (
              <tr key={c.id} className="border-b border-outline-variant/60 last:border-0 hover:bg-surface-container-low transition-colors">
                <td className="px-5 py-3">
                  <Link to={`/calls/${c.id}`} className="font-medium text-on-surface hover:text-primary">
                    Appel #{c.id}
                    {c.category && <span className="block text-xs text-on-surface-variant">{c.category}</span>}
                  </Link>
                </td>
                <td className="px-5 py-3 text-xs text-on-surface-variant">{fmtDate(c.started_at)}</td>
                <td className="px-5 py-3 tabular-nums text-on-surface-variant">{fmtDur(c.duration)}</td>
                <td className="px-5 py-3">
                  {c.dominant_emotion ? <EmotionBadge emotion={c.dominant_emotion} /> : '—'}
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
      </div>

      <p className="text-[11px] text-on-surface-variant/70 flex items-center gap-1">
        <Icon name="info" className="text-[13px]" />
        Lecture seule. Les émotions affichées sont celles des clients — les mêmes chiffres que
        voit votre superviseur.
      </p>
    </div>
  )
}

// ── Read-only view of ONE own call (no feedback form, no client identity). ───────────
export function AgentCallDetail() {
  const { callId } = useParams()
  const [call, setCall] = useState(null)
  const [err, setErr] = useState(false)

  useEffect(() => {
    setCall(null)
    api.apiGet(`/me/calls/${callId}`).then(setCall).catch(() => setErr(true))
  }, [callId])

  if (err) return <p className="text-error">Appel introuvable.</p>
  if (!call)
    return (
      <div className="space-y-5">
        <Skeleton className="h-8 w-48" />
        <Skeleton className="h-64 w-full" />
      </div>
    )

  const r = call.report
  const ctx = call.context
  // Same rule as the supervisor view: negative segments that are tense or complaint-heavy.
  const criticalCount = (call.segments || []).filter((s) =>
    s.emotion === 'Negative' &&
    ((s.prosody_json?.stress_score || 0) >= 0.5 || (s.complaint_score || 0) >= 0.5)).length

  return (
    <div className="space-y-5">
      <Link to="/" className="inline-flex items-center gap-1 text-sm text-on-surface-variant hover:text-primary">
        <Icon name="arrow_back" className="text-[18px]" /> Mes appels
      </Link>
      <div>
        <h1 className="text-2xl font-semibold text-on-surface">Appel #{call.id}</h1>
        <p className="text-sm text-on-surface-variant mt-0.5">
          {fmtDate(call.started_at)} · {fmtDur(call.duration)}
        </p>
      </div>

      {!r ? (
        <div className="card p-8 text-center text-on-surface-variant">
          Cet appel n'a pas encore été analysé.
        </div>
      ) : (
        <>
          {ctx && (ctx.topic || ctx.summary) && (
            <div className="card p-5">
              <h3 className="font-semibold text-on-surface flex items-center gap-2 mb-2">
                <Icon name="forum" className="text-primary" /> Contexte
              </h3>
              {ctx.topic && <p className="text-sm text-on-surface font-medium">{ctx.topic}</p>}
              {ctx.summary && <p className="text-sm text-on-surface-variant mt-1">{ctx.summary}</p>}
            </div>
          )}
          <CallOverview report={r} criticalCount={criticalCount} review={call.review_worthy} factors={call.verdict_factors} />
          <CallSignals call={call} />
          <WaveformPlayer callId={call.id} audioPath={`/me/calls/${call.id}/audio`} />
          <Transcription segments={call.segments} />
        </>
      )}
    </div>
  )
}
