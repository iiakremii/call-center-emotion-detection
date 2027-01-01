import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import * as api from '../api.js'
import Icon from './Icon.jsx'

const relTime = (iso) => {
  if (!iso) return '—'
  const diff = (Date.now() - new Date(iso).getTime()) / 1000
  if (diff < 3600) return `il y a ${Math.max(1, Math.floor(diff / 60))} min`
  if (diff < 86400) return `il y a ${Math.floor(diff / 3600)} h`
  return new Date(iso).toLocaleDateString('fr-FR')
}

// Severity → glow chip + accent colours (DESIGN.md "Glow" sentiment style).
const sev = (s) =>
  s >= 1.0
    ? { label: 'Élevée', high: true,
        chip: 'bg-[#93000a]/25 border-error/30 text-error',
        num: 'text-error', circle: 'bg-error-container/20 border-error/20', icon: 'text-error' }
    : s >= 0.6
    ? { label: 'Moyenne',
        chip: 'bg-[#7a3000]/25 border-primary-container/30 text-primary',
        num: 'text-primary', circle: 'bg-primary-container/10 border-primary/20', icon: 'text-primary-fixed-dim' }
    : { label: 'Faible',
        chip: 'bg-surface-container-high/50 border-card-border text-on-surface-variant',
        num: 'text-on-surface', circle: 'bg-surface-container-high border-card-border', icon: 'text-on-surface-variant' }

const initials = (name) =>
  (name || '?').split(/\s+/).map((w) => w[0]).slice(0, 2).join('').toUpperCase()

const COLS = 'grid-cols-[1.5fr_1fr_1fr_1fr_1fr_0.7fr]'
const PAGE_SIZE = 8

export default function ReviewQueue() {
  const [data, setData] = useState(null)
  const [err, setErr] = useState(false)
  const [hideResolved, setHideResolved] = useState(true)
  const [page, setPage] = useState(1)

  useEffect(() => {
    api.apiGet('/queue').then(setData).catch(() => setErr(true))
  }, [])

  const rows = useMemo(() => {
    if (!data) return []
    return hideResolved ? data.items.filter((i) => !i.feedback) : data.items
  }, [data, hideResolved])

  // Reset to the first page whenever the filtered set changes.
  useEffect(() => { setPage(1) }, [hideResolved, data])

  // ── insight cards, all computed from the real queue payload (no mock data) ──
  const sevDist = useMemo(() => {
    const open = (data?.items || []).filter((i) => !i.feedback)
    let high = 0, med = 0, low = 0
    for (const i of open) (i.severity >= 1 ? high++ : i.severity >= 0.6 ? med++ : low++)
    return { high, med, low, max: Math.max(1, high, med, low) }
  }, [data])

  const topAgents = useMemo(() => {
    const m = {}
    for (const i of data?.items || []) {
      const k = i.agent_name || `#${i.agent_id}`
      if (!m[k]) m[k] = { name: k, count: 0, negSum: 0 }
      m[k].count++; m[k].negSum += i.neg_pct || 0
    }
    return Object.values(m)
      .map((a) => ({ ...a, neg: Math.round(a.negSum / a.count) }))
      .sort((a, b) => b.count - a.count || b.neg - a.neg)
      .slice(0, 3)
  }, [data])

  const complaintRate = useMemo(() => {
    const items = data?.items || []
    return items.length ? items.filter((i) => i.is_complaint).length / items.length : 0
  }, [data])

  if (err) return <p className="text-error">Impossible de charger la file.</p>
  if (!data) return <p className="text-on-surface-variant">Chargement…</p>

  const alert = complaintRate > 0.15
  const ratePct = Math.round(complaintRate * 100)

  // Pagination (client-side over the filtered rows).
  const totalPages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE))
  const curPage = Math.min(page, totalPages)
  const pageRows = rows.slice((curPage - 1) * PAGE_SIZE, curPage * PAGE_SIZE)
  const firstIdx = rows.length === 0 ? 0 : (curPage - 1) * PAGE_SIZE + 1
  const lastIdx = Math.min(curPage * PAGE_SIZE, rows.length)

  return (
    <div className="space-y-stack-lg relative">
      {/* Ambient orange glow, top-right (DESIGN.md "Mission Control" depth). */}
      <div className="absolute -top-10 right-0 w-[600px] h-[600px] bg-primary-container/5 blur-[120px] pointer-events-none -z-10" />

      {/* Header */}
      <div className="flex justify-between items-end flex-wrap gap-4">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <Icon name="flag" className="text-primary" />
            <h1 className="font-display text-headline-lg text-on-surface">À traiter</h1>
          </div>
          <p className="text-sm text-on-surface-variant">
            Les appels « à examiner », du plus sévère au moins sévère.{' '}
            <span className="text-primary font-bold">
              {data.unresolved} non traité{data.unresolved > 1 ? 's' : ''} sur {data.count}.
            </span>
          </p>
        </div>
        <div className="flex items-center gap-stack-md pb-1">
          <label className="flex items-center gap-2 text-sm text-on-surface-variant cursor-pointer group">
            <input type="checkbox" className="accent-primary-container rounded-sm" checked={hideResolved}
                   onChange={(e) => setHideResolved(e.target.checked)} />
            <span className="group-hover:text-on-surface transition-colors">Masquer les appels déjà traités</span>
          </label>
          <button
            onClick={() => api.downloadFile('/feedback/export.csv', 'feedback_superviseur.csv')}
            className="btn-soft"
            title="Exporter les avis du superviseur (données de réentraînement)"
          >
            <Icon name="download" className="text-[18px]" /> Exporter le feedback (CSV)
          </button>
        </div>
      </div>

      {/* Queue table (grid layout, full-row clickable) */}
      <div className="card overflow-hidden shadow-card">
        <div className="overflow-x-auto">
          <div className="min-w-[760px]">
            {/* Column header */}
            <div className={`grid ${COLS} bg-surface-container-high/40 border-b border-card-border p-4 section-label`}>
              <div>Appel</div>
              <div className="text-center">Sévérité</div>
              <div className="text-center">% Négatif</div>
              <div className="text-center">Réclamation</div>
              <div className="text-center">Moments</div>
              <div className="text-right">État</div>
            </div>

            <div className="divide-y divide-card-border/60">
              {rows.length === 0 && (
                <div className="px-5 py-12 text-center text-on-surface-variant">
                  <Icon name="task_alt" className="text-3xl opacity-40 block mb-2 mx-auto" />
                  {data.count === 0 ? 'Aucun appel à examiner. ' : 'Tout est traité. '}
                  Rien dans la file.
                </div>
              )}
              {pageRows.map((c) => {
                const sv = sev(c.severity)
                return (
                  <Link key={c.id} to={`/calls/${c.id}`}
                        className={`grid ${COLS} items-center p-4 hover:bg-secondary-container/20 transition-colors group`}>
                    {/* Appel */}
                    <div className="flex items-center gap-4 min-w-0">
                      <div className={`w-10 h-10 rounded-full flex items-center justify-center border shrink-0 ${sv.circle}`}>
                        <Icon name="call" fill className={`text-[18px] ${sv.icon}`} />
                      </div>
                      <div className="min-w-0">
                        <p className="font-bold text-on-surface group-hover:text-primary transition-colors truncate flex items-center gap-2">
                          Appel #{c.id}
                          {c.repeat && (
                            <span className="inline-flex items-center gap-0.5 text-[10px] font-semibold text-amber-600 bg-amber-100 px-1.5 py-0.5 rounded-full"
                                  title="Le client a rappelé au sujet du même problème">
                              <Icon name="replay" className="text-[12px]" /> récurrent
                            </span>
                          )}
                        </p>
                        <p className="text-xs text-on-surface-variant truncate">
                          {c.agent_name || `#${c.agent_id}`} · {relTime(c.started_at)}
                        </p>
                      </div>
                    </div>
                    {/* Sévérité */}
                    <div className="text-center">
                      <span className={`inline-block px-3 py-1 rounded-full text-[10px] font-bold uppercase tracking-wider border ${sv.chip}`}
                            title={c.reason || 'À examiner'}>{sv.label}</span>
                    </div>
                    {/* % négatif */}
                    <div className={`text-center font-mono text-xl font-semibold tabular-nums ${sv.num}`}>{c.neg_pct}%</div>
                    {/* Réclamation */}
                    <div className="text-center">
                      {c.is_complaint
                        ? <Icon name="report" className={`text-error ${sv.high ? 'motion-safe:animate-pulse' : 'opacity-70'}`} />
                        : <span className="text-on-surface-variant">—</span>}
                    </div>
                    {/* Moments */}
                    <div className="text-center font-mono tabular-nums text-on-surface">{c.critical || 0}</div>
                    {/* État */}
                    <div className="flex items-center justify-end gap-2">
                      {c.feedback
                        ? <span className="inline-flex items-center gap-1 text-[10px] text-emerald-400 bg-emerald-950/30 border border-emerald-500/20 px-2 py-0.5 rounded-full">
                            <Icon name="check" className="text-[12px]" /> traité
                          </span>
                        : <span className="text-xs text-on-surface-variant italic">à traiter</span>}
                      <Icon name="chevron_right" className="text-on-surface-variant group-hover:translate-x-1 transition-transform" />
                    </div>
                  </Link>
                )
              })}
            </div>
          </div>
        </div>
        {rows.length > 0 && (
          <div className="px-4 py-3 border-t border-card-border bg-surface-container-low/40 flex justify-between items-center flex-wrap gap-3">
            <span className="text-xs text-on-surface-variant">
              Affichage de {firstIdx}–{lastIdx} sur {rows.length} appel{rows.length > 1 ? 's' : ''}
              {hideResolved && data.count > data.unresolved && ` · ${data.count - data.unresolved} traité(s) masqué(s)`}
            </span>
            {totalPages > 1 && (
              <div className="flex items-center gap-2">
                <button onClick={() => setPage(curPage - 1)} disabled={curPage <= 1}
                        className="p-1 border border-card-border rounded disabled:opacity-30 hover:bg-secondary-container transition-colors"
                        aria-label="Page précédente">
                  <Icon name="chevron_left" className="text-[18px]" />
                </button>
                {Array.from({ length: totalPages }, (_, i) => i + 1).map((p) => (
                  <button key={p} onClick={() => setPage(p)}
                          className={`min-w-[28px] px-2 py-1 text-xs rounded transition-colors ${
                            p === curPage
                              ? 'bg-primary text-on-primary-fixed font-bold'
                              : 'text-on-surface-variant hover:bg-secondary-container'
                          }`}>
                    {p}
                  </button>
                ))}
                <button onClick={() => setPage(curPage + 1)} disabled={curPage >= totalPages}
                        className="p-1 border border-card-border rounded disabled:opacity-30 hover:bg-secondary-container transition-colors"
                        aria-label="Page suivante">
                  <Icon name="chevron_right" className="text-[18px]" />
                </button>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Secondary insights — derived from the real queue payload */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-stack-md">
        {/* Severity distribution */}
        <div className="card p-container-padding flex flex-col gap-base">
          <h3 className="section-label flex justify-between items-center">
            Sévérité de la file
            <span className="font-mono text-on-surface-variant normal-case tracking-normal">{data.unresolved} en attente</span>
          </h3>
          <div className="flex-1 flex items-end justify-around gap-3 h-24 mt-stack-sm">
            {[
              { k: 'Élevée', v: sevDist.high, c: 'bg-error/50 border-error' },
              { k: 'Moyenne', v: sevDist.med, c: 'bg-primary-container/40 border-primary-container' },
              { k: 'Faible', v: sevDist.low, c: 'bg-secondary-container border-outline-variant' },
            ].map((b) => (
              <div key={b.k} className="flex-1 flex flex-col items-center justify-end h-full gap-1">
                <span className="text-[11px] font-mono text-on-surface">{b.v}</span>
                <div className={`w-full rounded-t border-t-2 ${b.c}`}
                     style={{ height: `${Math.max(6, (b.v / sevDist.max) * 100)}%` }} />
                <span className="text-[9px] font-mono uppercase text-on-surface-variant">{b.k}</span>
              </div>
            ))}
          </div>
        </div>

        {/* Top at-risk agents */}
        <div className="card p-container-padding">
          <h3 className="section-label mb-stack-md">Top conseillers à risque</h3>
          <div className="space-y-3">
            {topAgents.length === 0 && <p className="text-xs text-on-surface-variant">Aucun appel dans la file.</p>}
            {topAgents.map((a) => (
              <div key={a.name} className="flex items-center justify-between">
                <div className="flex items-center gap-2 min-w-0">
                  <div className="w-6 h-6 rounded-full bg-secondary-container flex items-center justify-center text-[9px] font-bold text-on-surface-variant shrink-0">
                    {initials(a.name)}
                  </div>
                  <span className="text-sm truncate">{a.name}</span>
                </div>
                <span className={`text-xs font-mono font-bold whitespace-nowrap ${a.neg >= 60 ? 'text-error' : a.neg >= 40 ? 'text-primary' : 'text-on-surface-variant'}`}>
                  {a.count} appel{a.count > 1 ? 's' : ''} / {a.neg}% nég
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* Threshold alert (real complaint rate over the queue) */}
        <div className="card p-container-padding flex flex-col items-center justify-center text-center">
          <div className={`w-12 h-12 rounded-full flex items-center justify-center mb-stack-sm border ${
            alert ? 'bg-error/10 border-error shadow-[0_0_20px_rgba(255,180,171,0.2)]' : 'bg-emerald-500/10 border-emerald-500/40'
          }`}>
            <Icon name={alert ? 'warning' : 'check_circle'} className={alert ? 'text-error motion-safe:animate-bounce' : 'text-emerald-400'} />
          </div>
          <h3 className="font-bold text-on-surface">{alert ? 'Alerte de seuil' : 'Seuil normal'}</h3>
          <p className="text-xs text-on-surface-variant max-w-[220px] mt-1">
            Taux de réclamation de la file :{' '}
            <span className={`font-mono font-bold ${alert ? 'text-error' : 'text-emerald-400'}`}>{ratePct}%</span>
            {alert ? ' — au-dessus du seuil de 15 %.' : ' — sous le seuil de 15 %.'}
          </p>
        </div>
      </div>
    </div>
  )
}
