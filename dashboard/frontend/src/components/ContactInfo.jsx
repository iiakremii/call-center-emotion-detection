import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import Icon from './Icon.jsx'
import StatusBadge from './StatusBadge.jsx'
import EmotionBadge from './EmotionBadge.jsx'
import { apiGet, apiPost, apiDelete } from '../api.js'

function Row({ label, children, last }) {
  return (
    <div className={`flex justify-between items-center gap-3 py-2.5 ${last ? '' : 'border-b border-card-border/50'}`}>
      <span className="text-on-surface-variant text-sm shrink-0">{label}</span>
      <span className="font-mono text-[12px] text-on-surface text-right min-w-0">{children}</span>
    </div>
  )
}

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

const RESOLUTION_STYLES = {
  'résolu': 'bg-emerald-950/30 text-emerald-400 border-emerald-500/20',
  'non résolu': 'bg-[#93000a]/25 text-error border-error/30',
  'escalade': 'bg-amber-950/30 text-amber-400 border-amber-500/20',
  'inconnu': 'bg-surface-container text-on-surface-variant border-outline-variant',
}

// Conversation context (topic / category / summary / resolution / tags) — LLM-extracted,
// assistive & unvalidated, with a keyword fallback. Labelled honestly either way.
function ContextCard({ call }) {
  const [ctx, setCtx] = useState(call.context)
  const [busy, setBusy] = useState(false)
  useEffect(() => setCtx(call.context), [call.id, call.context])

  if (!call.report || !ctx) return null

  const regenerate = async () => {
    setBusy(true)
    try {
      setCtx(await apiPost(`/calls/${call.id}/context`))
    } catch {
      /* keep the current context on failure */
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="card p-container-padding text-sm">
      <div className="flex items-center justify-between mb-5">
        <h3 className="font-display text-[18px] font-semibold text-on-surface flex items-center gap-3">
          <Icon name="forum" className="text-primary" /> Contexte de l'appel
        </h3>
        <button
          onClick={regenerate}
          disabled={busy}
          title="Régénérer le contexte (LLM)"
          className="text-on-surface-variant hover:text-primary transition-colors disabled:opacity-40"
        >
          <Icon name="refresh" className={`text-[18px] ${busy ? 'animate-spin' : ''}`} />
        </button>
      </div>
      <div className="flex flex-col">
        {ctx.topic && <Row label="Motif">{ctx.topic}</Row>}
        <Row label="Catégorie">
          <span className="px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-primary/10 text-primary border border-primary/20">
            {ctx.category || 'Autre'}
          </span>
        </Row>
        <Row label="Issue" last={!ctx.summary && !(ctx.tags || []).length}>
          <span className={`px-3 py-1 rounded-full text-[10px] font-bold uppercase border ${
            RESOLUTION_STYLES[ctx.resolution] || RESOLUTION_STYLES['inconnu']
          }`}>
            {ctx.resolution || 'inconnu'}
          </span>
        </Row>
        {ctx.summary && (
          <div className={`py-2.5 ${(ctx.tags || []).length ? 'border-b border-card-border/50' : ''}`}>
            <div className="text-on-surface-variant text-sm mb-1">Résumé</div>
            <p className="text-[12px] text-on-surface leading-relaxed">{ctx.summary}</p>
          </div>
        )}
        {(ctx.tags || []).length > 0 && (
          <div className="py-2.5 flex flex-wrap gap-1.5">
            {ctx.tags.map((t) => (
              <span key={t} className="px-2 py-0.5 rounded-md text-[10px] bg-surface-container text-on-surface-variant border border-outline-variant">
                {t}
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}

const fmtShortDate = (d) => {
  if (!d) return '—'
  try {
    return new Date(d).toLocaleDateString('fr-FR', { day: '2-digit', month: 'short' })
  } catch {
    return d
  }
}

// The linked client + their recent history — or a search/create widget to link one.
function ClientCard({ call, onChanged }) {
  const [contact, setContact] = useState(call.contact)
  const [linking, setLinking] = useState(false)
  useEffect(() => setContact(call.contact), [call.id, call.contact])

  const unlink = async () => {
    await apiDelete(`/calls/${call.id}/contact`).catch(() => {})
    setContact(null)
    onChanged?.()
  }

  return (
    <div className="card p-container-padding text-sm">
      <h3 className="font-display text-[18px] font-semibold text-on-surface mb-5 flex items-center gap-3">
        <Icon name="account_circle" className="text-primary" /> Client
      </h3>
      {contact ? (
        <div>
          <div className="flex items-center justify-between gap-2">
            <Link to={`/contacts/${contact.id}`} className="flex items-center gap-3 group min-w-0">
              <span className="w-9 h-9 rounded-full bg-primary/10 text-primary flex items-center justify-center font-semibold shrink-0">
                {(contact.name || contact.phone || '?').slice(0, 1).toUpperCase()}
              </span>
              <span className="min-w-0">
                <span className="block font-medium text-on-surface group-hover:text-primary transition-colors truncate">
                  {contact.name || <span className="italic text-on-surface-variant">Sans nom</span>}
                </span>
                <span className="block font-mono text-[11px] text-on-surface-variant">{contact.phone || '—'}</span>
              </span>
            </Link>
            <button onClick={unlink} title="Délier ce client"
                    className="text-on-surface-variant hover:text-error transition-colors shrink-0">
              <Icon name="link_off" className="text-[18px]" />
            </button>
          </div>
          {(contact.recent_calls || []).length > 0 && (
            <div className="mt-4 pt-3 border-t border-card-border/50">
              <div className="section-label mb-2">Appels précédents</div>
              <ul className="space-y-1.5">
                {contact.recent_calls.map((rc) => (
                  <li key={rc.id}>
                    <Link to={`/calls/${rc.id}`} className="flex items-center justify-between gap-2 text-[12px] hover:text-primary group">
                      <span className="truncate text-on-surface-variant group-hover:text-primary">
                        {fmtShortDate(rc.started_at)} — {rc.topic || rc.category || `appel #${rc.id}`}
                      </span>
                      {rc.dominant_emotion && <EmotionBadge emotion={rc.dominant_emotion} />}
                    </Link>
                  </li>
                ))}
              </ul>
            </div>
          )}
          <Link to={`/contacts/${contact.id}`}
                className="mt-3 inline-flex items-center gap-1 text-xs text-primary hover:underline">
            Voir la fiche client <Icon name="chevron_right" className="text-[14px]" />
          </Link>
        </div>
      ) : (
        <LinkContactWidget callId={call.id} busy={linking} setBusy={setLinking}
                           onLinked={(ct) => { setContact({ ...ct, id: ct.contact_id, recent_calls: [] }); onChanged?.() }} />
      )}
    </div>
  )
}

// Searchable combobox over /contacts + inline create — links the call in one click.
function LinkContactWidget({ callId, busy, setBusy, onLinked }) {
  const [q, setQ] = useState('')
  const [options, setOptions] = useState([])
  const [creating, setCreating] = useState(false)
  const debounce = useRef(null)

  useEffect(() => {
    clearTimeout(debounce.current)
    debounce.current = setTimeout(() => {
      apiGet(`/contacts?q=${encodeURIComponent(q)}`).then(setOptions).catch(() => setOptions([]))
    }, 250)
    return () => clearTimeout(debounce.current)
  }, [q])

  const link = async (contactId) => {
    setBusy(true)
    try {
      const r = await apiPost(`/calls/${callId}/contact`, { json: { contact_id: contactId } })
      onLinked(r)
    } finally {
      setBusy(false)
    }
  }

  const createAndLink = async (e) => {
    e.preventDefault()
    if (!q.trim()) return
    setBusy(true)
    try {
      const isPhone = /^\+?\d{6,15}$/.test(q.trim())
      const r = await apiPost(`/calls/${callId}/contact`,
        { json: isPhone ? { phone: q.trim() } : { name: q.trim() } })
      onLinked(r)
    } finally {
      setBusy(false)
      setCreating(false)
    }
  }

  return (
    <div>
      <p className="text-xs text-on-surface-variant mb-2">
        Aucun client lié. Recherchez un contact ou créez-le :
      </p>
      <input
        className="input"
        placeholder="Nom ou téléphone…"
        value={q}
        onChange={(e) => { setQ(e.target.value); setCreating(false) }}
      />
      {q.trim() && (
        <ul className="mt-2 space-y-1 max-h-44 overflow-y-auto">
          {options.map((c) => (
            <li key={c.id}>
              <button
                onClick={() => link(c.id)}
                disabled={busy}
                className="w-full text-left px-3 py-2 rounded-lg hover:bg-surface-container text-[12px] flex items-center justify-between gap-2"
              >
                <span className="truncate">{c.name || <i>Sans nom</i>}</span>
                <span className="font-mono text-[11px] text-on-surface-variant shrink-0">{c.phone || ''}</span>
              </button>
            </li>
          ))}
          <li>
            <button
              onClick={createAndLink}
              disabled={busy || creating}
              className="w-full text-left px-3 py-2 rounded-lg hover:bg-primary/10 text-[12px] text-primary flex items-center gap-1.5"
            >
              <Icon name="person_add" className="text-[14px]" />
              Créer « {q.trim()} » et lier
            </button>
          </li>
        </ul>
      )}
    </div>
  )
}

// Calabrio-style left panel — client-centric: contact facts + the customer's sentiment.
// No agent scoring, no screen capture (features we don't have / didn't validate).
export default function ContactInfo({ call }) {
  const r = call.report
  const dom = r?.summary_json?.dominant_emotion
  const complaint = r?.complaint_json?.is_complaint
  const review = call.review_worthy   // backend rule, respects the configurable threshold

  return (
    <div className="space-y-6 xl:sticky xl:top-6">
      {/* Contact facts */}
      <div className="card p-container-padding text-sm">
        <h2 className="font-display text-[18px] font-semibold text-on-surface mb-5 flex items-center gap-3">
          <Icon name="person" className="text-primary" /> Détails du contact
        </h2>
        <div className="flex flex-col">
          <Row label="Référence">#{call.id}</Row>
          <Row label="Date">{fmtDate(call.started_at)}</Row>
          <Row label="Durée">{fmtDur(call.duration)}</Row>
          <Row label="Canal">
            <span className="inline-flex items-center gap-1">
              <Icon name="mic" className="text-[16px] text-on-surface-variant" /> Voix
            </span>
          </Row>
          <Row label="Direction">Entrant</Row>
          <Row label="Agent"><span className="text-primary">{call.agent_name || `#${call.agent_id}`}</span></Row>
          <Row label="Statut"><StatusBadge status={call.status} /></Row>
          <Row label="Fichier" last>
            <span className="inline-flex items-center gap-1 text-primary break-all justify-end">
              <Icon name="audio_file" className="text-[14px] shrink-0" />
              <span className="text-[11px]">{call.audio_path?.split(/[\\/]/).pop()}</span>
            </span>
          </Row>
        </div>
      </div>

      {/* Customer sentiment */}
      <div className="card p-container-padding text-sm">
        <h3 className="font-display text-[18px] font-semibold text-on-surface mb-5 flex items-center gap-3">
          <Icon name="bar_chart" className="text-red-400" /> Ressenti client
        </h3>
        {r ? (
          <div className="flex flex-col">
            <Row label="Émotion dominante">{dom ? <EmotionBadge emotion={dom} /> : '—'}</Row>
            <Row label="Évaluation" last={!complaint && !(review && call.review_reason)}>
              <span className={`px-3 py-1 rounded-full text-[10px] font-bold uppercase border ${
                review
                  ? 'bg-[#93000a]/25 text-error border-error/30'
                  : 'bg-emerald-950/30 text-emerald-400 border-emerald-500/20'
              }`}>
                {review ? 'À examiner' : 'RAS'}
              </span>
            </Row>
            {review && call.review_reason && (
              <Row label="Motif" last={!complaint}>
                <span className="text-on-surface-variant text-[11px]">{call.review_reason}</span>
              </Row>
            )}
            {complaint && <Row label="Réclamation" last>Oui ({r.complaint_json.count})</Row>}
          </div>
        ) : (
          <div className="text-xs text-on-surface-variant py-2">Pas encore analysé.</div>
        )}
      </div>

      {/* Linked client + their history */}
      <ClientCard call={call} />

      {/* Conversation context (topic / category / résumé / resolution) */}
      <ContextCard call={call} />
    </div>
  )
}
