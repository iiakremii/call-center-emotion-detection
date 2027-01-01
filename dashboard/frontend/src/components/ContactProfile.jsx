import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import * as api from '../api.js'
import Icon from './Icon.jsx'
import EmotionBadge from './EmotionBadge.jsx'
import Skeleton from './Skeleton.jsx'

const fmtDate = (d) => {
  if (!d) return '—'
  try {
    return new Date(d).toLocaleString('fr-FR', { dateStyle: 'medium', timeStyle: 'short' })
  } catch {
    return d
  }
}
const fmtDur = (s) =>
  s == null ? '—' : `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`

const RESOLUTION_STYLES = {
  'résolu': 'text-emerald-500',
  'non résolu': 'text-error',
  'escalade': 'text-amber-500',
}

// Client profile — identity + the full call timeline: what they called about each time,
// how it felt, whether it was resolved, and repeat-call badges ("a rappelé au sujet de X").
export default function ContactProfile() {
  const { contactId } = useParams()
  const [data, setData] = useState(null)
  const [err, setErr] = useState(false)
  const [editing, setEditing] = useState(false)

  const load = () =>
    api.apiGet(`/contacts/${contactId}`).then(setData).catch(() => setErr(true))
  useEffect(() => { load() }, [contactId])

  if (err) return <p className="text-error">Contact introuvable.</p>
  if (!data)
    return (
      <div className="space-y-5">
        <Skeleton className="h-8 w-64" />
        <div className="card p-5 space-y-3">
          {Array.from({ length: 4 }).map((_, i) => <Skeleton key={i} className="h-6 w-full" />)}
        </div>
      </div>
    )

  const { contact, calls } = data
  const repeats = calls.filter((c) => c.repeat?.is_repeat).length

  return (
    <div className="space-y-6">
      <Link to="/contacts" className="inline-flex items-center gap-1 text-sm text-on-surface-variant hover:text-primary">
        <Icon name="arrow_back" className="text-[18px]" /> Clients
      </Link>

      {/* Header */}
      <div className="card p-container-padding flex items-start justify-between gap-4 flex-wrap">
        <div className="flex items-center gap-4">
          <span className="w-14 h-14 rounded-full bg-primary/10 text-primary flex items-center justify-center text-xl font-bold">
            {(contact.name || contact.phone || '?').slice(0, 1).toUpperCase()}
          </span>
          <div>
            <h1 className="text-2xl font-semibold text-on-surface">
              {contact.name || <span className="italic text-on-surface-variant">Sans nom</span>}
            </h1>
            <p className="font-mono text-sm text-on-surface-variant mt-0.5">{contact.phone || 'Téléphone inconnu'}</p>
            {contact.note && <p className="text-xs text-on-surface-variant mt-1">{contact.note}</p>}
          </div>
        </div>
        <div className="flex items-center gap-4">
          <div className="text-center">
            <div className="text-2xl font-bold text-on-surface tabular-nums">{contact.call_count}</div>
            <div className="section-label">Appels</div>
          </div>
          {repeats > 0 && (
            <div className="text-center">
              <div className="text-2xl font-bold text-amber-500 tabular-nums">{repeats}</div>
              <div className="section-label">Récurrents</div>
            </div>
          )}
          <button onClick={() => setEditing(true)} className="btn btn-soft" title="Modifier le contact">
            <Icon name="edit" className="text-[18px]" /> Modifier
          </button>
        </div>
      </div>

      {/* Timeline */}
      <div className="card p-container-padding">
        <h2 className="font-display text-[18px] font-semibold text-on-surface mb-5 flex items-center gap-3">
          <Icon name="history" className="text-primary" /> Historique des appels
        </h2>
        {calls.length === 0 ? (
          <p className="text-sm text-on-surface-variant py-4">
            Aucun appel lié. Liez un appel à ce client depuis sa page d'appel.
          </p>
        ) : (
          <ol className="relative ml-3 border-l border-outline-variant">
            {calls.map((c) => (
              <li key={c.id} className="pl-6 pb-6 last:pb-0 relative">
                <span className={`absolute -left-[7px] top-1.5 w-3.5 h-3.5 rounded-full border-2 border-surface ${
                  c.dominant_emotion === 'Negative' ? 'bg-error'
                    : c.dominant_emotion === 'Positive' ? 'bg-emerald-500' : 'bg-primary/60'
                }`} />
                <div className="flex items-start justify-between gap-3 flex-wrap">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 flex-wrap">
                      <Link to={`/calls/${c.id}`} className="font-medium text-on-surface hover:text-primary">
                        Appel #{c.id}
                      </Link>
                      {c.dominant_emotion && <EmotionBadge emotion={c.dominant_emotion} />}
                      {c.review_worthy && (
                        <span className="inline-flex items-center gap-0.5 text-[10px] font-medium text-error bg-error-container/40 px-1.5 py-0.5 rounded-full">
                          <Icon name="flag" className="text-[12px]" /> à examiner
                        </span>
                      )}
                      {c.repeat?.is_repeat && (
                        <span
                          className="inline-flex items-center gap-0.5 text-[10px] font-semibold text-amber-600 bg-amber-100 px-1.5 py-0.5 rounded-full"
                          title={`A rappelé au sujet du même problème (${c.repeat.matched_on}) — appel précédent #${c.repeat.prev_call_id}`}
                        >
                          <Icon name="replay" className="text-[12px]" /> appel récurrent
                        </span>
                      )}
                    </div>
                    <p className="text-sm text-on-surface mt-1">
                      {c.topic || <span className="text-on-surface-variant italic">Motif non extrait</span>}
                      {c.category && <span className="text-on-surface-variant"> — {c.category}</span>}
                    </p>
                    {c.repeat?.is_repeat && (
                      <p className="text-xs text-amber-600 mt-0.5">
                        A rappelé au sujet du même problème ({c.repeat.matched_on}) —{' '}
                        <Link to={`/calls/${c.repeat.prev_call_id}`} className="underline hover:text-primary">
                          voir l'appel précédent
                        </Link>
                      </p>
                    )}
                  </div>
                  <div className="text-right text-xs text-on-surface-variant shrink-0">
                    <div>{fmtDate(c.started_at)}</div>
                    <div className="mt-0.5">
                      {fmtDur(c.duration)}
                      {c.agent_name && <> · {c.agent_name}</>}
                      {c.resolution && c.resolution !== 'inconnu' && (
                        <span className={`ml-1 font-semibold ${RESOLUTION_STYLES[c.resolution] || ''}`}>
                          · {c.resolution}
                        </span>
                      )}
                    </div>
                  </div>
                </div>
              </li>
            ))}
          </ol>
        )}
      </div>

      {editing && (
        <EditContactModal
          contact={contact}
          onClose={() => setEditing(false)}
          onSaved={() => { setEditing(false); load() }}
        />
      )}
    </div>
  )
}

function EditContactModal({ contact, onClose, onSaved }) {
  const [name, setName] = useState(contact.name || '')
  const [phone, setPhone] = useState(contact.phone || '')
  const [note, setNote] = useState(contact.note || '')
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)

  const submit = async (e) => {
    e.preventDefault()
    setBusy(true)
    setErr('')
    try {
      await api.apiPut(`/contacts/${contact.id}`, { name, phone, note })
      onSaved()
    } catch {
      setErr('Enregistrement impossible (téléphone en double ou champs vides).')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4" onClick={onClose}>
      <form onSubmit={submit} onClick={(e) => e.stopPropagation()} className="card p-6 w-full max-w-sm space-y-4">
        <h2 className="font-display text-lg font-semibold text-on-surface flex items-center gap-2">
          <Icon name="edit" className="text-primary" /> Modifier le client
        </h2>
        <input className="input" placeholder="Nom" value={name} onChange={(e) => setName(e.target.value)} autoFocus />
        <input className="input" placeholder="Téléphone" value={phone} onChange={(e) => setPhone(e.target.value)} />
        <textarea className="input min-h-[70px]" placeholder="Note" value={note} onChange={(e) => setNote(e.target.value)} />
        {err && <p className="text-xs text-error">{err}</p>}
        <div className="flex justify-end gap-2">
          <button type="button" onClick={onClose} className="btn btn-soft">Annuler</button>
          <button type="submit" disabled={busy} className="btn-primary">
            {busy ? 'Enregistrement…' : 'Enregistrer'}
          </button>
        </div>
      </form>
    </div>
  )
}
