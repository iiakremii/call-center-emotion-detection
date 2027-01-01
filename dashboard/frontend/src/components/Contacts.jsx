import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import * as api from '../api.js'
import Icon from './Icon.jsx'
import Skeleton from './Skeleton.jsx'

const fmtDate = (d) => {
  if (!d) return '—'
  try {
    return new Date(d).toLocaleString('fr-FR', { dateStyle: 'medium', timeStyle: 'short' })
  } catch {
    return d
  }
}

// Client directory — searchable list of contacts with their call activity. Calls get linked
// to a contact manually (call page) or automatically (filename token / calls_metadata.csv).
export default function Contacts() {
  const [contacts, setContacts] = useState(null)
  const [q, setQ] = useState('')
  const [showCreate, setShowCreate] = useState(false)
  const [autoBusy, setAutoBusy] = useState(false)
  const [autoResult, setAutoResult] = useState(null)
  const debounce = useRef(null)

  const load = (needle = '') =>
    api.apiGet(`/contacts?q=${encodeURIComponent(needle)}`).then(setContacts).catch(() => setContacts([]))

  useEffect(() => { load() }, [])

  // Debounced server-side search.
  useEffect(() => {
    clearTimeout(debounce.current)
    debounce.current = setTimeout(() => load(q), 250)
    return () => clearTimeout(debounce.current)
  }, [q])

  const autoLink = async () => {
    setAutoBusy(true)
    try {
      const r = await api.apiPost('/contacts/auto-link')
      setAutoResult(r)
      await load(q)
    } finally {
      setAutoBusy(false)
    }
  }

  if (!contacts)
    return (
      <div className="space-y-5">
        <Skeleton className="h-7 w-48" />
        <div className="card p-5 space-y-3">
          {Array.from({ length: 5 }).map((_, i) => <Skeleton key={i} className="h-6 w-full" />)}
        </div>
      </div>
    )

  return (
    <div className="space-y-5">
      <div className="flex items-start justify-between gap-3 flex-wrap">
        <div>
          <h1 className="text-2xl font-semibold text-on-surface">Clients</h1>
          <p className="text-sm text-on-surface-variant mt-0.5">
            Historique par client — qui a appelé, pour quel problème, et s'il a rappelé.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button onClick={autoLink} disabled={autoBusy} className="btn btn-soft"
                  title="Lier automatiquement les appels (jeton de fichier / calls_metadata.csv)">
            <Icon name="link" className="text-[18px]" />
            {autoBusy ? 'Liaison…' : 'Liaison auto'}
          </button>
          <button onClick={() => setShowCreate(true)} className="btn-primary">
            <Icon name="person_add" className="text-[18px]" /> Nouveau client
          </button>
        </div>
      </div>

      {autoResult && (
        <p className="text-xs text-on-surface-variant">
          Liaison automatique : {autoResult.linked} appel{autoResult.linked > 1 ? 's' : ''} lié{autoResult.linked > 1 ? 's' : ''},{' '}
          {autoResult.created_contacts} contact{autoResult.created_contacts > 1 ? 's' : ''} créé{autoResult.created_contacts > 1 ? 's' : ''}.
        </p>
      )}

      <div className="relative max-w-md">
        <span className="absolute left-3 top-1/2 -translate-y-1/2 text-on-surface-variant pointer-events-none">
          <Icon name="search" className="text-[18px]" />
        </span>
        <input
          className="input pl-9"
          placeholder="Rechercher (nom, téléphone)…"
          value={q}
          onChange={(e) => setQ(e.target.value)}
        />
      </div>

      <div className="card overflow-hidden">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left section-label border-b border-outline-variant bg-surface-container-low">
              <th className="px-5 py-3 font-semibold">Client</th>
              <th className="px-5 py-3 font-semibold">Téléphone</th>
              <th className="px-5 py-3 font-semibold text-right">Appels</th>
              <th className="px-5 py-3 font-semibold">Dernier appel</th>
              <th className="px-5 py-3" />
            </tr>
          </thead>
          <tbody>
            {contacts.length === 0 && (
              <tr>
                <td colSpan={5} className="px-5 py-10 text-center text-on-surface-variant">
                  <Icon name="contacts" className="text-3xl opacity-40 block mx-auto mb-2" />
                  Aucun client. Créez un contact ou liez un appel depuis sa page.
                </td>
              </tr>
            )}
            {contacts.map((c) => (
              <tr key={c.id} className="border-b border-outline-variant/60 last:border-0 hover:bg-surface-container-low transition-colors">
                <td className="px-5 py-3">
                  <Link to={`/contacts/${c.id}`} className="flex items-center gap-3 group">
                    <span className="w-9 h-9 rounded-full bg-primary/10 text-primary flex items-center justify-center font-semibold shrink-0">
                      {(c.name || c.phone || '?').slice(0, 1).toUpperCase()}
                    </span>
                    <span className="font-medium text-on-surface group-hover:text-primary transition-colors">
                      {c.name || <span className="text-on-surface-variant italic">Sans nom</span>}
                    </span>
                  </Link>
                </td>
                <td className="px-5 py-3 font-mono text-[12px] text-on-surface-variant">{c.phone || '—'}</td>
                <td className="px-5 py-3 text-right tabular-nums">{c.call_count}</td>
                <td className="px-5 py-3 text-on-surface-variant text-xs">{fmtDate(c.last_call_at)}</td>
                <td className="px-5 py-3 text-right">
                  <Link to={`/contacts/${c.id}`} className="inline-flex text-on-surface-variant hover:text-primary" title="Ouvrir la fiche">
                    <Icon name="chevron_right" />
                  </Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {showCreate && (
        <CreateContactModal
          onClose={() => setShowCreate(false)}
          onCreated={() => { setShowCreate(false); load(q) }}
        />
      )}
    </div>
  )
}

function CreateContactModal({ onClose, onCreated }) {
  const [name, setName] = useState('')
  const [phone, setPhone] = useState('')
  const [note, setNote] = useState('')
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)

  const submit = async (e) => {
    e.preventDefault()
    setBusy(true)
    setErr('')
    try {
      await api.apiPost('/contacts', { json: { name, phone, note } })
      onCreated()
    } catch (e2) {
      setErr(String(e2.message || e2).includes('409') || /existe/.test(String(e2.message))
        ? 'Un contact avec ce téléphone existe déjà.'
        : 'Nom ou téléphone requis.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4" onClick={onClose}>
      <form onSubmit={submit} onClick={(e) => e.stopPropagation()} className="card p-6 w-full max-w-sm space-y-4">
        <h2 className="font-display text-lg font-semibold text-on-surface flex items-center gap-2">
          <Icon name="person_add" className="text-primary" /> Nouveau client
        </h2>
        <input className="input" placeholder="Nom" value={name} onChange={(e) => setName(e.target.value)} autoFocus />
        <input className="input" placeholder="Téléphone (ex : 21698123456)" value={phone} onChange={(e) => setPhone(e.target.value)} />
        <textarea className="input min-h-[70px]" placeholder="Note (optionnel)" value={note} onChange={(e) => setNote(e.target.value)} />
        {err && <p className="text-xs text-error">{err}</p>}
        <div className="flex justify-end gap-2">
          <button type="button" onClick={onClose} className="btn btn-soft">Annuler</button>
          <button type="submit" disabled={busy} className="btn-primary">
            {busy ? 'Création…' : 'Créer'}
          </button>
        </div>
      </form>
    </div>
  )
}
