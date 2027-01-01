import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import * as api from '../api.js'
import Icon from './Icon.jsx'

const relTime = (iso) => {
  if (!iso) return ''
  const diff = (Date.now() - new Date(iso).getTime()) / 1000
  if (diff < 60) return "à l'instant"
  if (diff < 3600) return `il y a ${Math.floor(diff / 60)} min`
  if (diff < 86400) return `il y a ${Math.floor(diff / 3600)} h`
  return new Date(iso).toLocaleDateString('fr-FR')
}

const EMO_FR = { Negative: 'Négatif', Neutral: 'Neutre', Positive: 'Positif' }

// Top-bar bell: polls for newly-flagged ("à examiner") calls and lets the supervisor jump to them.
export default function NotificationBell() {
  const [data, setData] = useState({ unread: 0, items: [] })
  const [open, setOpen] = useState(false)
  const nav = useNavigate()

  const refresh = () => api.apiGet('/notifications').then(setData).catch(() => {})

  useEffect(() => {
    refresh()
    const t = setInterval(refresh, 25000) // poll; the per-call WS handles live progress elsewhere
    return () => clearInterval(t)
  }, [])

  const toggle = async () => {
    const next = !open
    setOpen(next)
    if (next && data.unread > 0) {
      await api.apiPost('/notifications/read').catch(() => {})
      refresh()
    }
  }

  const go = (callId) => {
    setOpen(false)
    nav(`/calls/${callId}`)
  }

  return (
    <div className="relative">
      <button
        onClick={toggle}
        className="relative text-white/80 hover:text-white transition-colors w-9 h-9 flex items-center justify-center rounded-lg hover:bg-white/10"
        aria-label="Notifications"
        title="Appels à examiner"
      >
        <Icon name="notifications" fill={data.unread > 0} />
        {data.unread > 0 && (
          <span className="absolute -top-0.5 -right-0.5 min-w-[18px] h-[18px] px-1 rounded-full bg-error text-on-error text-[10px] font-semibold flex items-center justify-center">
            {data.unread > 9 ? '9+' : data.unread}
          </span>
        )}
      </button>

      {open && (
        <>
          <div className="fixed inset-0 z-40" onClick={() => setOpen(false)} />
          <div className="absolute right-0 mt-2 w-80 max-h-[70vh] overflow-y-auto card p-0 z-50 text-on-surface">
            <div className="px-4 py-3 border-b border-outline-variant flex items-center justify-between">
              <span className="font-semibold text-sm">Appels à examiner</span>
              <Icon name="flag" className="text-error text-[18px]" />
            </div>
            {data.items.length === 0 ? (
              <div className="px-4 py-8 text-center text-sm text-on-surface-variant">
                <Icon name="notifications_off" className="text-2xl opacity-40 block mb-1 mx-auto" />
                Aucune alerte récente.
              </div>
            ) : (
              data.items.map((n) => (
                <button
                  key={n.id}
                  onClick={() => go(n.call_id)}
                  className={`w-full text-left px-4 py-3 border-b border-outline-variant/60 last:border-0 hover:bg-surface-container-low transition-colors flex items-start gap-3 ${
                    n.read ? '' : 'bg-primary/5'
                  }`}
                >
                  <span className="w-8 h-8 rounded-full bg-error-container/40 text-error flex items-center justify-center shrink-0 mt-0.5">
                    <Icon name="priority_high" className="text-[18px]" />
                  </span>
                  <span className="min-w-0">
                    <span className="block text-sm font-medium">Appel #{n.call_id} — à examiner</span>
                    <span className="block text-xs text-on-surface-variant">
                      {n.agent_name || 'Conseiller'} · {EMO_FR[n.dominant_emotion] || n.dominant_emotion || '—'} · {relTime(n.created_at)}
                    </span>
                  </span>
                </button>
              ))
            )}
          </div>
        </>
      )}
    </div>
  )
}
