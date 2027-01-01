import { useState } from 'react'
import EmotionBadge from './EmotionBadge.jsx'

const fmt = (t) => (t == null ? '' : `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`)
const f2 = (x) => (typeof x === 'number' ? x.toFixed(2) : '—')

// The critical moments of the call — audio-jump first, transcript de-emphasized (it's
// unreliable ASR, shown small and clearly labelled).
export default function MomentsList({ moments, onJump }) {
  if (!moments.length) {
    return (
      <div className="bg-white rounded-xl shadow p-4 text-sm text-slate-500">
        Aucun moment critique détecté sur cet appel.
      </div>
    )
  }
  return (
    <div className="bg-white rounded-xl shadow overflow-hidden">
      <div className="px-4 py-2 text-xs uppercase tracking-wide text-slate-400 border-b">
        Moments clés ({moments.length})
      </div>
      <div className="divide-y">
        {moments.map((m) => (
          <MomentRow key={m.idx} m={m} onJump={onJump} />
        ))}
      </div>
    </div>
  )
}

function MomentRow({ m, onJump }) {
  const [open, setOpen] = useState(false)
  return (
    <div>
      <div className="flex items-center gap-3 px-4 py-3 hover:bg-slate-50">
        <button
          onClick={() => onJump(m.t)}
          title="Écouter ce moment"
          className="bg-indigo-600 hover:bg-indigo-700 text-white w-8 h-8 rounded-full shrink-0 flex items-center justify-center"
        >
          ▶
        </button>
        <span className="text-xs text-slate-400 w-12 tabular-nums shrink-0">{fmt(m.t)}</span>
        <EmotionBadge emotion={m.emotion} />
        <span
          className={`text-xs px-2 py-0.5 rounded shrink-0 ${
            m.severity === 'complaint' ? 'bg-red-100 text-red-700' : 'bg-amber-100 text-amber-700'
          }`}
        >
          {m.reason}
        </span>
        <span className="flex-1" />
        <button onClick={() => setOpen((o) => !o)} className="text-slate-400 text-xs shrink-0">
          {open ? 'moins' : 'détails'}
        </button>
      </div>
      {open && (
        <div className="px-4 pb-3 sm:pl-16 text-sm space-y-1 bg-slate-50">
          <div className="text-slate-600">
            <b>Stress :</b> {f2(m.stress)} · {m.hint || '—'}
          </div>
          {m.complaint > 0 && (
            <div className="text-slate-600">
              <b>Réclamation (NLI) :</b> {f2(m.complaint)}
            </div>
          )}
          {m.fine_emotion && (
            <div className="text-slate-600">
              <b>Émotion fine :</b> {m.fine_emotion}
            </div>
          )}
          {m.xai && <div className="text-slate-700">{m.xai}</div>}
          <div className="text-[11px] text-slate-400 pt-1 border-t mt-1">
            Transcription approximative (ASR, peu fiable) :{' '}
            <span dir="auto">{m.text || '—'}</span>
          </div>
        </div>
      )}
    </div>
  )
}
