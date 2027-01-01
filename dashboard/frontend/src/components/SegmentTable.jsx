import { useState } from 'react'
import EmotionBadge from './EmotionBadge.jsx'

const secs = (t) => (t == null ? '' : `${Math.floor(t)}s`)
const pct = (x) => (x == null ? '' : `${Math.round(x * 100)}%`)
const f2 = (x) => (typeof x === 'number' ? x.toFixed(2) : '—')

export default function SegmentTable({ segments }) {
  const active = segments.filter((s) => s.emotion) // drop silent windows
  return (
    <div className="bg-white rounded-xl shadow overflow-hidden">
      <div className="px-4 py-2 text-xs uppercase tracking-wide text-slate-500 border-b">
        Segments ({active.length})
      </div>
      <div className="divide-y">
        {active.map((s) => (
          <SegmentRow key={s.idx} s={s} />
        ))}
      </div>
    </div>
  )
}

function SegmentRow({ s }) {
  const [open, setOpen] = useState(false)
  const isComplaint = (s.complaint_score ?? 0) > 0.5
  return (
    <div>
      <button
        onClick={() => setOpen((o) => !o)}
        className="w-full text-left px-4 py-3 hover:bg-slate-50 flex items-center gap-3"
      >
        <span className="text-xs text-slate-400 w-20 shrink-0">
          {secs(s.start_ts)}–{secs(s.end_ts)}
        </span>
        <EmotionBadge emotion={s.emotion} />
        <span className="flex-1 text-sm truncate" dir="auto">
          {s.text || <em className="text-slate-400">(silence)</em>}
        </span>
        {isComplaint && <span className="text-xs text-red-500 shrink-0">plainte</span>}
        <span className="text-slate-400 text-xs shrink-0">{open ? '▲' : '▼'}</span>
      </button>

      {open && (
        <div className="px-4 pb-3 sm:pl-24 text-sm space-y-1 bg-slate-50">
          <div className="text-slate-600">
            <b>Transcription :</b> <span dir="auto">{s.text || '—'}</span>
          </div>
          <div className="text-slate-600">
            <b>Analyse textuelle :</b> {s.sentiment || '—'} {s.sentiment_conf != null && `(${pct(s.sentiment_conf)})`}
          </div>
          <div className="text-slate-600">
            <b>Tonalité vocale :</b> tension {f2(s.prosody_json?.stress_score)} · {s.prosody_json?.hint || '—'}
          </div>
          <div className="text-slate-600">
            <b>Score réclamation :</b> {f2(s.complaint_score)}
          </div>
          <div className="border-t mt-2 pt-2">
            <div className="text-xs uppercase tracking-wide text-amber-600">
              Analyse IA
            </div>
            {s.fine_emotion && (
              <div className="text-slate-600">
                <b>Émotion détaillée :</b> {s.fine_emotion}
              </div>
            )}
            <div className="text-slate-700">
              {s.xai_justification || (
                <em className="text-slate-400">non disponible (analyse rapide)</em>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
