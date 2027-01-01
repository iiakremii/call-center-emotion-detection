import { useEffect, useRef, useState } from 'react'
import { wsUrl } from '../api.js'
import Icon from './Icon.jsx'

// Live stage-by-stage analysis panel, driven by the backend WebSocket (Vivid Pulse "Mission Control").
// optionalStages = stages the pipeline may legitimately SKIP (fast mode) — never inferred as done.
export default function ProgressStream({ callId, stages, stageLabel, stageIcon = {}, optionalStages = [], onDone, onError }) {
  const [state, setState] = useState({}) // stage -> { status, message }
  const [seg, setSeg] = useState(null) // { i, n } for the per-segment phase
  const [lastMsg, setLastMsg] = useState('')
  const finished = useRef(false)

  useEffect(() => {
    const ws = new WebSocket(wsUrl(`/ws/calls/${callId}`))

    // The first events (audio prep…) can fire before this socket connects, so they'd stay
    // "en attente" forever. Progress is strictly ordered: any event for a later stage means
    // every earlier NON-optional stage already completed — backfill those as done.
    const inferEarlierDone = (s, uptoIdx) => {
      const ns = { ...s }
      for (const st of stages.slice(0, Math.max(0, uptoIdx))) {
        if (!ns[st] && !optionalStages.includes(st)) ns[st] = { status: 'done' }
      }
      return ns
    }

    ws.onmessage = (ev) => {
      const m = JSON.parse(ev.data)
      if (m.type === 'progress') {
        if (m.stage && stages.includes(m.stage)) {
          setState((s) => ({
            ...inferEarlierDone(s, stages.indexOf(m.stage)),
            [m.stage]: { status: m.status, message: m.message },
          }))
        }
        if (m.message) setLastMsg(m.message)
        if (m.stage === 'segments' && m.index) setSeg({ i: m.index, n: m.total })
      } else if (m.type === 'done') {
        finished.current = true
        // Everything that ran is finished: close out started stages + missed non-optional ones.
        setState((s) => {
          const ns = inferEarlierDone(s, stages.length)
          for (const st of Object.keys(ns)) ns[st] = { ...ns[st], status: 'done' }
          return ns
        })
        ws.close()
        onDone && onDone()
      } else if (m.type === 'error') {
        finished.current = true
        ws.close()
        onError && onError(m.message)
      }
    }

    return () => ws.close()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [callId])

  const footerMsg =
    lastMsg ||
    "Le pipeline IA traite l'appel — émotion, prosodie et signaux de réclamation, segment par segment."

  return (
    <div className="card p-8 relative overflow-hidden min-h-[480px] flex flex-col">
      {/* Decorative process glow */}
      <div className="absolute top-0 right-0 w-64 h-64 bg-primary/5 blur-[100px] rounded-full -mr-32 -mt-32 pointer-events-none" />

      <div className="flex items-center gap-3 mb-8 md:mb-10">
        <span className="relative flex items-center justify-center w-3 h-3">
          <span className="absolute inline-flex h-full w-full rounded-full bg-primary opacity-30 motion-safe:animate-ping" />
          <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-primary" />
        </span>
        <h3 className="font-display text-headline-md text-on-surface">Analyse en cours…</h3>
      </div>

      <div className="space-y-5 md:space-y-6 relative flex-1">
        {stages.map((st) => {
          const s = state[st]
          const done = s?.status === 'done'
          const active = s && s.status !== 'done'
          return (
            <div key={st} className={`flex items-center gap-3 sm:gap-5 ${!s && !done ? 'opacity-40' : ''}`}>
              <div className={`w-8 h-8 rounded-full border flex items-center justify-center shrink-0 ${
                done
                  ? 'bg-emerald-500/20 border-emerald-500/40'
                  : active
                  ? 'bg-primary-container/20 border-primary motion-safe:animate-pulse'
                  : 'bg-surface-container-high/40 border-card-border'
              }`}>
                <Icon name={done ? 'check' : active ? 'sync' : stageIcon[st] || 'radio_button_unchecked'}
                      className={`text-[18px] ${done ? 'text-emerald-400' : active ? 'text-primary' : 'text-on-surface-variant'}`} />
              </div>
              <span className={`font-mono text-[13px] ${
                done ? 'text-on-surface/80' : active ? 'text-primary font-bold' : 'text-on-surface-variant'
              }`}>
                {stageLabel[st] || st}
              </span>
              <div className={`flex-1 h-px ${active ? 'bg-primary/20' : 'bg-card-border/50'}`} />
              {done ? (
                <span className="text-[10px] font-mono uppercase tracking-wide text-on-surface-variant">Terminé</span>
              ) : active ? (
                st === 'segments' && seg ? (
                  <div className="flex items-center gap-2">
                    <div className="w-16 h-1 bg-surface-container-high rounded-full overflow-hidden">
                      <div className="h-full bg-primary transition-[width] duration-300"
                           style={{ width: `${Math.round((seg.i / seg.n) * 100)}%` }} />
                    </div>
                    <span className="text-[10px] font-mono text-primary">{seg.i}/{seg.n}</span>
                  </div>
                ) : (
                  <span className="text-[10px] font-mono uppercase tracking-wide text-primary">En cours…</span>
                )
              ) : (
                <span className="text-[10px] font-mono uppercase tracking-wide text-on-surface-variant">En attente</span>
              )}
            </div>
          )
        })}
      </div>

      {/* AI interaction footer — shows the live stage message when the backend sends one */}
      <div className="mt-8 p-5 rounded-xl bg-surface-container-highest/40 border border-card-border flex items-center gap-4">
        <div className="w-11 h-11 rounded-full bg-gradient-to-tr from-primary-container to-orange-400 flex items-center justify-center shadow-glow shrink-0">
          <Icon name="auto_fix_high" fill className="text-on-primary-fixed" />
        </div>
        <p className="flex-1 text-sm text-on-surface-variant italic">{footerMsg}</p>
        <div className="hidden sm:flex gap-1 shrink-0">
          {[0, 0.2, 0.4].map((d) => (
            <span key={d} className="w-1.5 h-1.5 bg-primary rounded-full motion-safe:animate-bounce"
                  style={{ animationDelay: `${d}s` }} />
          ))}
        </div>
      </div>
    </div>
  )
}
