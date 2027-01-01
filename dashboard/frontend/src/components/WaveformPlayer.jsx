import { useEffect, useRef, useState, forwardRef, useImperativeHandle } from 'react'
import WaveSurfer from 'wavesurfer.js'
import { BASE } from '../api.js'
import Icon from './Icon.jsx'

const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`

// Waveform + audio playback, with clickable flag markers at the critical moments.
// audioPath overrides the default admin endpoint (the agent portal streams /me/calls/…).
const WaveformPlayer = forwardRef(function WaveformPlayer({ callId, flags = [], audioPath }, ref) {
  const containerRef = useRef(null)
  const wsRef = useRef(null)
  const [ready, setReady] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [dur, setDur] = useState(0)
  const [cur, setCur] = useState(0)
  const [err, setErr] = useState('')

  useEffect(() => {
    let ws
    let cancelled = false
    ;(async () => {
      try {
        const token = localStorage.getItem('token')
        const resp = await fetch(`${BASE}${audioPath || `/calls/${callId}/audio`}`, {
          headers: token ? { Authorization: `Bearer ${token}` } : {},
        })
        if (!resp.ok) {
          throw new Error(
            resp.status === 404
              ? 'endpoint introuvable (HTTP 404) — redémarrez le backend'
              : `HTTP ${resp.status}`,
          )
        }
        const blob = await resp.blob()
        if (cancelled) return
        // Palette aligned with the app theme: played = primary (resolved from the CSS var so a
        // theme change follows automatically), unplayed = muted so the progress reads at a glance.
        const primary =
          getComputedStyle(document.documentElement).getPropertyValue('--primary').trim() ||
          '#f97316'
        ws = WaveSurfer.create({
          container: containerRef.current,
          waveColor: 'rgba(148, 145, 168, 0.35)',
          progressColor: primary,
          cursorColor: 'rgba(255, 255, 255, 0.6)',
          height: 80,
          barWidth: 2,
          barGap: 1,
          barRadius: 2,
        })
        wsRef.current = ws
        ws.on('ready', () => {
          setReady(true)
          setDur(ws.getDuration())
        })
        ws.on('timeupdate', (t) => setCur(t))
        ws.on('play', () => setPlaying(true))
        ws.on('pause', () => setPlaying(false))
        ws.on('finish', () => setPlaying(false))
        await ws.loadBlob(blob)
      } catch (e) {
        if (!cancelled) setErr(String(e.message || e))
      }
    })()
    return () => {
      cancelled = true
      if (ws) ws.destroy()
    }
  }, [callId])

  const seek = (t) => {
    const ws = wsRef.current
    if (ws && ws.getDuration()) {
      ws.setTime(t)
      ws.play()
    }
  }
  useImperativeHandle(ref, () => ({ seek }))

  return (
    <div className="card p-5">
      <h3 className="font-semibold text-on-surface mb-3 flex items-center gap-2">
        <Icon name="graphic_eq" className="text-primary" /> Lecteur audio
      </h3>
      {err && (
        <div className="text-on-error-container bg-error-container/60 border border-error/20 rounded-lg px-3 py-2 text-sm mb-3">
          Audio : {err}
        </div>
      )}
      <div className="flex items-center gap-4 bg-surface-container p-4 rounded-xl border border-surface-container-high">
        <button
          onClick={() => wsRef.current?.playPause()}
          disabled={!ready}
          aria-label={playing ? 'Pause' : 'Lecture'}
          className="bg-primary hover:scale-105 transition-transform text-white w-12 h-12 rounded-full disabled:opacity-50 flex items-center justify-center shadow-md shrink-0"
        >
          <Icon name={playing ? 'pause' : 'play_arrow'} fill className="text-[28px]" />
        </button>
        <div className="text-xs text-on-surface-variant tabular-nums w-24 text-center tracking-wide shrink-0">
          {fmt(cur)} / {fmt(dur)}
        </div>
        <div className="relative flex-1 min-w-0">
          <div ref={containerRef} />
          {ready &&
            dur > 0 &&
            flags.map((f) => (
              <button
                key={f.idx}
                title={`${fmt(f.t)} — ${f.reason}`}
                onClick={(e) => {
                  e.stopPropagation()
                  seek(f.t)
                }}
                className="absolute -top-2 -translate-x-1/2 z-10"
                style={{ left: `${(f.t / dur) * 100}%` }}
              >
                <span
                  className={`block w-3.5 h-3.5 rounded-full ring-2 ring-black/50 shadow hover:scale-125 transition-transform ${
                    f.severity === 'complaint' ? 'bg-red-500' : 'bg-amber-400'
                  }`}
                />
              </button>
            ))}
        </div>
      </div>
      {flags.length > 0 && (
        <div className="text-xs text-on-surface-variant mt-2 flex items-center gap-4 flex-wrap">
          <span className="flex items-center gap-1.5">
            <Icon name="flag" className="text-[16px]" />
            {flags.length} moment(s) critique(s) — cliquez un repère pour écouter
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-red-500 inline-block" /> réclamation
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-amber-400 inline-block" /> tension
          </span>
        </div>
      )}
    </div>
  )
})

export default WaveformPlayer
