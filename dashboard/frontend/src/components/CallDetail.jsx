import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import * as api from '../api.js'
import Icon from './Icon.jsx'
import ProgressStream from './ProgressStream.jsx'
import CallOverview from './CallOverview.jsx'
import WaveformPlayer from './WaveformPlayer.jsx'
import Transcription from './Transcription.jsx'
import ContactInfo from './ContactInfo.jsx'
import Feedback from './Feedback.jsx'
import Skeleton from './Skeleton.jsx'
import CallSignals from './CallSignals.jsx'

// Critical moments = negative segments that are tense or a complaint. Derived from the
// VALIDATED signals (emotion + stress + NLI), not the unreliable transcript.
function criticalMoments(segments) {
  return segments
    .filter((s) => !s.skipped && s.emotion === 'Negative')
    .map((s) => {
      const stress = s.prosody_json?.stress_score ?? 0
      const complaint = s.complaint_score ?? 0
      return {
        idx: s.idx,
        t: s.start_ts ?? 0,
        emotion: s.emotion,
        stress,
        complaint,
        hint: s.prosody_json?.hint,
        fine_emotion: s.fine_emotion,
        xai: s.xai_justification,
        text: s.text,
        severity: complaint >= 0.5 ? 'complaint' : 'tension',
        reason: complaint >= 0.5 ? 'Réclamation' : 'Tension élevée',
      }
    })
    .filter((m) => m.complaint >= 0.5 || m.stress >= 0.5)
    .sort((a, b) => a.t - b.t)
}

const STAGES = ['convert', 'asr', 'models', 'segments', 'summary', 'xai', 'report', 'context']
const STAGE_LABEL = {
  convert: "Préparation de l'audio",
  asr: 'Transcription (ASR)',
  models: 'Chargement des modèles',
  segments: 'Analyse des segments',
  summary: 'Résumé contextuel',
  xai: 'Raisonnement XAI (LLM)',
  report: 'Rapport superviseur (LLM)',
  context: "Contexte de l'appel (LLM)",
}
const STAGE_ICON = {
  convert: 'graphic_eq',
  asr: 'record_voice_over',
  models: 'memory',
  segments: 'segment',
  summary: 'summarize',
  xai: 'psychology',
  report: 'article',
  context: 'forum',
}

export default function CallDetail() {
  const { callId } = useParams()
  const [call, setCall] = useState(null)
  const [analyzing, setAnalyzing] = useState(false)
  const [err, setErr] = useState('')
  const [settings, setSettings] = useState(null)

  const load = () => api.apiGet(`/calls/${callId}`).then(setCall)
  useEffect(() => {
    setCall(null)
    load()
    api.apiGet('/settings').then(setSettings).catch(() => {})
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [callId])

  // Fallback: while analyzing, poll the status so completion/errors are detected even if a
  // WebSocket event is missed (e.g. it fired before the socket finished connecting).
  useEffect(() => {
    if (!analyzing) return
    const t = setInterval(async () => {
      try {
        const d = await api.apiGet(`/calls/${callId}`)
        if (d.status === 'analyzed') {
          setAnalyzing(false)
          setCall(d)
        } else if (d.status === 'error') {
          setAnalyzing(false)
          setErr("Échec de l'analyse (voir le terminal du backend).")
          setCall(d)
        }
      } catch {
        /* ignore transient errors */
      }
    }, 3000)
    return () => clearInterval(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analyzing, callId])

  const analyze = async (fast) => {
    setErr('')
    setAnalyzing(true)
    try {
      // A complete run includes XAI unless the Paramètres setting turns it off; a fast run skips both.
      const withXai = fast ? false : settings?.default_with_xai !== false
      await api.apiPost(`/calls/${callId}/analyze`, {
        params: { with_xai: withXai, with_report: !fast },
      })
    } catch (e) {
      setAnalyzing(false)
      setErr(String(e.message || e))
    }
  }

  if (!call)
    return (
      <div className="space-y-5">
        <Skeleton className="h-4 w-40" />
        <div className="grid xl:grid-cols-[300px_1fr] gap-5 items-start">
          <Skeleton className="h-64 rounded-2xl" />
          <div className="space-y-5">
            <Skeleton className="h-8 w-48" />
            <Skeleton className="h-32 rounded-2xl" />
            <Skeleton className="h-48 rounded-2xl" />
          </div>
        </div>
      </div>
    )
  const hasReport = call.report && call.segments.length > 0
  const fastDefault = settings?.default_analysis_mode === 'fast'

  return (
    <div className="space-y-6">
      <Link
        to={`/agents/${call.agent_id}`}
        className="inline-flex items-center gap-2 text-on-surface-variant hover:text-primary font-mono text-[13px] group"
      >
        <Icon name="arrow_back" className="text-[18px] group-hover:-translate-x-1 transition-transform" /> Retour à l'historique
      </Link>

      {/* Title + actions */}
      <div className="flex justify-between items-end flex-wrap gap-3">
        <div>
          <h1 className="font-display text-headline-lg text-on-surface">Appel #{call.id}</h1>
          <p className="font-mono text-[12px] text-on-surface-variant mt-1">
            Session supervisée par Intelligence Artificielle
          </p>
        </div>
        <div className="flex gap-2 flex-wrap">
          {hasReport && (
            <button
              onClick={() =>
                api.downloadFile(`/calls/${call.id}/report.pdf`, `rapport_appel_${call.id}.pdf`)
                  .catch((e) => setErr(String(e.message || e)))
              }
              className="btn-soft"
              title="Télécharger le rapport en PDF"
            >
              <Icon name="picture_as_pdf" className="text-[18px]" /> Exporter PDF
            </button>
          )}
          <button
            onClick={() => analyze(true)}
            disabled={analyzing}
            className={fastDefault ? 'btn-primary' : 'btn-soft'}
            title="Pipeline cœur uniquement (sans les étapes LLM, plus rapide)"
          >
            <Icon name="bolt" className="text-[18px]" /> Analyse rapide
          </button>
          <button
            onClick={() => analyze(false)}
            disabled={analyzing}
            className={fastDefault ? 'btn-soft' : 'btn-primary'}
          >
            <Icon name="auto_awesome" className="text-[18px]" />
            {hasReport ? 'Ré-analyser' : 'Générer le rapport'}
          </button>
        </div>
      </div>

      {err && (
        <div className="text-on-error-container bg-error-container/60 border border-error/20 rounded-lg px-3 py-2 text-sm flex items-center gap-2">
          <Icon name="error" className="text-[18px]" /> {err}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-4"><ContactInfo call={call} /></div>

        <div className="lg:col-span-8 space-y-6 min-w-0">
          {analyzing && (
            <ProgressStream
              callId={call.id}
              stages={STAGES}
              stageLabel={STAGE_LABEL}
              stageIcon={STAGE_ICON}
              optionalStages={['xai', 'report', 'context']}
              onDone={() => {
                setAnalyzing(false)
                load()
              }}
              onError={(m) => {
                setAnalyzing(false)
                setErr(m || "Échec de l'analyse")
                load()
              }}
            />
          )}

          {!analyzing && hasReport && <Report call={call} review={call.review_worthy} onChange={load} />}
          {!analyzing && !hasReport && (
            <div className="card p-8 text-center text-on-surface-variant flex flex-col items-center gap-2">
              <Icon name="graphic_eq" className="text-4xl opacity-40" />
              <p>Cet appel n'a pas encore été analysé.</p>
              <p className="text-sm">Cliquez sur « Générer le rapport » pour lancer le pipeline.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

function Report({ call, review, onChange }) {
  const r = call.report
  const moments = useMemo(() => criticalMoments(call.segments), [call.segments])
  const playerRef = useRef(null)
  const jump = (t) => playerRef.current?.seek(t)

  return (
    <div className="space-y-4">
      {r.summary_fr && <AISummary text={r.summary_fr} />}
      <CallOverview report={r} criticalCount={moments.length} review={review} factors={call.verdict_factors} repeat={call.repeat} />
      <CallSignals call={call} />
      <Feedback call={call} onChange={onChange} />
      <WaveformPlayer ref={playerRef} callId={call.id} flags={moments} />
      <Transcription segments={call.segments} onJump={jump} />
      {r.narrative_fr && (
        <ExperimentalCard title="Narration émotionnelle (IA)" text={r.narrative_fr} />
      )}
    </div>
  )
}

// Minimal markdown renderer for LLM reports: #-headings, - bullets, **bold**. LLMs emit
// markdown whatever the prompt says, so render it instead of showing raw ### markers.
function LlmText({ text }) {
  const lines = String(text || '').split('\n')
  const inline = (s, key) =>
    s.split(/(\*\*[^*]+\*\*)/).map((part, i) =>
      part.startsWith('**') && part.endsWith('**')
        ? <strong key={`${key}-${i}`} className="text-on-surface font-semibold">{part.slice(2, -2)}</strong>
        : part)
  return (
    <div className="text-sm text-on-surface-variant leading-relaxed space-y-1">
      {lines.map((line, i) => {
        const h = line.match(/^#{1,6}\s+(.*)/)
        if (h) return <p key={i} className="font-semibold text-on-surface pt-2 first:pt-0">{inline(h[1], i)}</p>
        const li = line.match(/^\s*[-•]\s+(.*)/)
        if (li) return <p key={i} className="pl-4 relative"><span className="absolute left-1">•</span>{inline(li[1], i)}</p>
        if (!line.trim()) return <div key={i} className="h-1" />
        return <p key={i}>{inline(line, i)}</p>
      })}
    </div>
  )
}

function AISummary({ text }) {
  return (
    <div className="card border-l-4 border-l-primary p-5 relative overflow-hidden">
      <div className="absolute top-0 right-0 w-28 h-28 bg-primary/5 rounded-bl-full -z-0" />
      <div className="relative">
        <div className="flex items-center gap-2 mb-2">
          <Icon name="auto_awesome" className="text-primary" />
          <h3 className="font-semibold text-on-surface">Résumé IA de l'appel</h3>
        </div>
        <LlmText text={text} />
      </div>
    </div>
  )
}

function ExperimentalCard({ title, text }) {
  return (
    <div className="card p-5">
      <div className="flex items-center gap-2 mb-2 text-tertiary">
        <Icon name="science" className="text-[18px]" />
        <h3 className="text-xs font-semibold uppercase tracking-[0.05em]">{title}</h3>
      </div>
      <LlmText text={text} />
    </div>
  )
}
