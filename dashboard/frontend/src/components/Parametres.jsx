import { useEffect, useState } from 'react'
import * as api from '../api.js'
import Icon from './Icon.jsx'

function Toggle({ on, onChange }) {
  return (
    <button
      type="button"
      onClick={() => onChange(!on)}
      className={`w-11 h-6 rounded-full transition-colors relative shrink-0 ${on ? 'bg-primary' : 'bg-surface-container-highest'}`}
      aria-pressed={on}
    >
      <span className={`absolute top-0.5 w-5 h-5 rounded-full bg-white shadow transition-all ${on ? 'left-[22px]' : 'left-0.5'}`} />
    </button>
  )
}

export default function Parametres() {
  const [form, setForm] = useState(null)
  const [saving, setSaving] = useState(false)
  const [saved, setSaved] = useState(false)
  const [err, setErr] = useState('')

  useEffect(() => {
    api.apiGet('/settings').then(setForm).catch(() => setErr('Chargement impossible'))
  }, [])

  const set = (k, v) => { setForm((f) => ({ ...f, [k]: v })); setSaved(false) }

  const save = async () => {
    setSaving(true); setErr(''); setSaved(false)
    try {
      const updated = await api.apiPut('/settings', form)
      setForm(updated)
      setSaved(true)
    } catch (e) {
      setErr(String(e.message || e))
    } finally {
      setSaving(false)
    }
  }

  if (err && !form) return <p className="text-error">{err}</p>
  if (!form) return <p className="text-on-surface-variant">Chargement…</p>

  return (
    <div className="space-y-6 max-w-2xl">
      <div>
        <h1 className="text-2xl font-semibold text-on-surface">Paramètres</h1>
        <p className="text-sm text-on-surface-variant mt-0.5">
          Régler le comportement de l'analyse. Ces réglages s'appliquent à toute l'application.
        </p>
      </div>

      {/* Review threshold */}
      <div className="card p-5">
        <div className="flex items-center gap-2 mb-1">
          <Icon name="flag" className="text-error" />
          <h2 className="font-semibold text-on-surface">Seuil « à examiner »</h2>
        </div>
        <p className="text-xs text-on-surface-variant mb-4">
          Un appel est marqué « à examiner » dès que <strong>{form.review_neg_threshold}%</strong> de ses
          segments sont négatifs (ou s'il contient une réclamation, ou si l'émotion dominante est négative).
          Baissez le seuil pour attraper plus d'appels (plus de rappel, plus de faux positifs).
        </p>
        <div className="flex items-center gap-4">
          <input
            type="range" min="0" max="100" step="5"
            value={form.review_neg_threshold}
            onChange={(e) => set('review_neg_threshold', Number(e.target.value))}
            className="flex-1 accent-primary"
          />
          <span className="w-14 text-right tabular-nums font-semibold text-on-surface text-lg">
            {form.review_neg_threshold}%
          </span>
        </div>
      </div>

      {/* Default analysis mode */}
      <div className="card p-5">
        <div className="flex items-center gap-2 mb-1">
          <Icon name="tune" className="text-primary" />
          <h2 className="font-semibold text-on-surface">Analyse par défaut</h2>
        </div>
        <p className="text-xs text-on-surface-variant mb-4">
          Quel bouton est mis en avant sur la fiche d'un appel. « Complète » lance aussi les étapes LLM
          (résumé + XAI, nécessite Ollama) ; « Rapide » fait uniquement le cœur du pipeline.
        </p>
        <div className="inline-flex rounded-lg border border-outline-variant overflow-hidden">
          {[['complete', 'Complète'], ['fast', 'Rapide']].map(([val, label]) => (
            <button
              key={val}
              onClick={() => set('default_analysis_mode', val)}
              className={`px-4 py-2 text-sm font-medium transition-colors ${
                form.default_analysis_mode === val
                  ? 'bg-primary text-on-primary'
                  : 'bg-surface-container-lowest text-on-surface-variant hover:bg-surface-container'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* XAI toggle */}
      <div className="card p-5">
        <div className="flex items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 mb-1">
              <Icon name="psychology" className="text-primary" />
              <h2 className="font-semibold text-on-surface">Raisonnement XAI par segment</h2>
            </div>
            <p className="text-xs text-on-surface-variant">
              Inclure la justification IA (LLM) pour chaque segment lors d'une analyse complète.
              Plus lent.
            </p>
          </div>
          <Toggle on={form.default_with_xai} onChange={(v) => set('default_with_xai', v)} />
        </div>
      </div>

      {/* LLM provider */}
      <div className="card p-5">
        <div className="flex items-center gap-2 mb-1">
          <Icon name="smart_toy" className="text-primary" />
          <h2 className="font-semibold text-on-surface">Modèle de langage (résumé + XAI)</h2>
        </div>
        <p className="text-xs text-on-surface-variant mb-4">
          Quel LLM génère le résumé et le raisonnement XAI. <strong>N'affecte pas</strong> la
          classification d'émotion (RandomForest, κ 0.47) — uniquement le texte. Les clés API se
          configurent dans le <code>.env</code> du backend.
        </p>
        <div className="inline-flex rounded-lg border border-outline-variant overflow-hidden flex-wrap">
          {[['ollama', 'Qwen (local)'], ['groq', 'Groq — Llama 70B (gratuit)'], ['cerebras', 'Cerebras — Llama 70B (gratuit)'], ['gemini', 'Gemini (cloud)'], ['openrouter', 'OpenRouter (cloud)']].map(([val, label]) => (
            <button
              key={val}
              onClick={() => set('llm_provider', val)}
              className={`px-4 py-2 text-sm font-medium transition-colors ${
                form.llm_provider === val
                  ? 'bg-primary text-on-primary'
                  : 'bg-surface-container-lowest text-on-surface-variant hover:bg-surface-container'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
        {form.llm_provider !== 'ollama' && (
          <p className="text-[11px] text-tertiary mt-3 flex items-start gap-1">
            <Icon name="info" className="text-[14px] mt-px shrink-0" />
            Cloud : les transcriptions (données client) quittent la machine. Pensez confidentialité hors démo.
          </p>
        )}
      </div>

      <div className="flex items-center gap-3">
        <button onClick={save} disabled={saving} className="btn-primary">
          <Icon name="save" className="text-[18px]" /> {saving ? 'Enregistrement…' : 'Enregistrer'}
        </button>
        {saved && (
          <span className="text-sm text-emerald-600 flex items-center gap-1">
            <Icon name="check_circle" className="text-[18px]" /> Enregistré
          </span>
        )}
        {err && <span className="text-sm text-error">{err}</span>}
      </div>
    </div>
  )
}
