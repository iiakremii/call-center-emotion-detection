import { useEffect, useState } from 'react'
import * as api from '../api.js'
import Icon from './Icon.jsx'

const FAM_COLOR = {
  egemaps: '#4648d4',
  prosody: '#0891b2',
  text: '#64748b',
  nli: '#b45309',
}

function Bar({ label, pct, sub, color }) {
  return (
    <div className="flex items-center gap-3 text-sm">
      <span className="w-44 shrink-0 text-on-surface-variant">
        {label} {sub && <span className="text-xs opacity-70">({sub})</span>}
      </span>
      <div className="flex-1 h-5 rounded bg-surface-container overflow-hidden">
        <div className="h-full rounded" style={{ width: `${pct}%`, background: color }} />
      </div>
      <span className="w-14 text-right tabular-nums font-medium text-on-surface">{pct}%</span>
    </div>
  )
}

// Metric-based explainability of the PIPELINE (not the dataset): which signal families the model
// relies on (Gini), how much each stage contributes (ablation), and where it fails (confusion).
export default function Explainability() {
  const [d, setD] = useState(null)
  const [err, setErr] = useState(false)

  useEffect(() => {
    api.apiGet('/dashboard/explainability').then(setD).catch(() => setErr(true))
  }, [])

  if (err) return null
  if (!d) return null

  if (!d.available) {
    return (
      <div className="card p-5">
        <h2 className="font-semibold text-on-surface flex items-center gap-2 mb-1">
          <Icon name="insights" className="text-primary" /> Explicabilité du modèle
        </h2>
        <p className="text-sm text-on-surface-variant">
          Analyse non générée. Lancez <code className="bg-surface-container px-1 rounded">python scripts/explain_model.py</code> puis rechargez.
        </p>
      </div>
    )
  }

  const acoustic = d.family_importance
    .filter((f) => f.family === 'egemaps' || f.family === 'prosody')
    .reduce((s, f) => s + f.pct, 0)
  const maxK = Math.max(...d.ablation.map((a) => a.kappa), 0.5)

  return (
    <div className="card p-5">
      <h2 className="font-semibold text-on-surface flex items-center gap-2 mb-1">
        <Icon name="insights" className="text-primary" /> Explicabilité du modèle
      </h2>
      <p className="text-xs text-on-surface-variant mb-4">
        Explication du <strong>pipeline</strong> (pas du jeu de données) — mesurée sur le modèle déployé
        ({d.n_calls} appels, {d.n_samples} segments).
      </p>

      {/* Headline insight */}
      <div className="rounded-lg border border-primary/20 bg-primary/5 p-4 mb-5 flex items-start gap-2">
        <Icon name="lightbulb" className="text-primary mt-0.5" />
        <p className="text-sm text-on-surface">
          Le modèle est <strong>{Math.round(acoustic)}% acoustique</strong> : l'émotion est dans la
          <strong> voix</strong>, pas dans les mots (le texte ne pèse que {d.family_importance.find((f) => f.family === 'text')?.pct ?? 0}%).
        </p>
      </div>

      {/* Family importance */}
      <div className="section-label mb-2">Importance par famille de signaux (Gini)</div>
      <div className="space-y-2 mb-6">
        {d.family_importance.map((f) => (
          <Bar key={f.family} label={f.label} sub={`${f.n_features} feat.`} pct={f.pct}
               color={FAM_COLOR[f.family] || '#94a3b8'} />
        ))}
      </div>

      {/* Ablation */}
      <div className="section-label mb-2">Contribution par étape (κ honnête, leave-one-call-out)</div>
      <div className="space-y-2 mb-6">
        {d.ablation.map((a) => (
          <div key={a.stage} className="flex items-center gap-3 text-sm">
            <span className="w-56 shrink-0 text-on-surface-variant truncate">{a.stage}</span>
            <div className="flex-1 h-5 rounded bg-surface-container overflow-hidden">
              <div className="h-full rounded bg-primary/70" style={{ width: `${Math.max(0, (a.kappa / maxK) * 100)}%` }} />
            </div>
            <span className="w-16 text-right tabular-nums font-semibold text-on-surface">{a.kappa.toFixed(2)}</span>
            <span className={`w-14 text-right tabular-nums text-xs ${a.delta >= 0 ? 'text-emerald-600' : 'text-error'}`}>
              {a.delta >= 0 ? '+' : ''}{a.delta.toFixed(2)}
            </span>
          </div>
        ))}
      </div>

      {/* Confusion + per-class */}
      <div className="grid sm:grid-cols-2 gap-5">
        <div>
          <div className="section-label mb-2">Matrice de confusion</div>
          <table className="text-xs border-collapse">
            <thead>
              <tr>
                <th className="p-1.5" />
                {d.confusion.labels.map((l) => (
                  <th key={l} className="p-1.5 font-medium text-on-surface-variant">→{l.slice(0, 3)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {d.confusion.matrix.map((row, i) => (
                <tr key={i}>
                  <td className="p-1.5 font-medium text-on-surface-variant">{d.confusion.labels[i].slice(0, 3)}</td>
                  {row.map((v, j) => (
                    <td key={j}
                        className={`p-1.5 text-center tabular-nums rounded ${i === j ? 'bg-primary/15 text-primary font-semibold' : 'text-on-surface'}`}>
                      {v}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="text-[11px] text-on-surface-variant mt-1">Lignes = vérité · colonnes = prédiction</p>
        </div>
        <div>
          <div className="section-label mb-2">Rappel par classe</div>
          <div className="space-y-2">
            {d.per_class.map((p) => (
              <Bar key={p.label} label={p.label} sub={`n=${p.support}`}
                   pct={Math.round(p.recall * 100)}
                   color={p.label === 'Negative' ? '#ba1a1a' : p.label === 'Positive' ? '#059669' : '#94a3b8'} />
            ))}
          </div>
          <p className="text-[11px] text-on-surface-variant mt-2">
            Positif à 0% : conclusion connue (signal lexical que l'ASR n'entend pas).
          </p>
        </div>
      </div>
    </div>
  )
}
