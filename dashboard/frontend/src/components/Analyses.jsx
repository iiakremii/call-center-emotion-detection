import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import * as api from '../api.js'
import Icon from './Icon.jsx'
import { MoodLineChart } from './charts.jsx'
import Explainability from './Explainability.jsx'

const dayLabel = (iso) => {
  try {
    const d = new Date(iso)
    return `${String(d.getDate()).padStart(2, '0')}/${String(d.getMonth() + 1).padStart(2, '0')}`
  } catch {
    return iso
  }
}

// Horizontal bar row.
function Bar({ label, value, max, suffix = '', color = 'var(--primary, #4648d4)', extra }) {
  const pct = max > 0 ? Math.round((value / max) * 100) : 0
  return (
    <div className="flex items-center gap-3 text-sm">
      <span className="w-40 shrink-0 truncate text-on-surface-variant">{label}</span>
      <div className="flex-1 h-5 rounded bg-surface-container overflow-hidden">
        <div className="h-full rounded" style={{ width: `${pct}%`, background: color }} />
      </div>
      <span className="w-16 text-right tabular-nums font-medium text-on-surface">
        {value}{suffix}
      </span>
      {extra && <span className="w-16 text-right text-xs text-on-surface-variant">{extra}</span>}
    </div>
  )
}

export default function Analyses() {
  const [data, setData] = useState(null)
  const [err, setErr] = useState(false)

  useEffect(() => {
    api.apiGet('/dashboard/analytics').then(setData).catch(() => setErr(true))
  }, [])

  if (err) return <p className="text-error">Impossible de charger les analyses.</p>
  if (!data) return <p className="text-on-surface-variant">Chargement…</p>

  const trend = data.trend.map((t) => ({ ...t, label: dayLabel(t.day) }))
  const maxTheme = Math.max(1, ...data.themes.map((t) => t.calls))
  const categories = data.categories || []
  const terms = data.terms || []
  const maxCat = Math.max(1, ...categories.map((c) => c.calls))
  const maxTermW = Math.max(1e-6, ...terms.map((t) => t.weight))
  const maxAgentCalls = Math.max(1, ...data.agents.map((a) => a.total))
  const complaintPct = data.complaint.analyzed
    ? Math.round((data.complaint.count / data.complaint.analyzed) * 100)
    : 0

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-on-surface">Analyses</h1>
        <p className="text-sm text-on-surface-variant mt-0.5">
          Tendances et thèmes agrégés sur les appels analysés.
        </p>
      </div>

      {/* Trend + complaint */}
      <div className="grid lg:grid-cols-[1.6fr_1fr] gap-4 items-stretch">
        <div className="card p-5">
          <div className="flex items-center justify-between mb-4">
            <h2 className="font-semibold text-on-surface flex items-center gap-2">
              <Icon name="trending_up" className="text-primary" /> Humeur client par jour
            </h2>
            <div className="flex items-center gap-4 text-xs text-on-surface-variant">
              <span className="flex items-center gap-1.5"><span className="w-4 h-0.5 bg-emerald-600 inline-block rounded" /> Positif</span>
              <span className="flex items-center gap-1.5"><span className="w-4 border-t-2 border-dashed border-error inline-block" /> Négatif</span>
            </div>
          </div>
          {trend.length > 0 ? (
            <MoodLineChart points={trend} />
          ) : (
            <Empty label="Pas encore de données de tendance." />
          )}
        </div>

        <div className="card p-5 flex flex-col">
          <h2 className="font-semibold text-on-surface flex items-center gap-2 mb-4">
            <Icon name="report" className="text-error" /> Taux de réclamation
          </h2>
          <div className="flex-1 flex flex-col items-center justify-center text-center">
            <div className="text-5xl font-bold text-error tabular-nums">{complaintPct}%</div>
            <div className="text-sm text-on-surface-variant mt-2">
              {data.complaint.count} appel{data.complaint.count > 1 ? 's' : ''} avec réclamation
              <br />sur {data.complaint.analyzed} analysé{data.complaint.analyzed > 1 ? 's' : ''}
            </div>
          </div>
        </div>
      </div>

      {/* Themes */}
      <div className="card p-5">
        <h2 className="font-semibold text-on-surface flex items-center gap-2 mb-1">
          <Icon name="tag" className="text-primary" /> Thèmes récurrents
        </h2>
        <p className="text-xs text-on-surface-variant mb-4">
          Approximatif — détecté par mots-clés dans la transcription (FR + darija), qui est elle-même imparfaite.
        </p>
        {data.themes.length > 0 ? (
          <div className="space-y-2.5">
            {data.themes.map((t) => (
              <Bar key={t.theme} label={t.theme} value={t.calls} max={maxTheme} suffix=" appels" />
            ))}
          </div>
        ) : (
          <Empty label="Aucun thème détecté dans les transcriptions." />
        )}
      </div>

      {/* Call types + distinctive terms */}
      <div className="grid lg:grid-cols-2 gap-4 items-start">
        <div className="card p-5">
          <h2 className="font-semibold text-on-surface flex items-center gap-2 mb-1">
            <Icon name="category" className="text-primary" /> Type d'appel
          </h2>
          <p className="text-xs text-on-surface-variant mb-4">
            Motif dominant par appel, extrait par LLM (repli mots-clés).
            {data.category_sources && (data.category_sources.llm + data.category_sources.keywords) > 0 && (
              <span className="block mt-0.5 opacity-80">
                Source : {data.category_sources.llm} appel{data.category_sources.llm > 1 ? 's' : ''} via LLM,{' '}
                {data.category_sources.keywords} via mots-clés.
              </span>
            )}
          </p>
          {categories.length > 0 ? (
            <div className="space-y-2.5">
              {categories.map((c) => (
                <Bar key={c.category} label={c.category} value={c.calls} max={maxCat} suffix=" appels" />
              ))}
            </div>
          ) : (
            <Empty label="Pas encore de catégories." />
          )}
        </div>

        <div className="card p-5">
          <h2 className="font-semibold text-on-surface flex items-center gap-2 mb-1">
            <Icon name="tag" className="text-primary" /> Termes distinctifs
          </h2>
          <p className="text-xs text-on-surface-variant mb-4">
            Termes les plus saillants (TF-IDF) au-delà du lexique fixe — extraits d'un ASR imparfait.
          </p>
          {terms.length > 0 ? (
            <div className="flex flex-wrap gap-2">
              {terms.map((t) => (
                <span
                  key={t.term}
                  className="text-sm font-medium px-2.5 py-1 rounded-full bg-primary/10 text-primary"
                  style={{ fontSize: `${0.78 + 0.5 * (t.weight / maxTermW)}rem` }}
                  title={`poids ${t.weight}`}
                >
                  {t.term}
                </span>
              ))}
            </div>
          ) : (
            <Empty label="Pas assez de texte pour extraire des termes." />
          )}
        </div>
      </div>

      {/* Per-agent — customer load */}
      <div className="card p-5">
        <h2 className="font-semibold text-on-surface flex items-center gap-2 mb-1">
          <Icon name="groups" className="text-primary" /> Charge émotionnelle par conseiller
        </h2>
        <p className="text-xs text-on-surface-variant mb-4">
          Le ressenti des <strong>clients</strong> reçus par chaque conseiller — pas une évaluation de l'agent.
        </p>
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left section-label border-b border-outline-variant">
              <th className="py-2 font-semibold">Conseiller</th>
              <th className="py-2 font-semibold text-right">Appels</th>
              <th className="py-2 font-semibold text-right">Analysés</th>
              <th className="py-2 font-semibold text-right">À examiner</th>
              <th className="py-2 font-semibold text-right">% négatif (clients)</th>
            </tr>
          </thead>
          <tbody>
            {data.agents.map((a) => (
              <tr key={a.agent_id} className="border-b border-outline-variant/50 last:border-0">
                <td className="py-2.5">
                  <Link to={`/agents/${a.agent_id}`} className="font-medium text-on-surface hover:text-primary">
                    {a.name}
                  </Link>
                </td>
                <td className="py-2.5 text-right tabular-nums text-on-surface-variant">{a.total}</td>
                <td className="py-2.5 text-right tabular-nums text-on-surface-variant">{a.analyzed}</td>
                <td className="py-2.5 text-right tabular-nums">
                  {a.review > 0 ? <span className="text-error font-medium">{a.review}</span> : '0'}
                </td>
                <td className="py-2.5 text-right tabular-nums">
                  {a.neg_pct == null ? <span className="text-on-surface-variant">—</span>
                    : <span className={a.neg_pct >= 40 ? 'text-error font-medium' : 'text-on-surface'}>{a.neg_pct}%</span>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <ReliabilityPanel />
      <Explainability />
    </div>
  )
}

// Static, measured results from the project's evaluation (inter-annotator study).
function ReliabilityPanel() {
  return (
    <div className="card p-5">
      <h2 className="font-semibold text-on-surface flex items-center gap-2 mb-1">
        <Icon name="verified" className="text-primary" /> Fiabilité du modèle
      </h2>
      <p className="text-xs text-on-surface-variant mb-4">
        Pourquoi faire confiance (ou non) à ces résultats — mesuré honnêtement, pas un chiffre marketing.
      </p>

      <div className="grid sm:grid-cols-2 gap-4 mb-5">
        <div className="rounded-lg border border-outline-variant/50 bg-surface-container p-4">
          <div className="section-label mb-1">Accord entre 2 humains (plafond)</div>
          <div className="text-3xl font-bold text-emerald-600 tabular-nums">κ 0.62</div>
          <div className="text-xs text-on-surface-variant mt-1">Substantiel — la tâche est bien définie</div>
        </div>
        <div className="rounded-lg border border-outline-variant/50 bg-surface-container p-4">
          <div className="section-label mb-1">Modèle (validation honnête)</div>
          <div className="text-3xl font-bold text-primary tabular-nums">κ 0.47</div>
          <div className="text-xs text-on-surface-variant mt-1">Modéré — solide mais sous le plafond humain</div>
        </div>
      </div>

      <div className="section-label mb-2">Par classe d'émotion</div>
      <div className="flex flex-wrap gap-2 mb-4">
        <Chip tone="ok" label="Négatif — fiable (rappel 64 %)" />
        <Chip tone="ok" label="Neutre — fiable (rappel 91 %)" />
        <Chip tone="warn" label="Positif — incertain (humains aussi en désaccord)" />
      </div>

      <p className="text-xs text-on-surface-variant leading-relaxed">
        κ (kappa de Cohen) mesure l'accord au-delà du hasard. On le rapporte plutôt que la précision brute,
        trompée par le déséquilibre des classes. Le modèle (0.47) reste sous le plafond humain (0.62) :
        il y a une marge réelle, surtout sur la frontière Neutre↔Négatif et la classe Positif (que les humains
        eux-mêmes peinent à trancher).
      </p>
    </div>
  )
}

function Chip({ tone, label }) {
  const cls = tone === 'warn'
    ? 'bg-amber-400/15 text-amber-400 border border-amber-400/40'
    : 'bg-emerald-100 text-emerald-700'
  return <span className={`text-xs font-medium px-2.5 py-1 rounded-full ${cls}`}>{label}</span>
}

function Empty({ label }) {
  return (
    <div className="h-40 flex flex-col items-center justify-center text-center gap-2 text-on-surface-variant">
      <Icon name="insights" className="text-3xl opacity-40" />
      <span className="text-sm">{label}</span>
    </div>
  )
}
