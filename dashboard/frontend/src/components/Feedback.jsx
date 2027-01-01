import { useState } from 'react'
import * as api from '../api.js'
import Icon from './Icon.jsx'

const EMO = [
  ['Negative', 'Négatif'],
  ['Neutral', 'Neutre'],
  ['Positive', 'Positif'],
]

// Human-in-the-loop: the supervisor confirms or corrects the model's verdict. Stored as fresh,
// in-domain ground truth (exportable from the Paramètres/analytics CSV) — this is what closes the loop.
export default function Feedback({ call, onChange }) {
  const fb = call.feedback
  const [correcting, setCorrecting] = useState(false)
  const [busy, setBusy] = useState(false)

  const submit = async (verdict, corrected_emotion) => {
    setBusy(true)
    try {
      await api.apiPost(`/calls/${call.id}/feedback`, { json: { verdict, corrected_emotion } })
      setCorrecting(false)
      onChange && onChange()
    } finally {
      setBusy(false)
    }
  }

  const clear = async () => {
    setBusy(true)
    try {
      await fetch(`${api.BASE}/calls/${call.id}/feedback`, {
        method: 'DELETE',
        headers: { Authorization: `Bearer ${localStorage.getItem('token')}` },
      })
      onChange && onChange()
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="card p-5">
      <div className="flex items-center gap-2 mb-1">
        <Icon name="rate_review" className="text-primary" />
        <h3 className="font-semibold text-on-surface">Votre avis sur l'analyse</h3>
      </div>
      <p className="text-xs text-on-surface-variant mb-4">
        Le verdict du modèle est-il correct ? Votre retour devient une donnée de référence qui sert à
        améliorer le modèle (κ 0.47 → plus haut).
      </p>

      {fb ? (
        <div className="flex items-center justify-between flex-wrap gap-3">
          <div className="flex items-center gap-2 text-sm">
            {fb.verdict === 'correct' ? (
              <span className="inline-flex items-center gap-1.5 text-emerald-700 bg-emerald-100 px-3 py-1 rounded-full font-medium">
                <Icon name="thumb_up" className="text-[16px]" /> Verdict confirmé juste
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 text-on-error-container bg-error-container/50 px-3 py-1 rounded-full font-medium">
                <Icon name="edit" className="text-[16px]" /> Corrigé en «&nbsp;{EMO.find((e) => e[0] === fb.corrected_emotion)?.[1] || fb.corrected_emotion}&nbsp;»
              </span>
            )}
          </div>
          <button onClick={clear} disabled={busy} className="text-xs text-on-surface-variant hover:text-error flex items-center gap-1">
            <Icon name="close" className="text-[16px]" /> Effacer mon avis
          </button>
        </div>
      ) : correcting ? (
        <div>
          <p className="text-sm text-on-surface-variant mb-2">Quelle était la vraie émotion dominante du client ?</p>
          <div className="flex flex-wrap gap-2">
            {EMO.map(([val, label]) => (
              <button key={val} onClick={() => submit('incorrect', val)} disabled={busy}
                      className="btn-soft">
                {label}
              </button>
            ))}
            <button onClick={() => setCorrecting(false)} disabled={busy} className="btn text-on-surface-variant hover:bg-surface-container">
              Annuler
            </button>
          </div>
        </div>
      ) : (
        <div className="flex flex-wrap gap-2">
          <button onClick={() => submit('correct')} disabled={busy}
                  className="btn bg-emerald-600 text-white hover:bg-emerald-700">
            <Icon name="thumb_up" className="text-[18px]" /> Verdict juste
          </button>
          <button onClick={() => setCorrecting(true)} disabled={busy} className="btn-soft">
            <Icon name="thumb_down" className="text-[18px]" /> À corriger
          </button>
        </div>
      )}
    </div>
  )
}
