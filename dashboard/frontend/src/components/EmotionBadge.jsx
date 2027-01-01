// Coarse VALIDATED emotion (Negative/Neutral/Positive) as a "glow" sentiment chip
// (DESIGN.md): desaturated dark background, high-saturation text, leading indicator dot.
const MAP = {
  Negative: {
    label: 'Négatif',
    cls: 'bg-red-950/30 border-red-500/20 text-red-400',
    dot: 'bg-red-500 shadow-[0_0_5px_rgba(239,68,68,0.8)]',
  },
  Neutral: {
    label: 'Neutre',
    cls: 'bg-slate-900/40 border-slate-500/20 text-slate-400',
    dot: 'bg-slate-500',
  },
  Positive: {
    label: 'Positif',
    cls: 'bg-emerald-950/30 border-emerald-500/20 text-emerald-400',
    dot: 'bg-emerald-500 shadow-[0_0_5px_rgba(16,185,129,0.8)]',
  },
}

export default function EmotionBadge({ emotion }) {
  if (!emotion) return null
  const m = MAP[emotion] || { label: emotion, cls: 'bg-slate-900/40 border-slate-500/20 text-slate-400', dot: 'bg-slate-500' }
  return (
    <span className={`inline-flex items-center gap-2 px-2 py-0.5 rounded-full border text-xs ${m.cls}`}>
      <span className={`w-1.5 h-1.5 rounded-full ${m.dot}`} />
      {m.label}
    </span>
  )
}
