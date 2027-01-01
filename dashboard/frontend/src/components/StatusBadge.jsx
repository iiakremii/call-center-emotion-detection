// Status pills, Vivid Pulse "glow" style: desaturated dark bg + high-saturation text + border.
const STYLE = {
  new: 'bg-primary-container/15 text-primary border-primary-container/30',
  analyzing: 'bg-amber-950/30 text-amber-400 border-amber-500/20 motion-safe:animate-pulse',
  analyzed: 'bg-emerald-950/30 text-emerald-400 border-emerald-500/20',
  error: 'bg-red-950/30 text-red-400 border-red-500/20',
}
const LABEL = { new: 'Nouveau', analyzing: 'En analyse…', analyzed: 'Analysé', error: 'Erreur' }

export default function StatusBadge({ status }) {
  return (
    <span className={`inline-block whitespace-nowrap px-2 py-0.5 rounded font-bold uppercase text-[10px] tracking-wide border ${STYLE[status] || 'bg-slate-900/40 text-slate-400 border-slate-500/20'}`}>
      {LABEL[status] || status}
    </span>
  )
}
