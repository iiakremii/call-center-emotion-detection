// Tiny dependency-free SVG charts for the supervisor dashboard. Kept minimal on purpose —
// the data behind them is real but sparse, so a full chart lib would be overkill.
import { useId } from 'react'

// Sentiment palette (Vivid Pulse): saturated green/slate/red that read on the dark surface.
const POS = '#10b981', NEU = '#64748b', NEG = '#ef4444'

// Donut built from stacked stroke-dasharray arcs. data = [{ label, value, color }].
// Optional centerValue/centerSub render a label in the hole; legend shows as glow pill rows below.
export function DonutChart({ data, size = 176, thickness = 22, centerValue, centerSub }) {
  const total = data.reduce((s, d) => s + d.value, 0)
  const r = (size - thickness) / 2
  const c = 2 * Math.PI * r
  let offset = 0
  // Unique mask id per instance so two donuts on a page don't collide.
  const maskId = `donut-${useId().replace(/:/g, '')}`

  return (
    <div className="flex-1 flex flex-col items-center justify-center gap-stack-md">
      <div className="relative shrink-0" style={{ width: size, height: size }}>
        <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} className="-rotate-90">
          {/* Clockwise sweep: a white reveal-arc whose dashoffset draws from circ→0 on mount,
              uncovering the coloured ring beneath. Plays once; data-gated; skipped under reduced-motion. */}
          <defs>
            <mask id={maskId}>
              <circle
                cx={size / 2} cy={size / 2} r={r} fill="none" stroke="#fff"
                strokeWidth={thickness + 1} strokeDasharray={c}
                className={total > 0 ? 'donut-reveal-mask' : undefined}
                style={{ '--circ': `${c}px` }}
              />
            </mask>
          </defs>
          <circle
            cx={size / 2} cy={size / 2} r={r} fill="none" strokeWidth={thickness}
            stroke="currentColor" className="text-surface-container-high"
          />
          <g mask={`url(#${maskId})`}>
          {total > 0 &&
            data.map((d, i) => {
              const len = (d.value / total) * c
              const seg = (
                <circle
                  key={i} cx={size / 2} cy={size / 2} r={r} fill="none" stroke={d.color}
                  strokeWidth={thickness} strokeDasharray={`${len} ${c - len}`}
                  strokeDashoffset={-offset} strokeLinecap="butt"
                />
              )
              offset += len
              return seg
            })}
          </g>
        </svg>
        {centerValue != null && (
          <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none">
            <span className="text-2xl font-bold text-white leading-none tabular-nums">{centerValue}</span>
            {centerSub && (
              <span className="font-mono text-[10px] uppercase tracking-wider text-on-surface-variant mt-0.5">{centerSub}</span>
            )}
          </div>
        )}
      </div>
      <ul className="w-full space-y-2">
        {data.map((d, i) => (
          <li key={i} className="flex items-center justify-between bg-surface-container-high/50 px-3 py-2 rounded-lg">
            <span className="flex items-center gap-2">
              <span className="w-2.5 h-2.5 rounded-full" style={{ background: d.color, boxShadow: `0 0 8px ${d.color}80` }} />
              <span className="text-sm text-on-surface">{d.label}</span>
            </span>
            <span className="font-mono font-bold text-primary tabular-nums">
              {total ? Math.round((d.value / total) * 100) : 0}%
            </span>
          </li>
        ))}
      </ul>
    </div>
  )
}

// One 100%-stacked bar per analyzed call (négatif / neutre / positif). Reads cleanly even with
// many calls — scan for the red-heavy ones. points = [{ call_id, pos_pct, neg_pct }].
export function MoodBars({ points }) {
  const w = 640, h = 232, padL = 50, padR = 10, padT = 14, padB = 32
  const pw = w - padL - padR, ph = h - padT - padB
  const n = points.length
  const slot = n > 0 ? pw / n : pw
  const bw = Math.max(2, Math.min(18, slot * 0.78))
  const base = padT + ph
  const grid = [0, 50, 100]
  // show ~10 evenly-spaced call-id ticks so labels never overlap
  const step = Math.max(1, Math.round(n / 10))

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto" role="img"
         aria-label="Humeur par appel">
      {/* y-axis title (explains what the bar height means) */}
      <text transform="rotate(-90)" x={-(padT + ph / 2)} y={12} textAnchor="middle"
            className="fill-on-surface-variant" fontSize="10">% des segments de l'appel</text>
      {grid.map((g) => {
        const y = padT + ((100 - g) / 100) * ph
        return (
          <g key={g}>
            <line x1={padL} x2={w - padR} y1={y} y2={y} stroke="#333333" strokeWidth="1" />
            <text x={padL - 6} y={y + 4} textAnchor="end"
                  className="fill-on-surface-variant" fontSize="10">{g}%</text>
          </g>
        )
      })}
      {/* x-axis title */}
      <text x={padL + pw / 2} y={h - 4} textAnchor="middle"
            className="fill-on-surface-variant" fontSize="10">un appel = une barre (n° d'appel)</text>
      <g className={n > 0 ? 'chart-draw-rise' : undefined}>
      {points.map((p, i) => {
        const neg = Math.max(0, p.neg_pct || 0)
        const pos = Math.max(0, p.pos_pct || 0)
        const neu = Math.max(0, 100 - neg - pos)
        const cx = padL + i * slot + (slot - bw) / 2
        const hNeg = (neg / 100) * ph, hNeu = (neu / 100) * ph, hPos = (pos / 100) * ph
        const yNeg = base - hNeg, yNeu = yNeg - hNeu, yPos = yNeu - hPos
        const tip = `#${p.call_id} — nég ${Math.round(neg)}% · neu ${Math.round(neu)}% · pos ${Math.round(pos)}%`
        return (
          <g key={p.call_id ?? i}>
            <title>{tip}</title>
            <rect x={cx} y={yNeg} width={bw} height={hNeg} fill={NEG} />
            <rect x={cx} y={yNeu} width={bw} height={hNeu} fill={NEU} />
            <rect x={cx} y={yPos} width={bw} height={hPos} fill={POS} rx="1.5" />
            {i % step === 0 && (
              <text x={cx + bw / 2} y={h - 18} textAnchor="middle"
                    className="fill-on-surface-variant" fontSize="9">#{p.call_id}</text>
            )}
          </g>
        )
      })}
      </g>
    </svg>
  )
}

// Two lines (positive / negative %) over the chronological sequence of analyzed calls.
// points = [{ pos_pct, neg_pct, label }].
export function MoodLineChart({ points }) {
  const w = 620, h = 240, padL = 34, padR = 12, padT = 16, padB = 28
  const n = points.length
  const xs = (i) => (n <= 1 ? padL + (w - padL - padR) / 2 : padL + (i * (w - padL - padR)) / (n - 1))
  const ys = (v) => padT + ((100 - v) * (h - padT - padB)) / 100
  const line = (key) => points.map((p, i) => `${i ? 'L' : 'M'}${xs(i)},${ys(p[key])}`).join(' ')
  const grid = [0, 25, 50, 75, 100]

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto" role="img"
         aria-label="Évolution du sentiment client">
      {grid.map((g) => (
        <g key={g}>
          <line x1={padL} x2={w - padR} y1={ys(g)} y2={ys(g)} stroke="#333333" strokeWidth="1" />
          <text x={padL - 8} y={ys(g) + 4} textAnchor="end"
                className="fill-on-surface-variant" fontSize="10">{g}</text>
        </g>
      ))}
      {n > 0 && (
        <g className="chart-draw-wipe">
          {/* Positive "pulse" line — thin with a coloured glow (DESIGN.md). */}
          <path d={line('pos_pct')} fill="none" stroke={POS} strokeWidth="2.5"
                strokeLinejoin="round" strokeLinecap="round"
                style={{ filter: `drop-shadow(0 0 6px ${POS}99)` }} />
          <path d={line('neg_pct')} fill="none" stroke={NEG} strokeWidth="2"
                strokeDasharray="5 4" strokeLinejoin="round" strokeLinecap="round" />
          {points.map((p, i) => (
            <g key={i}>
              <circle cx={xs(i)} cy={ys(p.pos_pct)} r="3" fill={POS} />
              <circle cx={xs(i)} cy={ys(p.neg_pct)} r="2.5" fill={NEG} />
              {p.label && (
                <text x={xs(i)} y={h - 8} textAnchor="middle"
                      className="fill-on-surface-variant" fontSize="9">{p.label}</text>
              )}
            </g>
          ))}
        </g>
      )}
    </svg>
  )
}
