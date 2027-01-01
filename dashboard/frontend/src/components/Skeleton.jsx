// Lightweight loading placeholder — a pulsing block. Compose with width/height utility classes.
export default function Skeleton({ className = '' }) {
  return <div className={`animate-pulse rounded bg-on-surface/10 ${className}`} />
}
