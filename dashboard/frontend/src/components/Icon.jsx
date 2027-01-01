// Thin wrapper over Google Material Symbols (loaded in index.html). Replaces the old emoji icons.
//   <Icon name="dashboard" />            → outlined, 20px
//   <Icon name="call" fill />            → filled variant
//   <Icon name="warning" className="text-error text-[16px]" />
export default function Icon({ name, fill = false, className = '', style }) {
  return (
    <span
      className={`material-symbols-outlined${fill ? ' fill' : ''} ${className}`}
      style={style}
      aria-hidden="true"
    >
      {name}
    </span>
  )
}
