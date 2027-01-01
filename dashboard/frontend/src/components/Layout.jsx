import { Outlet, Link, useNavigate, useLocation } from 'react-router-dom'
import { useState, useEffect } from 'react'
import { useAuth } from '../auth.jsx'
import * as api from '../api.js'
import Icon from './Icon.jsx'
import NotificationBell from './NotificationBell.jsx'

function NavItem({ icon, label, to, active, disabled, badge }) {
  const base = 'flex items-center gap-3 px-4 py-3 font-mono text-[13px] transition-colors'
  if (disabled) {
    return (
      <div className={`${base} text-outline cursor-not-allowed select-none`} title="Bientôt disponible">
        <Icon name={icon} />
        <span className="font-medium">{label}</span>
        <span className="ml-auto text-[10px] font-semibold uppercase tracking-wide bg-surface-container text-on-surface-variant px-1.5 py-0.5 rounded-full">
          bientôt
        </span>
      </div>
    )
  }
  return (
    <Link
      to={to}
      className={`${base} rounded-r-sm ${
        active
          ? 'bg-primary-container text-white font-bold border-r-4 border-primary'
          : 'text-on-surface-variant hover:bg-secondary-container hover:text-on-surface'
      }`}
    >
      <Icon name={icon} fill={active} />
      <span className="flex-1">{label}</span>
      {badge > 0 && (
        <span className={`min-w-[20px] text-center text-[10px] font-semibold px-2 py-0.5 rounded-full ${
          active ? 'bg-white/20 text-white' : 'bg-primary-container text-white'
        }`}>
          {badge}
        </span>
      )}
    </Link>
  )
}

export default function Layout() {
  const { logout } = useAuth()
  const nav = useNavigate()
  const { pathname } = useLocation()
  const [busy, setBusy] = useState(false)
  const [queueCount, setQueueCount] = useState(0)
  const [drawerOpen, setDrawerOpen] = useState(false)

  // Close the mobile drawer whenever the route changes (i.e. after tapping a link).
  useEffect(() => { setDrawerOpen(false) }, [pathname])

  const onDashboard = pathname === '/'
  const onQueue = pathname.startsWith('/queue')
  const onAppels = pathname.startsWith('/appels') || pathname.startsWith('/calls')
  const onContacts = pathname.startsWith('/contacts')
  const onAgents = pathname.startsWith('/agents')
  const onAnalyses = pathname.startsWith('/analyses')
  const onParametres = pathname.startsWith('/parametres')

  // Keep the "À traiter" badge fresh: on navigation + a slow poll.
  useEffect(() => {
    let alive = true
    const refresh = () =>
      api.apiGet('/queue').then((d) => alive && setQueueCount(d.unresolved)).catch(() => {})
    refresh()
    const t = setInterval(refresh, 25000)
    return () => { alive = false; clearInterval(t) }
  }, [pathname])

  const simulate = async () => {
    setBusy(true)
    try {
      const call = await api.apiPost('/simulation/incoming')
      nav(`/agents/${call.agent_id}`)
    } finally {
      setBusy(false)
    }
  }

  // Sidebar header — brand block shared between desktop rail and mobile drawer.
  const brand = (
    <div className="px-6 mb-8">
      <h2 className="font-display text-2xl font-bold text-primary">Supervision</h2>
      <p className="font-mono text-[10px] text-on-surface-variant uppercase tracking-[0.15em] mt-0.5">
        Qualité Émotionnelle
      </p>
    </div>
  )

  // The navigation links, shared between the desktop sidebar and the mobile drawer.
  const navLinks = (
    <nav className="flex flex-col gap-1 px-3">
      <NavItem icon="dashboard" label="Tableau de bord" to="/" active={onDashboard} />
      <NavItem icon="flag" label="À traiter" to="/queue" active={onQueue} badge={queueCount} />
      <NavItem icon="call" label="Historique des appels" to="/appels" active={onAppels} />
      <NavItem icon="contacts" label="Clients" to="/contacts" active={onContacts} />
      <NavItem icon="groups" label="Conseillers" to="/agents" active={onAgents} />
      <NavItem icon="analytics" label="Analyses" to="/analyses" active={onAnalyses} />
      <NavItem icon="settings" label="Paramètres" to="/parametres" active={onParametres} />
    </nav>
  )

  return (
    <div className="min-h-screen bg-background text-on-surface">
      {/* Global top bar — glassmorphic over the dark surface (DESIGN.md 12px backdrop blur). */}
      <header className="fixed top-0 left-0 w-full h-16 z-50 flex items-center justify-between px-4 md:px-gutter
                         backdrop-blur-md bg-surface/80 border-b border-card-border">
        <div className="flex items-center gap-2 md:gap-stack-md">
          <button
            onClick={() => setDrawerOpen(true)}
            className="md:hidden text-on-surface p-1.5 -ml-1 rounded hover:bg-secondary-container/50"
            aria-label="Ouvrir le menu"
          >
            <Icon name="menu" />
          </button>
          <Link to="/" className="flex items-center gap-2.5 hover:opacity-90 transition-opacity">
            <Icon name="graphic_eq" fill className="text-primary" />
            <span className="font-display text-xl font-extrabold text-on-surface tracking-tight">Supervision Émotion</span>
          </Link>
        </div>
        <div className="flex items-center gap-2 md:gap-stack-sm">
          <NotificationBell />
          <Link to="/parametres" aria-label="Paramètres"
                className="hidden md:flex text-on-surface-variant hover:text-on-surface hover:bg-secondary-container/50 p-2 rounded-full transition-colors">
            <Icon name="settings" />
          </Link>
          <button onClick={simulate} disabled={busy} className="btn-primary ml-1 md:ml-2">
            <Icon name="call" className="text-[18px]" />
            <span className="hidden sm:inline">{busy ? '…' : 'Appel entrant'}</span>
          </button>
          <button
            onClick={() => { logout(); nav('/login') }}
            className="hidden md:inline text-on-surface-variant hover:text-on-surface font-mono text-[12px] transition-colors ml-2"
          >
            Déconnexion
          </button>
        </div>
      </header>

      {/* Mobile drawer */}
      {drawerOpen && (
        <div className="md:hidden fixed inset-0 z-[60]">
          <div className="absolute inset-0 bg-black/60" onClick={() => setDrawerOpen(false)} />
          <aside className="absolute left-0 top-0 h-full w-72 bg-surface-container-low border-r border-card-border shadow-card flex flex-col py-6 overflow-y-auto">
            <div className="flex items-start justify-between pr-4">
              {brand}
              <button
                onClick={() => setDrawerOpen(false)}
                className="text-on-surface-variant hover:text-primary p-1"
                aria-label="Fermer le menu"
              >
                <Icon name="close" />
              </button>
            </div>
            {navLinks}
          </aside>
        </div>
      )}

      <div className="flex pt-16">
        {/* Side navigation (desktop) — 280px rail. */}
        <aside className="hidden md:flex flex-col py-stack-md border-r border-card-border bg-surface-container-low
                          fixed left-0 top-16 w-[280px] h-[calc(100vh-4rem)] overflow-y-auto z-40">
          {brand}
          {navLinks}
        </aside>

        <main className="flex-1 md:ml-[280px] p-gutter md:p-stack-lg max-w-[1600px] w-full bg-background">
          <Outlet />
        </main>
      </div>

      {/* Mobile bottom nav */}
      <footer className="md:hidden fixed bottom-0 left-0 w-full bg-surface-container-lowest border-t border-card-border flex justify-around items-center h-16 z-50">
        <Link to="/" className={`flex flex-col items-center gap-1 ${onDashboard ? 'text-primary' : 'text-on-surface-variant'}`}>
          <Icon name="dashboard" fill={onDashboard} />
          <span className="text-[10px] font-mono">Bord</span>
        </Link>
        <Link to="/queue" className={`flex flex-col items-center gap-1 ${onQueue ? 'text-primary' : 'text-on-surface-variant'}`}>
          <Icon name="flag" fill={onQueue} />
          <span className="text-[10px] font-mono">À traiter</span>
        </Link>
        <Link to="/appels" className={`flex flex-col items-center gap-1 ${onAppels ? 'text-primary' : 'text-on-surface-variant'}`}>
          <Icon name="call" fill={onAppels} />
          <span className="text-[10px] font-mono">Appels</span>
        </Link>
        <Link to="/parametres" className={`flex flex-col items-center gap-1 ${onParametres ? 'text-primary' : 'text-on-surface-variant'}`}>
          <Icon name="settings" fill={onParametres} />
          <span className="text-[10px] font-mono">Réglages</span>
        </Link>
      </footer>
    </div>
  )
}
