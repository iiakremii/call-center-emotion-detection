import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useAuth } from '../auth.jsx'
import Icon from './Icon.jsx'

export default function Login() {
  const { login } = useAuth()
  const nav = useNavigate()
  const [u, setU] = useState('')
  const [p, setP] = useState('')
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)

  const submit = async (e) => {
    e.preventDefault()
    setErr('')
    setBusy(true)
    try {
      await login(u, p)
      nav('/')
    } catch {
      setErr('Identifiants invalides')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="min-h-screen flex items-center justify-center p-4 bg-gradient-to-br from-[#3a3cc0] via-primary to-[#2f2ebe]">
      <form
        onSubmit={submit}
        className="bg-surface-container-lowest rounded-2xl shadow-card w-full max-w-sm p-8 space-y-5 border border-white/10"
      >
        <div className="flex flex-col items-center text-center">
          <div className="w-14 h-14 rounded-2xl bg-primary text-white flex items-center justify-center mb-3 shadow-md">
            <Icon name="support_agent" fill className="text-[28px]" />
          </div>
          <h1 className="text-lg font-semibold text-on-surface">Supervision Émotion</h1>
          <p className="text-xs text-on-surface-variant mt-0.5">Centre d'appel — espace superviseur</p>
        </div>

        {err && (
          <div className="text-sm text-on-error-container bg-error-container/60 border border-error/20 rounded-lg px-3 py-2 flex items-center gap-2">
            <Icon name="error" className="text-[18px]" /> {err}
          </div>
        )}

        <div className="space-y-3">
          <label className="block">
            <span className="text-xs font-medium text-on-surface-variant">Utilisateur</span>
            <input className="input mt-1" value={u} onChange={(e) => setU(e.target.value)} placeholder="Ex. admin" />
          </label>
          <label className="block">
            <span className="text-xs font-medium text-on-surface-variant">Mot de passe</span>
            <input
              type="password"
              className="input mt-1"
              value={p}
              onChange={(e) => setP(e.target.value)}
              placeholder="••••••••"
            />
          </label>
        </div>

        <button type="submit" disabled={busy} className="btn-primary w-full py-2.5">
          {busy ? 'Connexion…' : 'Connexion'}
        </button>
      </form>
    </div>
  )
}
