import { createContext, useContext, useState } from 'react'
import * as api from './api.js'

const AuthCtx = createContext(null)

export function AuthProvider({ children }) {
  const [token, setToken] = useState(() => localStorage.getItem('token'))
  const [role, setRole] = useState(() => localStorage.getItem('role') || 'admin')
  const [name, setName] = useState(() => localStorage.getItem('displayName') || '')

  const login = async (u, p) => {
    await api.login(u, p)
    setToken(localStorage.getItem('token'))
    setRole(localStorage.getItem('role') || 'admin')
    setName(localStorage.getItem('displayName') || '')
  }
  const logout = () => {
    localStorage.removeItem('token')
    localStorage.removeItem('role')
    localStorage.removeItem('displayName')
    setToken(null)
    setRole('admin')
    setName('')
  }

  return <AuthCtx.Provider value={{ token, role, name, login, logout }}>{children}</AuthCtx.Provider>
}

export const useAuth = () => useContext(AuthCtx)
