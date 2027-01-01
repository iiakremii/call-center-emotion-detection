import { Routes, Route, Navigate } from 'react-router-dom'
import { useAuth } from './auth.jsx'
import Layout from './components/Layout.jsx'
import Login from './components/Login.jsx'
import Dashboard from './components/Dashboard.jsx'
import Analyses from './components/Analyses.jsx'
import Parametres from './components/Parametres.jsx'
import ReviewQueue from './components/ReviewQueue.jsx'
import AllCalls from './components/AllCalls.jsx'
import AgentList from './components/AgentList.jsx'
import AgentCalls from './components/AgentCalls.jsx'
import CallDetail from './components/CallDetail.jsx'
import Contacts from './components/Contacts.jsx'
import ContactProfile from './components/ContactProfile.jsx'
import { AgentLayout, AgentHome, AgentCallDetail } from './components/AgentSpace.jsx'

function Protected({ children }) {
  const { token } = useAuth()
  return token ? children : <Navigate to="/login" replace />
}

export default function App() {
  const { role } = useAuth()

  // Agent accounts get a minimal, read-only shell scoped to their own calls; the
  // management routes don't even exist for them (their APIs would refuse the token anyway).
  if (role === 'agent') {
    return (
      <Routes>
        <Route path="/login" element={<Login />} />
        <Route
          element={
            <Protected>
              <AgentLayout />
            </Protected>
          }
        >
          <Route path="/" element={<AgentHome />} />
          <Route path="/calls/:callId" element={<AgentCallDetail />} />
        </Route>
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    )
  }

  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route
        element={
          <Protected>
            <Layout />
          </Protected>
        }
      >
        <Route path="/" element={<Dashboard />} />
        <Route path="/queue" element={<ReviewQueue />} />
        <Route path="/appels" element={<AllCalls />} />
        <Route path="/analyses" element={<Analyses />} />
        <Route path="/parametres" element={<Parametres />} />
        <Route path="/agents" element={<AgentList />} />
        <Route path="/agents/:agentId" element={<AgentCalls />} />
        <Route path="/calls/:callId" element={<CallDetail />} />
        <Route path="/contacts" element={<Contacts />} />
        <Route path="/contacts/:contactId" element={<ContactProfile />} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  )
}
