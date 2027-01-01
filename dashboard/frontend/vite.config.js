import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  // strictPort: never silently drift to 5174 — the backend CORS only trusts :5173, so a drifted
  // port breaks login. Fail loudly instead if 5173 is taken (then free it and retry).
  server: { port: 5173, strictPort: true },
})
