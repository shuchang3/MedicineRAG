import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// The proxy is for local development only. Do not forward cross-site handshakes.
const backend = 'http://127.0.0.1:8765'
const origins = new Set(['http://127.0.0.1:5173', 'http://localhost:5173'])
export default defineConfig({
  plugins: [vue()],
  base: './',
  server: {
    host: '127.0.0.1', port: 5173, strictPort: true,
    proxy: {
      '^/ws/rag$': {
        target: backend, ws: true,
        configure(proxy) {
          proxy.on('proxyReqWs', (upstream, req) => {
            if (origins.has(req.headers.origin)) upstream.setHeader('Origin', backend)
            else upstream.setHeader('Origin', 'null')
          })
        }
      }
    }
  },
  preview: { host: '127.0.0.1', proxy: {} }
})
