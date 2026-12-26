import { reactive } from 'vue'
import { documentById, type Evidence, type Step } from './records'

const names: Record<string,string> = {
  analyze: '问题分析与路由', retrieve: '知识检索', assess: '证据判断', rewrite: '查询改写',
  generate: '答案生成', verify: '引用校验'
}
export const liveEnabled = import.meta.env.DEV && ['127.0.0.1','localhost'].includes(location.hostname)
interface Citation { citation_id: string; doc_id: string; text: string; source_ref: string }
export function useLive() {
  const state = reactive({
    question: '', answer: '', status: '', pending: false, error: '', message: '',
    disclaimer: '', ms: 0, steps: [] as Step[], sources: [] as Evidence[]
  })
  let socket: WebSocket | null = null
  let timeout = 0
  function stop(reason = '') {
    clearTimeout(timeout)
    const old = socket
    socket = null
    old?.close(1000, 'finished')
    state.pending = false
    state.error = reason
  }
  function ask(question: string) {
    if (!liveEnabled || state.pending || !question.trim()) return
    Object.assign(state, { question, answer: '', status: '', pending: true, error: '', disclaimer: '',
      message: '正在连接本地服务…', steps: [], sources: [], ms: 0 })
    const failed = '连接中断，请检查本地 8765 端口的 Agent 服务后重试。'
    try {
      const ws = socket?.readyState === WebSocket.OPEN
        ? socket : new WebSocket('ws://' + location.host + '/ws/rag')
      socket = ws
      timeout = window.setTimeout(() => stop('等待超时，请检查本地模型与数据库。'), 120000)
      const send = () => {
        if (socket === ws) ws.send(JSON.stringify({ question, public_only: true }))
      }
      if (ws.readyState === WebSocket.OPEN) send()
      else ws.onopen = send
      ws.onclose = ws.onerror = () => {
        if (socket !== ws) return
        if (state.pending) stop(failed)
        else socket = null
      }
      ws.onmessage = event => {
        if (socket !== ws) return
        try {
          const msg = JSON.parse(event.data)
          if (!state.pending) return
          if (msg.type === 'error') return stop(msg.message || failed)
          if (msg.type === 'status') {
            state.message = msg.message
            if (!msg.stage) return
            const stage = String(msg.stage)
            const step: Step = {
              stage, title: names[stage] || stage, note: msg.message,
              warn: stage === 'rewrite' || msg.message.includes('不足'),
              value: msg.attempt ? '第 ' + msg.attempt + ' 轮' : ''
            }
            if (stage === 'assess') {
              if (state.steps.at(-1)?.stage === stage) state.steps.pop()
              if (msg.message.includes('证据充分')) step.value = '充分'
              if (step.warn) step.value = '不足'
            }
            if (stage === 'retrieve') step.title = msg.attempt > 1 ? '重新检索' : '首轮检索'
            if (stage === 'rewrite') step.value = '触发重检'
            state.steps.push(step)
          } else if (msg.type === 'done') {
            state.status = msg.status
            state.answer = msg.answer || ''
            state.ms = Math.round(msg.total_seconds * 1000)
            state.disclaimer = msg.disclaimer || ''
            state.sources = (msg.citations || []).map((c: Citation) => ({
              label: c.citation_id, id: c.doc_id, title: documentById(c.doc_id)?.title || c.doc_id,
              text: c.text, url: c.source_ref || ''
            }))
            const verify = state.steps.find(s => s.stage === 'verify')
            if (verify) {
              verify.warn = state.status !== 'answered' || !state.sources.length
              verify.value = verify.warn ? '未通过' : '通过'
            }
            clearTimeout(timeout)
            state.pending = false
          }
        } catch { stop('响应格式异常，请确认本地服务版本。') }
      }
    } catch { stop(failed) }
  }
  return { state, ask, stop }
}
