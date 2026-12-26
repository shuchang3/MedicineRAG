<script setup lang="ts">
import { computed, ref, watch, onUnmounted, nextTick } from 'vue'
import { History, ChevronDown, UserRound, Copy, Check, BookOpenText, ExternalLink, ChevronUp, Activity,
  ShieldCheck, Clock3, RotateCcw, Play, Pause, AlertCircle, X, Radio, Send, LoaderCircle, Square, MessagesSquare } from 'lucide-vue-next'
import { documentById, duration, runs, scenarios, sourceName, timeline, topic, type Evidence } from './records'
import { useLive } from './live'
import Trace from './Trace.vue'

const props = defineProps<{ live: boolean, active: boolean }>()
const { state, ask, stop } = useLive()
const chosen = ref(runs.findIndex(r => r.scenario === 'narrow'))
const run = computed(() => runs[chosen.value]!)
const steps = computed(() => props.live ? state.steps : timeline(run.value))
const last = computed(() => steps.value.length - 1)
const cursor = ref(last.value)
const selected = ref(steps.value.findIndex(s => s.stage === 'rewrite'))
const archived = computed(() => !props.live && cursor.value === last.value)
const complete = computed(() => props.live ? !!state.status && !state.error : archived.value)
const answered = computed(() => (props.live ? state.status : run.value.status) === 'answered')
const answer = computed(() => props.live ? state.answer : run.value.answer)
const question = computed(() => props.live ? state.question : run.value.question)
const sources = computed<Evidence[]>(() => props.live ? state.sources : run.value.cited.map((id, i) =>
  ({ ...documentById(id), label: 'S' + (i + 1) })))
const checked = computed(() => answered.value && steps.value.some(s => s.stage === 'verify') && sources.value.length > 0)
const chunks = computed(() => answer.value.split(/(\[S\d+\])/g).map(text => ({
  text, ref: sources.value.find(d => '[' + d.label + ']' === text)
})))
const prompt = ref(runs[0]!.question)
const questions = [...new Set(runs.map(r => r.question))]
const dialog = ref<HTMLDialogElement>()
const quote = ref('S1')
const copied = ref('')
const speed = ref(1)
const playing = ref(false)
let timer = 0
let copyTimer = 0
function pause() {
  clearTimeout(timer)
  playing.value = false
}
function reset() {
  pause()
  cursor.value = last.value
  const rewrite = steps.value.findIndex(s => s.stage === 'rewrite')
  selected.value = rewrite >= 0 ? rewrite : last.value
  quote.value = sources.value[0]?.label || ''
  copied.value = ''
}
function selectCase(i: number) {
  chosen.value = i
  reset()
  dialog.value?.close()
}
function inspect(i: number) {
  if (!props.live && !archived.value) seek(i)
  else selected.value = i
  if (window.matchMedia('(max-width: 800px)').matches) {
    nextTick(() => document.querySelector('.trace .detail')?.scrollIntoView({ block: 'nearest' }))
  }
}
function seek(index: number) {
  pause()
  cursor.value = selected.value = index
}
function advance() {
  clearTimeout(timer)
  if (!playing.value) return
  timer = window.setTimeout(() => {
    selected.value = ++cursor.value
    if (cursor.value >= last.value) pause()
    else advance()
  }, 1150 / speed.value)
}
function togglePlay() {
  if (playing.value) return pause()
  if (archived.value) seek(0)
  playing.value = true
  advance()
}
watch(speed, advance)
watch(() => props.active, visible => { if (!visible) pause() })
watch(() => props.live, () => {
  if (state.pending) stop('已停止接收本次回答。')
  reset()
})
watch(() => state.steps.length, () => {
  if (props.live) cursor.value = selected.value = last.value
})
watch(() => state.sources, () => { if (props.live) quote.value = state.sources[0]?.label ?? '' })
onUnmounted(() => { pause(); stop(); clearTimeout(copyTimer) })
function submit() {
  copied.value = ''
  ask(prompt.value)
}
async function copyAnswer() {
  try {
    await navigator.clipboard.writeText(answer.value)
    copied.value = '已复制'
  } catch { copied.value = '请手动复制' }
  clearTimeout(copyTimer)
  copyTimer = window.setTimeout(() => copied.value = '', 1800)
}
async function locate(id: string) {
  quote.value = id
  await nextTick()
  const el = document.getElementById('quote-' + id)
  el?.focus({ preventScroll: true })
  el?.scrollIntoView({ block: 'nearest' })
}
</script>

<template>
  <div class="panel desk">
    <section class="chat">
      <div class="row section-head">
        <component :is="live ? Radio : History" class="teal" :size="20" />
        <h1>{{ live ? '实时问答' : '问答回放' }}</h1>
        <span v-if="!live" class="scenario">{{ scenarios[run.scenario] }}</span>
        <button v-if="!live" class="end secondary" @click="pause(); dialog?.showModal()"
          aria-haspopup="dialog">切换案例<ChevronDown :size="15"/></button>
      </div>
      <div class="conversation">
        <div class="question" v-if="question">
          <p>{{ question }}</p><span class="avatar"><UserRound :size="19"/></span>
        </div>
        <div v-if="live && !question" class="idle"><MessagesSquare :size="32"/><h2>选择一个公开问题开始检索</h2>
          <p>本地 Agent 将返回检索进度、回答和引用。</p></div>
        <article v-else>
          <div class="row assistant">
            <span class="avatar"><Activity :size="22" :stroke-width="2.3"/></span>
            <strong>MedicineRAG</strong><span class="model">{{ live ? 'Agent' : 'DeepSeek' }}</span>
            <button v-if="complete && answer" class="icon end" aria-label="复制回答" title="复制回答" @click="copyAnswer">
              <span v-if="copied" role="status">{{ copied }}</span><Copy v-else :size="17"/>
            </button>
          </div>
          <div class="response" aria-live="polite">
            <p v-if="live && state.error" class="notice"><AlertCircle/>{{ state.error }}</p>
            <div v-else-if="!complete" class="waiting">
              <div class="row"><LoaderCircle v-if="playing || state.pending" class="spin" :size="18"/>
                {{ live ? state.message : steps[cursor]?.title }}<span v-if="!live" class="end muted">{{ cursor+1 }} / {{ steps.length }}</span></div>
              <p v-if="!live">{{ steps[cursor]?.note }}</p>
            </div>
            <template v-else>
              <p class="answer" v-if="answer"><template v-for="(part,i) in chunks" :key="i"><button v-if="part.ref"
                class="citation" :aria-label="'查看引用 ' + part.ref.label" @click="locate(part.ref.label!)">{{ part.ref.label }}</button><template v-else>{{ part.text }}</template></template></p>
              <p v-else class="notice"><AlertCircle/>当前证据不足，已停止生成回答。</p>
              <section v-for="doc in sources" :key="doc.label" class="source">
                <button class="source-title" :id="'quote-'+doc.label" :aria-expanded="quote===doc.label"
                  @click="quote = quote===doc.label ? '' : doc.label!">
                  <BookOpenText class="teal"/><span class="sid">{{ doc.label }}</span>
                  <strong>{{ doc.title === '感冒' ? '普通感冒' : doc.title }}</strong>
                  <span class="end row">{{ quote===doc.label?'收起':'展开' }}原文<component :is="quote===doc.label?ChevronUp:ChevronDown" :size="15"/></span>
                </button>
                <div class="quote" v-if="quote===doc.label">
                  <blockquote>{{ doc.text }}</blockquote>
                  <a v-if="doc.url.startsWith('https://')" :href="doc.url" target="_blank" rel="noopener noreferrer">
                    {{ sourceName(doc.url) }} · 查看来源 <ExternalLink :size="13"/></a>
                </div>
              </section>
              <p v-if="live && state.disclaimer" class="muted">{{ state.disclaimer }}</p>
            </template>
          </div>
        </article>
      </div>
      <div v-if="!live" class="dock">
        <div class="row controls">
          <div class="summary">
            <div class="row" :class="archived && !answered ? 'amber':'teal'">
              <component :is="!archived?Clock3:checked?ShieldCheck:AlertCircle" :size="17"/>
              {{ archived ? checked ? '引用校验通过' : '证据不足，已拒答' : playing ? '正在回放' : '已暂停' }}
            </div>
            <div class="numeric">{{ run.rounds.length }} 轮检索 <b>·</b> {{ run.calls.length }} 次模型调用 <b>·</b> {{ duration(run.ms) }}</div>
          </div>
          <div class="row actions">
            <label class="speed"><select aria-label="播放速度" v-model.number="speed">
              <option v-for="s in [0.5,1,1.5,2]" :key="s" :value="s">{{ s }}×</option></select><ChevronDown :size="14"/></label>
            <button class="primary" @click="togglePlay"><component :is="playing?Pause:archived?RotateCcw:Play" :size="16"/>
              {{ playing?'暂停回放':archived?'重新播放':'继续播放' }}</button>
          </div>
        </div>
        <input type="range" aria-label="回放进度" min="0" :max="last" :value="cursor"
          :aria-valuetext="steps[cursor]?.title" @input="seek(($event.target as HTMLInputElement).valueAsNumber)"
          :style="{ '--progress': 100 * cursor / last + '%' }"/>
      </div>
      <form v-else class="dock" @submit.prevent="submit">
        <div v-if="complete" class="row teal"><ShieldCheck v-if="checked" :size="17"/>
          {{ checked ? '引用校验通过' : answered ? '已完成' : '未发布回答' }} · {{ duration(state.ms) }}</div>
        <label for="prompt">已审核的公开问题</label>
        <div class="row compose">
          <select id="prompt" v-model="prompt" :disabled="state.pending"><option v-for="q in questions" :key="q">{{q}}</option></select>
          <button class="primary" type="submit" v-if="!state.pending"><Send :size="16"/>提问</button>
          <button class="secondary" type="button" v-else @click="stop('已停止接收本次回答。')"><Square :size="15"/>停止接收</button>
        </div>
        <small>问题将发送给本机后端，按配置调用模型，可能产生费用。</small>
      </form>
    </section>
    <Trace :steps="steps" :selected="selected" :cursor="cursor" :live="live" @inspect="inspect"/>
    <dialog ref="dialog" @click.self="dialog?.close()" aria-label="切换回放案例">
      <div class="modal">
        <div class="row"><h2>切换回放案例</h2><button class="icon end" aria-label="关闭" @click="dialog?.close()"><X/></button></div>
        <template v-for="scenario in ['narrow','normal','withheld']" :key="scenario">
          <h3 class="group">{{ scenarios[scenario] }}</h3>
          <template v-for="(r,i) in runs" :key="i">
            <button v-if="r.scenario===scenario" class="option case" :aria-pressed="chosen===i" @click="selectCase(i)">
              <span class="tag">{{ topic(r) }}</span><span>{{r.question}}</span><Check v-if="chosen===i"/>
            </button>
          </template>
        </template>
      </div>
    </dialog>
  </div>
</template>
