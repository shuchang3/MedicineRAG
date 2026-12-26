<script setup lang="ts">
import { ref, computed, watch } from 'vue'
import { Workflow, ScanSearch, Search, FileCheck2, PenLine, RefreshCw, Sparkles, ShieldCheck,
  CircleStop, Lightbulb, ChevronRight, ChevronLeft, ListTree } from 'lucide-vue-next'
import { duration, documentById, type Step } from './records'
const props = defineProps<{ steps: Step[], selected: number, cursor: number, live: boolean }>()
defineEmits<{ inspect: [index: number] }>()
const icons: Record<string, typeof Search> = {
  analyze: ScanSearch, retrieve: Search, assess: FileCheck2, rewrite: PenLine,
  generate: Sparkles, verify: ShieldCheck, stop: CircleStop
}
const step = computed(() => props.steps[props.selected])
const expanded = ref('')
watch(step, () => expanded.value = '')
</script>

<template>
  <aside class="trace">
    <div class="row section-head"><Workflow class="teal" :size="20"/><h2>检索过程</h2>
      <span class="engine end">LangGraph</span></div>
    <div v-if="!steps.length" class="idle"><ListTree :size="30"/>提交问题后将在这里展示检索过程</div>
    <template v-else>
      <ol class="timeline">
        <li v-for="(s,i) in steps" :key="i" :class="{ future:i>cursor, warn:s.warn }">
          <button :aria-pressed="selected===i" @click="$emit('inspect', i)">
            <span class="node"><component :is="s.stage === 'retrieve' && i > 1 ? RefreshCw : icons[s.stage] || Search" :size="16"/></span>
            <span>{{ s.title }}</span><span class="end value">{{ i>cursor ? '待执行' : s.value }}</span>
            <ChevronRight class="arrow" :size="15"/>
          </button>
        </li>
      </ol>
      <div v-if="step" class="detail">
        <div class="row">
          <Lightbulb class="teal" :size="17"/>
          <h3>{{ step.stage === 'rewrite' && !live ? '为什么需要重检？' : step.title }}</h3>
          <span v-if="step.ms != null" class="end muted numeric">{{ duration(step.ms) }}</span>
          <div class="row mini" :class="{ end:step.ms == null }">
            <button aria-label="上一步详情" :disabled="selected<=0" @click="$emit('inspect',selected-1)"><ChevronLeft :size="15"/></button>
            <button aria-label="下一步详情" :disabled="selected>=steps.length-1" @click="$emit('inspect',selected+1)"><ChevronRight :size="15"/></button>
          </div>
        </div>
        <p>{{ step.note }}</p>
        <div class="evidence" v-if="step.evidence?.length">
          <button v-for="(id,i) in step.evidence" :key="id" @click="expanded=expanded===id?'':id"
            :aria-expanded="expanded===id">{{ i+1 }} · {{ documentById(id).title }}</button>
          <p v-if="expanded">{{ documentById(expanded).text }}</p>
        </div>
      </div>
    </template>
  </aside>
</template>
