<script setup lang="ts">
import { computed, ref } from 'vue'
import { BookOpenText, ChartColumn, ExternalLink, Search, Lightbulb, X } from 'lucide-vue-next'
import { docs, scores, sourceName } from './records'
defineProps<{library: boolean}>()
const filter = ref('全部')
const term = ref('')
const visible = computed(() => docs.filter(d =>
  (filter.value === '全部' || d.title === filter.value) &&
  [d.title, d.text, d.id, sourceName(d.url)].join(' ').toLowerCase().includes(term.value.toLowerCase().trim())))
const subset = ref('all')
const results = computed(() => scores.filter(r => r.subset === subset.value))
const metrics = [
  { key: 'correct', label: '任务通过', format: (x:number) => x + ' / ' + results.value[0]!.n },
  { key: 'hit1', label: 'Hit@1', format: (x:number) => (x*100).toFixed(1)+'%' },
  { key: 'recall5', label: 'Recall@5', format: (x:number) => (x*100).toFixed(1)+'%' },
  { key: 'rr5', label: 'MRR@5', format: (x:number) => x.toFixed(3) },
  { key: 'avg_total_ms', label: '平均耗时', format: (x:number) => Math.round(x)+' ms' }
] as const
</script>

<template>
  <section class="panel explorer" v-if="library">
    <div class="row heading"><BookOpenText class="teal"/><h1>知识库</h1><span class="muted">{{ visible.length }} / {{ docs.length }} 条摘要</span>
      <div class="search end"><Search :size="16"/><input aria-label="搜索知识库" v-model="term" placeholder="搜索关键词、来源或文档 ID"/>
        <button v-if="term" class="icon" aria-label="清空搜索" @click="term=''"><X :size="15"/></button></div></div>
    <div class="row filters">
      <button v-for="name in ['全部', ...new Set(docs.map(d=>d.title))]" :key="name" :aria-pressed="filter===name" @click="filter=name">{{ name }}</button>
    </div>
    <div class="library">
      <article v-for="d in visible" :key="d.id">
        <div class="row"><h3>{{ d.title }}</h3><span class="end muted numeric">{{ d.id }}</span></div>
        <p>{{ d.text }}</p>
        <a :href="d.url" target="_blank" rel="noopener noreferrer">{{sourceName(d.url)}} · 查看来源 <ExternalLink :size="13"/></a>
      </article>
    </div>
    <div class="idle" v-if="!visible.length">没有匹配的摘要<button class="secondary" @click="term=''; filter='全部'">清除筛选</button></div>
  </section>
  <section class="panel explorer" v-else>
    <div class="row heading"><ChartColumn class="teal"/><h1>评测对比</h1>
      <div class="row filters end">
        <button :aria-pressed="subset==='all'" @click="subset='all'">全部 72 题</button>
        <button :aria-pressed="subset==='challenge'" @click="subset='challenge'">挑战 12 题</button>
      </div>
    </div>
    <p class="muted">P6 本地评测 · 同一扩展知识库 · 未调用外部大模型</p>
    <div class="bench">
      <div v-for="r in results" :key="r.arm">
        <div class="row"><strong>{{ r.arm==='P6R'?'P6 + 重排':r.arm }}</strong>
          <span class="end numeric">{{ (r.correct/r.n*100).toFixed(1) }}%</span></div>
        <div class="track"><div :style="{width:100*r.correct/r.n+'%'}"></div></div>
        任务通过率
      </div>
    </div>
    <table>
      <thead><tr><th>指标</th><th>P5</th><th>P6</th><th>P6 + 重排</th></tr></thead>
      <tbody><tr v-for="m in metrics" :key="m.key"><th scope="row">{{ m.label }}</th>
        <td v-for="r in results" :key="r.arm">{{ m.format(r[m.key]) }}</td></tr></tbody>
    </table>
    <div class="detail">
      <div class="row"><Lightbulb class="teal"/><h3>重排的收益与成本</h3></div>
      <p>加入重排后，可答题首位命中率提升 {{ ((results[2]!.hit1-results[1]!.hit1)*100).toFixed(1) }} 个百分点，平均耗时增加 {{ ((results[2]!.avg_total_ms-results[1]!.avg_total_ms)/1000).toFixed(2) }} 秒，最终通过题数未变。</p>
    </div>
    <p class="muted">P5 为原闭环策略。P6 同时更新了主题覆盖、证据判断和回答生成。P6 + 重排仅新增 BGE-Reranker-v2-M3。检索指标按可答题统计。</p>
  </section>
</template>
