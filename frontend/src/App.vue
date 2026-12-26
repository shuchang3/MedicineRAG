<script setup lang="ts">
import { ref, watch } from 'vue'
import { MessagesSquare, LibraryBig, ChartColumn, ChevronDown, CircleHelp, X, PlayCircle, Radio, Check } from 'lucide-vue-next'
import Workbench from './Workbench.vue'
import Explorer from './Explorer.vue'
import { liveEnabled } from './live'
import mark from './mark.svg?inline'

const tabs = [
  { label: '知识问答', icon: MessagesSquare },
  { label: '知识库', icon: LibraryBig },
  { label: '评测对比', icon: ChartColumn }
]
const tab = ref(0)
const live = ref(false)
const dialog = ref<HTMLDialogElement>()
const mode = ref(false)
function show(choose: boolean) {
  mode.value = choose
  dialog.value?.showModal()
}
function switchMode(next: boolean) {
  live.value = next
  tab.value = 0
  dialog.value?.close()
}
watch(tab, i => { document.title = tabs[i]!.label + ' · MedicineRAG' })
</script>

<template>
  <header class="masthead">
    <div class="wrap bar">
      <button class="brand" @click="tab = 0"><img :src="mark" alt="">MedicineRAG</button>
      <nav aria-label="主导航">
        <button v-for="(t, i) in tabs" :key="t.label" :aria-current="tab === i ? 'page' : undefined"
          @click="tab = i"><component :is="t.icon" />{{ t.label }}</button>
      </nav>
      <div class="tools">
        <button class="mode" @click="show(true)" aria-haspopup="dialog">
          <span class="dot"></span>{{ live ? '本地实时' : '演示模式' }}<ChevronDown :size="15"/>
        </button>
        <button class="icon hint" aria-label="使用说明" title="使用说明" @click="show(false)"><CircleHelp :size="20"/></button>
      </div>
    </div>
  </header>
  <main class="wrap">
    <Workbench v-show="tab === 0" :active="tab === 0" :live="live" />
    <Explorer v-show="tab !== 0" :library="tab === 1"/>
  </main>
  <footer class="wrap">内容仅用于技术演示与知识检索研究，不作为医疗建议。</footer>
  <dialog ref="dialog" @click.self="dialog?.close()" aria-labelledby="dialog-heading">
    <div class="modal">
      <div class="row"><h2 id="dialog-heading">{{ mode ? '问答模式' : '使用说明' }}</h2>
        <button class="icon end" aria-label="关闭" @click="dialog?.close()"><X/></button></div>
      <template v-if="mode">
        <button class="option" :aria-pressed="!live" @click="switchMode(false)"><PlayCircle/>
          <span>演示模式<small>回放已归档的 DeepSeek 问答，无需连接后端。</small></span><Check v-if="!live"/></button>
        <button class="option" :aria-pressed="live" :disabled="!liveEnabled" @click="switchMode(true)"><Radio/>
          <span>本地实时<small>{{ liveEnabled ? '通过本机 Agent 提交已审核的公开问题。可能产生模型调用费用。' : '仅在本地开发环境开放，静态站点只提供回放。' }}</small></span><Check v-if="live"/></button>
      </template>
      <div class="help" v-else>
        <h3>回放一次检索</h3><p>选择案例后，点击「重新播放」。可暂停、调整速度，或通过进度条跳到指定步骤。播放速度仅影响演示节奏。</p>
        <h3>查看证据</h3><p>点击检索步骤查看候选文档，点击回答里的引用编号定位原文。回放中的耗时、检索结果与回答来自 P5 实验，路由和改写说明按流程整理。</p>
        <h3>对比质量与成本</h3><p>知识库展示 21 条公开摘要。评测页使用 P6 本地实验统计，独立于问答页的 DeepSeek 回放。</p>
      </div>
    </div>
  </dialog>
</template>
