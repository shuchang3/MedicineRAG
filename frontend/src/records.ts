import data from './snapshot.json'

export const { runs, docs, scores } = data
export type Run = typeof runs[number]
export type Evidence = typeof docs[number] & { label?: string }
export interface Step {
  stage: string
  title: string
  value: string
  note: string
  warn?: boolean
  ms?: number
  evidence?: string[]
}
export const scenarios: Record<string, string> = {
  normal: '常规检索', narrow: '首轮检索受限', withheld: '移除目标证据'
}
export const documentById = (id: string) => docs.find(doc => doc.id === id)!
export const topic = (r: Run) => documentById(runs.find(item =>
  item.question === r.question && item.scenario === 'normal')!.cited[0]).title
export const strategy = (mode: string) => mode === 'hybrid' ? '混合检索' : '关键词检索'
export const duration = (ms: number) => ms < 1000 ? ms + ' ms' : (ms / 1000).toFixed(2) + ' s'
export function sourceName(url: string) {
  if (url.startsWith('https://www.cdc.gov/')) return 'CDC'
  if (url.startsWith('https://www.who.int/')) return 'WHO'
  return '知识库'
}
export function timeline(run: Run): Step[] {
  const steps: Step[] = [{
    stage: 'analyze', title: '问题分析与路由', value: strategy(run.rounds[0].strategy),
    note: run.scenario === 'narrow' ? '受控实验将首轮检索词限定为“症状”，用于观察系统能否找回相关文档。'
      : run.scenario === 'withheld' ? '本次实验从证据中移除目标文档，检查系统能否在缺证时停止作答。'
      : '根据问题主题和需要核实的要点，选择首轮检索策略。'
  }]
  const grades = run.calls.filter(call => call.stage === 'grade')
  run.rounds.forEach((round, i) => {
    const hybrid = round.strategy === 'hybrid'
    const missing = round.missing > 0
    steps.push({
      stage: 'retrieve', title: i ? '重新检索' : '首轮检索',
      value: round.docs.length + ' 篇', ms: round.ms, evidence: round.docs,
      note: hybrid ? '向量检索与关键词检索分别召回，使用 RRF 融合排序。' : '按关键词匹配，以下是本轮进入判断的证据。'
    }, {
      stage: 'assess', title: i ? '再次判断' : '证据判断', value: missing ? '不足' : '充分',
      ms: grades[i]?.ms, warn: missing, evidence: round.docs,
      note: missing ? '本轮材料仍有 ' + round.missing + ' 个要点缺乏支持。' : '当前证据已覆盖问题所需的要点，可以进入生成阶段。'
    })
    if (i + 1 < run.rounds.length) steps.push({
      stage: 'rewrite', title: '查询改写', value: '触发重检', warn: true,
      note: run.scenario === 'narrow'
        ? '首轮仅命中高血压资料。补充普通感冒主题后，切换至混合检索。'
        : '围绕尚未得到支持的要点调整检索条件，并切换至混合检索。'
    })
  })
  if (run.status !== 'answered') {
    steps.push({ stage: 'stop', title: '停止生成', value: '缺证拒答', warn: true, note: '已用完重检次数，仍有要点无法核实。本次未生成答案。' })
  } else {
    for (const call of run.calls) {
      if (call.stage === 'generate') steps.push({ stage: 'generate', title: '答案生成', value: duration(call.ms), ms: call.ms,
        note: '根据通过评估的材料组织回答，给需要支持的语句附上引用编号。' })
      if (call.stage === 'verify') steps.push({ stage: 'verify', title: '引用校验', value: '通过', ms: call.ms, evidence: run.cited,
        note: '引用编号可以定位到原文，回答通过了逐句支持度检查。' })
    }
  }
  return steps
}
