import assert from 'node:assert/strict'
import test from 'node:test'
import { readFileSync } from 'node:fs'

const { docs, runs, scores } = JSON.parse(readFileSync(new URL('../src/snapshot.json', import.meta.url)))
const ids = new Set(docs.map(doc => doc.id))

test('public knowledge snapshot contains only expected reviewed sources', () => {
  assert.equal(ids.size, 21)
  for (const doc of docs) {
    assert.match(doc.id, /^(knowledge_00[123]|p6_(0[1-9]|1[0-8]))$/)
    assert.match(doc.url, /^https:\/\/www\.(who\.int|cdc\.gov)\//)
  }
})

test('each replay resolves all evidence and published citations', () => {
  assert.equal(runs.length, 7)
  for (const r of runs) {
    assert.equal(r.calls.filter(c => c.stage === 'grade').length, r.rounds.length)
    for (const round of r.rounds) for (const id of round.docs) assert.ok(ids.has(id))
    if (r.status === 'answered') {
      assert.equal(r.calls.at(-1).stage, 'verify')
      assert.equal(r.cited.length, 1)
      assert.ok(r.rounds.at(-1).docs.includes(r.cited[0]))
      assert.match(r.answer, /\[S1\]/)
    } else {
      assert.equal(r.scenario, 'withheld')
      assert.equal(r.answer, '')
      assert.deepEqual(r.cited, [])
    }
  }
})

test('controlled case switches strategy and recovers the target', () => {
  const r = runs.find(x => x.scenario === 'narrow')
  assert.deepEqual(r.rounds.map(x => x.strategy), ['keyword', 'hybrid'])
  assert.ok(!r.rounds[0].docs.includes(r.cited[0]))
  assert.equal(r.rounds[1].docs[0], r.cited[0])
})

test('evaluation arms have aligned sample populations', () => {
  for (const [set, n] of [['all',72],['challenge',12]]) {
    const rows = scores.filter(r => r.subset === set)
    assert.deepEqual(rows.map(r => r.arm), ['P5','P6','P6R'])
    assert.ok(rows.every(r => r.n === n && r.correct <= n && r.avg_total_ms > 0))
    assert.equal(rows[1].correct, rows[2].correct)
  }
})
