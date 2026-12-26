"""Build a self-contained, offline comparison page from two validated runs."""
import argparse
import json
from pathlib import Path

from evals.p5_report import detail
from evals.p6_report import DATA, checked_rows


def build(local, live, output):
    questions = {}
    for name in ("generation_questions", "p6_questions", "p6_challenge"):
        for line in (DATA / (name + ".jsonl")).read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                item = json.loads(line)
                questions[item["query_id"]] = item["question"]
    items = []
    for folder in (local, live):
        for r in checked_rows(folder):
            d = detail(r)
            items.append(dict(s=d["scenario"], id=d["query_id"], split=d["split"],
                              a=d["arm"], rep=d["rep"], q=questions[d["query_id"]],
                              status=d["status"], stop=d["stop"], hit=d["hit1"], ok=d["correct"],
                              ids=r["cited"], gold=r["gold"], answer=r["answer"], ms=d["total_ms"],
                              points=d["points_hit"], count=d["points"], calls=d["calls"],
                              rounds=[t["evidence_doc_ids"] for t in r["rounds"]]))
    data = json.dumps(items, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    output.write_text(HTML.replace("__DATA__", data), encoding="utf8")


HTML = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline';script-src 'unsafe-inline'">
<title>P6 · 检索与回答对照</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1180px;padding:4vw 3vw 6vw;background:#f5f7f6;color:#162f34;font:15px/1.6 system-ui,sans-serif}
small,footer{color:#50676c}b{font-weight:650}h1{font-size:clamp(24px,4vw,38px);margin:6px 0}
nav,section,article{display:flex;gap:12px;flex-wrap:wrap}nav{margin:20px 0}
select,input{font:inherit;color:inherit;border-radius:7px;padding:8px 12px;border:1px solid #b7c8c7;background:white;max-width:100%}
input{flex:1}aside,details{background:white;border:1px solid #d9e3df;border-radius:10px;padding:14px 18px}
aside,article>div{flex:1;min-width:220px}aside strong{display:block;font-size:26px;font-weight:650}
aside:first-child{border-top:4px solid #637b89}aside:nth-child(2){border-top:4px solid #147963}aside:nth-child(3){border-top:4px solid #3166a1}
details{margin:8px 0}summary{cursor:pointer}summary small{display:block;margin-left:18px}
article{border-top:1px solid #dae3df;margin-top:12px;padding-top:12px;overflow-wrap:anywhere}
article p{white-space:pre-wrap;font-size:14px}article small{display:block}em{color:#9c3d1b;font-style:normal}mark{background:#dcf3e7;color:#07553f}
footer{margin-top:24px}#caption{margin-top:24px}
</style>
<small>MEDICINE RELEASE　 /　 P6　 /　 离线评测</small>
<h1>检索与回答对照</h1>
<div id="intro"></div>
<nav><select id="suite" aria-label="场景"><option value="local">扩展知识库 · 本地</option><option value="normal">DeepSeek · 正常</option><option value="withheld">DeepSeek · 缺证</option></select>
<select id="subset" aria-label="题集"><option value="">全部题目</option><option value="regression">原有题</option><option value="extension">扩展题</option><option value="challenge">挑战题</option></select>
<select id="filter" aria-label="筛选"><option value="">全部结果</option><option value="fail">P6 未通过</option><option value="change">通过状态变化</option><option value="rank">重排改变首位命中</option></select>
<input id="search" type="search" placeholder="搜索问题或题号" aria-label="搜索问题或题号"></nav>
<section id="cards"></section><div id="caption"></div><main></main>
<footer>通过要求可答题引用集合与标准集合一致，缺证题明确拒答。首位命中只统计可答题，耗时含全部轮次，不含模型预热。结果仅用于软件评测，不构成医学建议。</footer>
<script>
const rows=__DATA__, $=id=>document.getElementById(id);
function add(parent,tag,value){const n=document.createElement(tag);n.textContent=value;parent.append(n);return n}
function render(){
 const local=$('suite').value==='local',f=$('filter').value;
 $('subset').hidden=!local;$('filter').lastElementChild.disabled=!local;
 $('intro').textContent=local?'P5 使用旧规则，P6 更新证据评估和摘录，P6R 额外重排前五条候选。三个组共用扩展库。':'P5 使用原提示词，G 仅更改证据评估，P6 同时更改评估与生成。仅使用三道获准公开题。';
 const groups=new Map(),text=$('search').value.trim().toLowerCase();
 for(let r of rows){
  if(r.s!==$('suite').value || (local && $('subset').value && r.split!==$('subset').value) || !(r.id+r.q).toLowerCase().includes(text))continue;
  const key=r.id+' / '+r.rep;if(!groups.has(key))groups.set(key,{});groups.get(key)[r.a]=r;
 }
 const list=[...groups.values()].filter(g=>f==='fail'?!g.P6.ok:f==='change'?new Set(Object.values(g).map(r=>r.ok)).size>1:f==='rank'?local&&g.P6.hit!==g.P6R.hit:true);
 const main=document.querySelector('main');main.replaceChildren();$('cards').replaceChildren();
 $('caption').textContent=list.length+' 组配对结果 · 展开查看每轮证据与最终回答';
 if(!list.length)return;
 const names=['P5','G','P6','P6R'].filter(a=>list[0][a]);
 for(let a of names){
  const data=list.map(g=>g[a]),card=add($('cards'),'aside',a),sum=k=>data.reduce((s,r)=>s+(r[k]||0),0),n=data.filter(r=>r.hit!==null).length;
  add(card,'strong',sum('ok')+' / '+list.length+' 通过');
  add(card,'div',n?'首位命中 '+sum('hit')+' / '+n:'全部为缺证题');
  add(card,'div','平均 '+Math.round(sum('ms')/list.length)+' ms');
  if(!local)add(card,'small','调用 '+sum('calls')+' 次'+(sum('count')?' · 要点 '+sum('points')+'/'+sum('count'):''));
 }
 for(let g of list){
  const item=add(main,'details',''),head=add(item,'summary',g.P6.q);
  add(head,'small',g.P6.id+' · 第 '+(g.P6.rep+1)+' 次　'+names.map(a=>a+' '+(g[a].ok?'通过':'未通过')).join('　'));
  add(item,'small','标准文档 '+(g.P6.gold.join('、')||'无完整证据，应拒答'));
  let cols=add(item,'article','');
  for(let a of names){
   const c=add(cols,'div',''),r=g[a];add(c,'b',a+' · '+Math.round(r.ms)+' ms');
   add(c,'small',r.status+' / '+r.stop);
   r.rounds.forEach((ids,i)=>{let t=add(c,'small','第 '+(i+1)+' 轮　');if(!ids.length)t.append('空');
     ids.forEach((id,j)=>{if(j)t.append(' › ');add(t,r.gold.includes(id)?'mark':'span',id)})});
   add(c,'p',r.answer||'未发布回答');add(c,r.ok?'small':'em','引用 '+(r.ids.join('、')||'无'));
   if(r.count)add(c,'small','要点 '+r.points+'/'+r.count);
  }
 }
}
$('suite').onchange=()=>{$('filter').value='';render()};for(let id of ['subset','filter','search'])$(id).oninput=render;render();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("local", "live", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(args.local, args.live, args.output)
