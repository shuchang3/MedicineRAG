# P6｜扩展知识库、证据评估与重排测试

在 Ubuntu 24.04 的 WSL 终端执行。完整数据、耗时和局限见 [P6 评测报告](langgraph_p6_evaluation.md)。

## 1. 先复算已归档的实验

```bash
cd ~/projects/medicineRAG
source .venv/bin/activate
python -m evals.p6_report docs/p6/local docs/p6/live
PYTHON_DOTENV_DISABLED=1 python -m unittest discover -s tests -p 'test_p6.py' -v
python -m evals.p6_dashboard docs/p6/local docs/p6/live docs/p6/comparison.html
```

复算只依据归档的 `rows.jsonl`、`meta.json` 和版本对应的题库、语料，在同一路径重新生成 CSV。无需模型、数据库或 API。单测使用模拟依赖。若数据已修改，指纹不符时脚本会拒绝复算，需用对应版本的题库或重跑。

最后一条命令重新生成[离线对照页](p6/comparison.html)。直接用浏览器打开即可。选“挑战题”及“P6 未通过”能定位陌生问法的失败项。切换到 DeepSeek 正常场景，搜索“高血压”，展开记录可对照各组回答与要点数。若要展示新跑的结果，将前两个路径换为对应的本地和真实运行目录，并指定新的 HTML 输出路径。

## 2. 本机运行准备

```bash
cd ~/projects/medicineRAG
source .venv/bin/activate
unset PYTHON_DOTENV_DISABLED
export RAG_ENABLED=1 RAG_METHOD=hybrid RAG_RETRY_DEMO=0
export RAG_ALLOW_FREE_TEXT=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false
docker ps --filter name=medical-rag-postgres
```

已有数据库运行于本机。容器停止时可用 `docker start medical-rag-postgres`。保留项目原有的数据库和模型路径配置。权重默认为 `~/projects/medical-ai/models/bge-m3`、`~/projects/medical-ai/models/bge-reranker-v2-m3`。

本机已经导入 21 条记录。新环境有相同数据库表和模型时，才需要执行下面的导入。使用独立集合，不要将输入指向病例文件或把目标改成原知识库。

```bash
PGOPTIONS='' python -u -m rag.ingestion \
  --input evals/datasets/p6_corpus.jsonl --collection knowledge_p6_local
```

导入器按内容和索引版本跳过未变记录，不传 `--sync`。评测启动时校验本机集合的文档编号、内容指纹和索引版本。

## 3. 用单题检查本地检索闭环

```bash
python -u -m evals.run_p6 --arm P6 --ask '哮喘的表现及常见诱因有哪些？'
python -u -m evals.run_p6 --arm P6R --ask '哮喘的表现及常见诱因有哪些？'
python -u -m evals.run_p6 --arm P6 --ask '普通感冒有哪些表现和并发症？'
```

前两次检查 `answered`、两条引用及各轮证据编号。重排组有多个候选时，`trace` 中应有 `rerank_seconds`、`rerank_candidates`。第三次应返回 `no_answer`，仅有“表现”证据不能回答“并发症”。`--ask` 只接受题集或原公开题中的完整问法，包含标点。每条独立命令都可能重新冷启动。

## 4. 一次运行本地三组对照

```bash
python -u -m evals.run_p6
python -m evals.p6_report local
```

默认 72 题 × 3 组，共 216 次。按题轮换执行顺序，共用同进程加载的模型。可加 `--repeat 2` 重复计时。重排在 CPU 上较慢，等最后一行 `Done` 后再汇总。不要并行加载多套大模型做耗时比较。

| 组别 | 检查内容 |
|---|---|
| P5 | 保持旧本地规则，使用同一扩展库 |
| P6 | 新的证据判断、缺项改写、按问题顺序摘录与原文校验 |
| P6R | 在 P6 每轮最多五条候选上做 BGE 交叉编码器重排。少于两条时跳过 |

脚本读写 `evals/results/p6_local_<时间>/`。报告命令也能显式传目录。看 `summary.csv` 的 `all`、`regression`、`extension`、`challenge` 各行，结合 `pairs.csv` 中的 `delta_correct` 和首位命中变化检查得失。耗时单位为毫秒，`avg_rerank_ms` 按全部题平均，包含未重排题的零耗时，`reranked` 计调用轮次。对照原始证据和引用请看 `rows.jsonl`。

## 5. 复测真实 DeepSeek，会产生费用

沿用第 2 节环境和项目已有的 DeepSeek 密钥。仅允许官方端点、原有 3 道公开问题与 `knowledge_v1` 中的已审核内容。

```bash
python -u -m evals.run_p6_live --public-only
python -m evals.p6_report live
```

正常场景每题跑 P5、G、P6 三组，缺证场景每题跑 P5、P6 两组，共 15 次。缺证只修改该请求可见的证据，不删除数据库内容。留意 `q_gen_002` 是否覆盖全部 3 个参考要点，缺证时是否均拒答。真实回答会有波动，不能要求逐字或耗时一致。

## 6. 在独立项目中试用

先激活根目录的 .venv。使用原始 3 个公开问题时，参考 [本地工作台说明](../README.md)。下列命令直接调用主图，适合验证扩展题。脚本不会把本地扩展题发到云端。

```bash
RAG_P6_LOCAL=1 RAG_P6_RERANK=0 PGOPTIONS='-c default_transaction_read_only=on' python -m agent.main --public --query '哮喘的表现及常见诱因有哪些？'
```

将 RAG_P6_RERANK 设为 1 可验证本机重排。实时工作台仅提供 3 条公开问题。挑战题只供评测。
