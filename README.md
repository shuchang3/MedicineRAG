# MedicineRAG · 基于 LangGraph 的医学知识问答系统

[**在线体验问答回放 ↗**](https://shuchang3.github.io/MedicineRAG/) · [检索闭环](#检索闭环) · [评测结果](#评测结果) · [FastAPI 接口文档](docs/p10.md) · [本地运行](#本地运行)

**检索到了相关文档，证据就足够回答问题吗？** MedicineRAG 用 LangGraph 逐项检查问题所需的证据。缺少要点时，系统保留已有证据，针对缺项改写并重检一次。只有通过引用校验的回答才会展示给用户。

项目源自团队课程实践。这个独立仓库聚焦我负责的 **RAG 检索与评测、LangGraph Agent 编排和 FastAPI 后端**。在 72 道本地评测题中，扩展后的闭环通过 65 道，重检找回了 6 道题首轮漏掉的目标文档。

**本地实时问答** · 首轮证据充分时，用户可以点击回答中的 `S1`，对照原文并查看来源。右侧时间线显示检索轮次、证据判断和引用校验结果。

![本地实时问答中，三个陈述都指向 S1，展开后可查看 WHO 来源摘要和引用校验状态](docs/images/local-citations.png)

## 检索闭环

[Agent 主图](agent/graph/builder.py) 负责输入检查和路由。[知识子图](rag/agentic/graph.py) 为每次请求独立维护检索轮次、已覆盖要点、缺失要点和引用映射。每个分支都有明确的停止条件。

```mermaid
flowchart TD
    A[分析问题并拆分要点] --> B[选择关键词或混合检索]
    B --> C{证据能否覆盖各要点}
    C -->|首次缺证| D[保留已有证据并改写查询]
    D -->|最多一次| B
    C -->|证据冲突或仍有缺项| E[拒答]
    C -->|充分| F[生成带引用的回答]
    F --> G{引用与逐句支持度校验}
    G -->|通过| H[发布回答和原文]
    G -->|失败| I[拦截回答]
```

**缺证回放** · 在[在线工作台](https://shuchang3.github.io/MedicineRAG/)选择「切换案例」中的「移除目标证据」。下图中，首轮关键词检索命中 1 篇，改写后混合检索命中 2 篇。两轮都无法支持所问要点，流程在生成前结束。

![移除目标证据的实验回放，时间线显示证据不足、查询改写、重新检索、再次判断和停止生成](docs/images/replay-abstention.png)

Vue 3 工作台通过 GitHub Actions 部署到 GitHub Pages，提供 7 条 DeepSeek 实验回放、21 篇公开摘要和评测对比。回放来自 3 道审核过的公开问题，支持跳转节点、变速和查看引用。实时提问需要启动本地服务。

## 关键实现

| 工程问题 | 实现与源码 |
| --- | --- |
| 怎样同时匹配医学术语和口语表达？ | [入库](rag/ingestion.py)时按 384 个 token 切分，相邻片段重叠 64 个 token。用本地 BGE-M3 生成 1024 维向量，存入 pgvector。[混合检索](rag/advanced_retriever.py)用 RRF 融合向量排名和 Jieba 分词后的 PostgreSQL 全文检索排名。 |
| 如何判断引用真的支持结论？ | [LangChain 链](rag/agentic/chains.py)用提示模板和 Pydantic 解析器约束 DeepSeek 输出。生成前按要点评估证据，生成后逐句检查支持度，并在[本地校验](rag/agentic/verification.py)引用编号和原文片段。 |
| 怎样实时展示进度，同时避免发布未核验的内容？ | [FastAPI 接口](api/server.py)用 Pydantic 定义请求与响应。REST 返回最终结果，[SSE 和 WebSocket](api/transports.py)先发送阶段事件，校验完成后再发送答案或拒答状态。 |
| 多个请求同时到达时如何控制资源？ | [推理运行时](api/runtime.py)管理模型预热与释放，三种接口共享线程池，默认每进程最多并发执行 2 个推理任务。超时或断连后，底层任务结束才释放名额。[结构化日志](api/observability.py)记录请求 ID、耗时和错误类型，省略问题正文与证据。 |

## 评测结果

### 哪些环节值得保留？

[消融实验](docs/langgraph_p5_evaluation.md)分别对照动态路由、查询改写和生成前证据判断。前两项使用 30 道本地题，最后一项使用 3 道移除目标证据的 DeepSeek 实验题。

| 对照条件 | 结果 | 解读 |
| --- | --- | --- |
| 固定混合检索 → 动态选择策略 | 平均检索耗时 **395 → 271 ms**，均通过 24/30 题 | 耗时降低 31.4%，首轮漏掉的 4 道同义题靠重检找回 |
| 原句重检 → 缺项改写后重检 | 可答题首位命中 **20/23 → 23/23**，均通过 24/30 题 | 改写改善了排序，最终通过数持平 |
| 仅生成后校验 → 增加生成前判断 | 生成调用 **3 → 0 次**，两组均正确拒答 3/3 | 拦截提前到生成前，总模型调用仍为 3 次 |

在[原 RAG 与完整闭环的 DeepSeek 对照](docs/p5/live/summary.csv)中，两组在 3 道正常问答题上都引用了正确文档。闭环平均检索快了 234 ms，端到端平均多用 750 ms，参考要点覆盖从 10/10 降至 8/10。这个小样本尚不能证明回答质量提升。

### 重排的收益能否抵消延迟？

在同一批 21 篇公开摘要、72 道题上，使用本地 CPU、BGE-M3、pgvector 和规则判定完成 216 次运行，未调用外部模型。检索指标只统计 58 道可答题。任务通过要求可答题的引用文档集合与标注完全一致，缺证题正确拒答。

| 本地方案 | 任务通过 | 缺证正确拒答 | Hit@1 | MRR@5 | 平均总耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原闭环规则（P5） | 31/72 | 14/14 | 82.8% | 0.899 | 513 ms |
| 扩展主题与多要点取证（P6） | **65/72** | 12/14 | 82.8% | 0.904 | 559 ms |
| P6 + BGE-Reranker-v2-M3 | **65/72** | 12/14 | **96.6%** | **0.983** | 3652 ms |

**重排默认关闭。** 它将首位命中率提高了 13.8 个百分点，平均每题多用 3.09 秒，没有改变任何一道题的通过状态。P5 到 P6 同时调整了主题识别、路由、证据判断、改写与摘录，不能把全部收益归因于单个模块。

**当前限制** · P6 在 12 道未参与调规则的挑战题中只通过 5 道。部分口语表达即使召回了正确文档，也会因要点匹配失败而被拒答。上述指标衡量检索、引用和回答决策，不能代表临床准确率。

[完整评测报告](docs/langgraph_p6_evaluation.md) · [分组统计 CSV](docs/p6/local/summary.csv) · [逐题对照 CSV](docs/p6/local/pairs.csv) · [评测复现步骤](docs/langgraph_p6_testing.md)

## 本地运行

只想看案例可以直接打开[在线演示](https://shuchang3.github.io/MedicineRAG/)。要验证真实检索，可先运行本地扩展库模式，无需 DeepSeek 密钥。模型权重需自行准备。

<details>
<summary><strong>1. 安装后端并运行离线测试</strong></summary>

在 Linux 或 WSL 的项目根目录运行，使用 Python 3.12 和 CPU 版 PyTorch。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
python -m pip install -r requirements.txt
python -m pip check
make test
```

首次安装时创建私有配置。已有 .env 时保留原文件。

```bash
test -e .env || install -m 600 .env.example .env
```

在 `.env` 中配置数据库连接、`POSTGRES_PASSWORD` 和本地 BGE-M3 目录 `EMBEDDING_MODEL_PATH`。仅做重排实验时需要 `RERANKER_MODEL_PATH`。配置字段见 [.env.example](.env.example)。

</details>

<details>
<summary><strong>2. 准备 pgvector 并启动 FastAPI</strong></summary>

已有 `knowledge_v1` 和 `knowledge_p6_local` 两个集合可跳过建库和导入。新环境先确认配置端口空闲，再启动数据库并导入公开语料。Compose 会在首次创建数据卷时执行[初始化脚本](deploy/init.sql)。

```bash
docker compose up -d --wait db
.venv/bin/python -m rag.ingestion --input evals/datasets/knowledge_corpus.jsonl --collection knowledge_v1
.venv/bin/python -m rag.ingestion --input evals/datasets/p6_corpus.jsonl --collection knowledge_p6_local
```

验证扩展库的 REST 与 SSE 接口，然后启动本地服务。

```bash
make api-local
RAG_P6_LOCAL=1 make serve
```

打开 [Swagger UI](http://127.0.0.1:8765/docs) 或在另一个终端观察阶段事件和最终结果。

```bash
curl -N http://127.0.0.1:8765/api/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"question":"普通感冒一般会有哪些症状？","public_only":true}'
```

本地模式对 21 篇摘要做规则取证和原文摘录。要测试 DeepSeek，在后端配置 `DEEPSEEK_API_KEY`，停止当前服务后执行 `RAG_P6_LOCAL=0 make serve`。该模式限已审核的公开问题，要求 `public_only: true`，模型调用可能产生费用。服务仅供本机使用。

</details>

<details>
<summary><strong>3. 打开 Vue 工作台并联调</strong></summary>

在另一个终端从仓库根目录运行。推荐 Node.js 22，在 WSL 中请使用 Linux 版 Node.js 和 npm。

```bash
cd frontend
npm ci
npm run dev
```

访问[本机工作台](http://127.0.0.1:5173/)，在右上角选择「本地实时」。前端不需要密钥。详见[工作台说明](frontend/README.md)。

</details>

| 根目录命令 | 验证范围 |
| --- | --- |
| `make test` / `make api-test` | 离线回归 / 接口契约、并发、超时和断连 |
| `make local` / `make api-local` | 基础库真实检索 / 扩展库本地 API 集成 |
| `make live` | 通过 WebSocket 测试 DeepSeek 闭环，**会产生外部调用费用** |
| `make audit` | [提交前检查](docs/p83.md)，扫描敏感信息与未审核文件 |

> 本项目仅用于公开医学知识检索与工程研究。请勿提交个人病历或隐私信息，问答结果不能替代专业诊疗。
