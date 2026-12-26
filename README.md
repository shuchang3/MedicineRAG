# MedicineRAG

一个面向公开医学知识的检索问答与评测项目。LangGraph 主图负责输入检查、本地路由和结果发布。知识子图按证据覆盖情况决定是否补检，并在输出前校验引用。该项目用于工程演示和检索研究，不提供个体诊疗服务。

[问答工作台](frontend/README.md) · [FastAPI 接口与测试](docs/p10.md) · [P5 消融实验](docs/langgraph_p5_evaluation.md) · [P6 重排对照](docs/langgraph_p6_evaluation.md) · [发布检查](docs/p83.md)

## 工作流

```mermaid
flowchart LR
    A[公开问题] --> B{输入检查与路由}
    B -->|未获准| Z[本地回复]
    B -->|审核通过| C[分析问题和选择策略]
    C --> D[关键词或混合检索]
    D --> E{证据是否充分}
    E -->|首次缺证| F[按缺项改写]
    F --> D
    E -->|冲突或用完预算| G[拒答]
    E -->|充分| H[生成带引用的回答]
    H --> I{引用与逐句支持度校验}
    I -->|通过| J[发布答案与引用]
    I -->|失败| G
```

- **检索** — 本机 BGE-M3 生成 1024 维向量，pgvector 做相似度检索，Jieba 配合 PostgreSQL 全文检索，RRF 融合排序。可在本地评测中使用 BGE-Reranker-v2-M3。
- **决策** — LangGraph 维护检索轮次、已支持要点与引用映射。最多改写一次。改写由本地规则完成，云端评估和生成使用审核原题。
- **模型** — LangChain Core 组织提示词和结构化输出解析。DeepSeek 负责证据评估、生成与逐句核验。模型返回的引用、原文片段还需通过本地检查。
- **服务** — FastAPI 和 Pydantic 统一处理 REST、SSE 和 WebSocket。每次请求独立维护状态。同步图在线程池执行，共享检索器单独加锁，等待模型响应期间可并发处理其他请求。先推送阶段事件，校验完成后再发布回答。

## 快速启动

在项目根目录运行。推荐 Linux 或 WSL、Python 3.12、CPU 版 PyTorch。模型权重不随仓库分发。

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

在 .env 填入已有数据库连接参数和本地模型路径。只使用本地扩展库时，设置 `RAG_P6_LOCAL=1`，可以不配置 DeepSeek 密钥。外部模式只允许经过审核的问题，并要求请求明确设置 `public_only: true`。密钥仅由 Python 服务读取。

### 已有数据库

确认 pgvector 服务在运行，已导入 `knowledge_v1`。扩展库模式还需 `knowledge_p6_local`。已有数据无需重新建库或导入。

```bash
make local
make serve
```

服务监听 `127.0.0.1:8765`。打开 [Swagger UI](http://127.0.0.1:8765/docs)、[健康检查](http://127.0.0.1:8765/api/health) 或 [简易调试页](http://127.0.0.1:8765/)。在另一个终端进入 frontend 执行 `npm ci` 和 `npm run dev`，访问 [本地工作台](http://127.0.0.1:5173/)，选择「本地实时」。GitHub Pages 只提供归档回放。

仅使用本机扩展库可执行 `RAG_P6_LOCAL=1 make serve`。运行 `make api-test` 检查协议和并发，`make api-local` 验证真实本地 REST 与 SSE。`make live` 会通过 WebSocket 发起一次付费的 DeepSeek 闭环测试。详见 [P10 接口文档](docs/p10.md)。

### 从空数据库启动

只在没有现有实例占用配置端口时执行。Compose 仅启动本机数据库。初次创建的数据卷会执行 [初始化脚本](deploy/init.sql)。新环境需要先把模型权重下载到配置目录。

```bash
docker compose up -d --wait db
.venv/bin/python -m rag.ingestion --input evals/datasets/knowledge_corpus.jsonl --collection knowledge_v1
.venv/bin/python -m rag.ingestion --input evals/datasets/p6_corpus.jsonl --collection knowledge_p6_local
make local
```

### 实验结果与限制

在归档的 72 道本地题上，P6 和增加重排的 P6R 都通过 65 题，其中挑战题通过 5/12。重排将可答题 Hit@1 从 82.8% 提升至 96.6%，平均总耗时从 559 ms 增至 3652 ms。该对照未调用云端大模型。真实 DeepSeek 回放只使用另行审核的 3 道公开题。这些数据不能代表开放式医学问答能力。

## 目录

| 目录 | 用途 |
|---|---|
| `agent/` | 主图、路由、工具和服务接口 |
| `rag/` | 入库、检索、上下文构建、生成和校验 |
| `rag/agentic/` | LangGraph 知识子图、LangChain、评估策略 |
| `api/` | 本地 HTTP 与 WebSocket 入口 |
| `frontend/` | Vue 工作台及静态回放 |
| `evals/`、`docs/` | 评测数据、运行器和实验归档 |
| `scripts/`、`tests/` | 分层测试和提交前检查 |

本项目从课程协作项目的知识检索模块独立整理。当前仓库不依赖课程项目的数据库、业务接口或前端。
