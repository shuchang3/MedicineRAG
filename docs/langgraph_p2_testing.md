# P2 测试指南｜本地 BGE-M3 与 pgvector 检索闭环

P2 将 [LangGraph 子图](../rag/agentic/graph.py) 接入 `knowledge_v1`。首轮根据问题选择关键词或混合检索。证据不足时，根据缺失要点改写一次，再执行 BGE-M3 向量检索、PostgreSQL 全文检索与 RRF 融合。回答只摘录审核通过且匹配要点的原文，并校验引用编号。

## 1. 一次运行全部场景

在 WSL Ubuntu 终端执行。请使用 `medical-ai` 下的虚拟环境，并保留项目已有的数据库配置。P0 / P1 的 `PYTHON_DOTENV_DISABLED=1` 会阻止读取数据库配置，若此前全局设置过请先取消。

```bash
cd ~/projects/medicineRAG
source .venv/bin/activate
unset PYTHON_DOTENV_DISABLED
docker ps --filter name=medical-rag-postgres
PGOPTIONS='-c default_transaction_read_only=on' RAG_ENABLED=1 python -u -m rag.agentic.local_demo
```

本机核对时，容器 `medical-rag-postgres` 健康，端口为 `127.0.0.1:5433`。若容器存在但已停止，可以用 `docker start medical-rag-postgres` 启动它，等待健康检查通过。上述命令以只读事务访问数据库，无需重新导入或构建索引。没有使用 API 密钥的要求。

首次混合检索会加载约 2.2 GB 的 CPU 权重。一次实测首轮混合检索约 26 秒，同一进程内后续混合检索约 0.45–0.50 秒。独立运行命令会重新加载权重。耗时受机器状态影响，不用作通过条件。

| 场景 | 首轮 → 下一步 | 当前语料下应看到 |
|---|---|---|
| 审核题 001，普通感冒表现 | `keyword` | `answered`，引用 `knowledge_001` |
| 审核题 002，无症状能否排除高血压 | `hybrid` | `answered`，引用 `knowledge_002` |
| 审核题 003，抑郁症核心情绪表现 | `keyword` | `answered`，引用 `knowledge_003` |
| `retry`，伤风通常有什么征象？ | `keyword` 零命中 → 改写 → `hybrid` | `answered`，引用 `knowledge_001` |
| `insufficient`，普通感冒有哪些并发症？ | `keyword` 有相关片段 → 改写 → `hybrid` 仍缺证据 | `no_answer`、`budget_exhausted`，无引用 |

“向量”和“关键词”分别统计融合前两路的候选数，可能包含同一份文档。关键词单路的“向量 0”表示未执行向量搜索。“审核后文档”通过了来源和正文比对，是否足以回答问题还要看“仍缺要点”和最终引用。

## 2. 复现重检与拒答

```bash
# 首轮零命中后立即停止
RAG_ENABLED=1 python -m rag.agentic.local_demo --scenario retry --max-rewrites 0

# 同一问题开启重试，观察第二轮向量、关键词和最终引用
RAG_ENABLED=1 python -u -m rag.agentic.local_demo --scenario retry

# 主题相关但缺少所问信息，重检后仍拒答
RAG_ENABLED=1 python -u -m rag.agentic.local_demo --scenario insufficient

# 仅运行原有已审核题
RAG_ENABLED=1 python -u -m rag.agentic.local_demo --scenario approved
```

`retry` 使用原始问句执行真实检索。首轮没有命中后，规则将“伤风”归一为“普通感冒”，根据缺项得到“普通感冒 常见表现 症状”。实测第二轮向量与关键词各返回 3 条候选，最终只有 `knowledge_001` 作为引用。两轮同时改变了查询和策略。单独试查时，原句直接用混合检索也能找到目标文档，因此这次对照验证的是整个重试路径，无法单独归因于改写。

两个补充问题仅在 [本地 CLI](../rag/agentic/local_demo.py) 内启用，不会改动公开外发白名单、题集或数据库。命令只接受固定场景。若调整语料或分词，零命中等前提可能变化，需要检查测试样例。

## 3. 自动化验收

```bash
# P2 的 7 项单元测试和 3 项真实集成测试
RAG_ENABLED=1 RUN_LOCAL_RAG=1 python -m unittest discover -s tests -p 'test_agentic*.py' -v

# 旧服务和子图的 18 项回归测试
PYTHON_DOTENV_DISABLED=1 python -m unittest discover -s tests -p 'test_knowledge*.py' -v
```

第一组应为 `Ran 10 tests` 和 `OK`。若出现 `skipped=3`，说明没有设置 `RUN_LOCAL_RAG=1`，只执行了离线部分。[真实测试](../tests/test_agentic_live.py) 限制为本机 PostgreSQL，使用只读事务，检查三道审核题的目标引用、两路检索耗时和候选数、无重试对照及证据不足拒答。第二组预期为 `Ran 18 tests` 和 `OK`。

## 4. 排查与边界

- 若缺包，先执行 `which python`、`python -m pip check` 和 `python -m pip install --no-index --dry-run -r requirements.txt`。此次使用已有的 Python 3.12、PyTorch CPU、Transformers 和 FlagEmbedding 环境。
- 若找不到模型，检查 `EMBEDDING_MODEL_PATH`。实测目录为 `~/projects/medical-ai/models/bge-m3`。若三道审核题也都零命中，先核对数据库地址、`knowledge_v1` 和启动时打印的索引版本。
- [检索适配器](../rag/agentic/retrieval.py) 固定公开集合，复用原服务的模型和锁。每轮复制检索耗时和计数。[单元测试](../tests/test_agentic_retrieval.py) 检查共享模型、集合约束、跨文档去重和外发白名单隔离。
- [本地规则](../rag/agentic/policy.py) 仅覆盖当前演示语料的主题和少数提问方式。[缺项改写](../rag/query_rewrite.py) 不需要历史消息。规则命中不能证明医学正确性。P3 再接模型做证据评估和逐句支持度检查。正式 WebSocket、前端与主图仍走原有流程。
