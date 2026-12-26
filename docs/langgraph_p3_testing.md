# P3 测试指南｜LangChain、DeepSeek 与真实知识库

P3 是独立的命令行和 Python 工作流。它复用 P2 的本地问题分析、查询改写、BGE-M3、PostgreSQL 全文检索和 RRF。DeepSeek 对审核后的片段作充分性判断，流式生成草稿，再检查每句陈述与引用内容是否相符。调用者只拿到校验后的最终结果。原有 WebSocket 和前端尚未切换到此入口。

## 1. 准备 WSL 环境

```bash
cd ~/projects/medicineRAG
source .venv/bin/activate
unset PYTHON_DOTENV_DISABLED
docker ps --filter name=medical-rag-postgres
python -m pip check
```

本机使用已有的虚拟环境、`knowledge_v1` 和 DeepSeek 配置，不需要重新导入数据。真实运行前需确保 PostgreSQL 容器健康，环境或项目配置中已有 `DEEPSEEK_API_KEY`。不要把密钥写进命令、日志或 Git。若容器已存在但停止，可执行 `docker start medical-rag-postgres` 并等待健康检查。

## 2. 免费离线测试

```bash
PYTHON_DOTENV_DISABLED=1 python -m unittest discover -s tests -p 'test_p3_chains.py' -v
```

预期 `Ran 12 tests` 和 `OK`。这组测试执行真实 LangGraph、LangChain 和 Pydantic 解析，模拟数据库结果及模型响应。覆盖准入、改写后原问题保持不变、截断 JSON、伪造摘录、编号错误、多句漏检、冲突、超时、断流和草稿撤回。

## 3. 真实联调，会产生 DeepSeek API 费用

下面的环境变量可以在一个新的 WSL 终端中设置，只影响本次终端会话。测试完成后关闭该终端即可。请勿在这个只读数据库会话里运行摄取或建索引命令。

```bash
export RAG_ENABLED=1 RAG_ALLOW_FREE_TEXT=0
export PGOPTIONS='-c default_transaction_read_only=on'
```

从下表选择一项运行，避免重复计费。默认场景为 `q_gen_001`。所有命令均要求明确传入 `--public-only`。P3 还会在服务端检查审核名单，原 RAG 自由文本配置不会放宽此限制。

| 目标 | 命令 | 本次实测模型调用 |
|---|---|---:|
| 快速验证一题 | `python -u -m rag.agentic.deepseek_demo --public-only` | 3 |
| 使用 BGE-M3 混合检索 | `python -u -m rag.agentic.deepseek_demo --public-only --scenario q_gen_002` | 3 |
| 只测原始 3 题 | `python -u -m rag.agentic.deepseek_demo --public-only --scenario approved` | 9 |
| 重点观察重检 | `python -u -m rag.agentic.deepseek_demo --public-only --scenario retry` | 4 |
| 对照组，禁止重检 | `python -u -m rag.agentic.deepseek_demo --public-only --scenario retry --max-rewrites 0` | 1 |
| 原始 3 题加重检 | `python -u -m rag.agentic.deepseek_demo --public-only --scenario all` | 13 |

表中数字按本次各条路径统计，后续模型输出和调用数可能变化。一次请求最多 2 次评估、1 次生成、1 次支持度校验，三个阶段均关闭 SDK 自动重试。答复包含阶段耗时和最终来源，首个混合检索包含本地模型加载时间。

### 重检场景怎样判断通过

1. 输入仍为已审核的“普通感冒一般会有哪些症状？”。演示程序主动把首轮关键词缩窄为“症状”。这是受控实验，没有篡改数据库或删减真实召回结果。正常模式仍使用完整原题。
2. 首轮真实关键词结果为 `knowledge_002`。主题不符，`grade` 判定缺一项，暂不生成。
3. 本地按缺项改写为“普通感冒 常见表现 症状”，用 BGE-M3 和关键词检索，再做 RRF 融合。二次评估仍用原题。
4. 预期模型阶段为 `grade → grade → generate → verify`，状态为 `answered`，引用 `knowledge_001`。关闭重试后只出现 `grade`，状态为 `no_answer`。
5. 如果知识库或分词规则改变，首轮可能不再缺证据。应先检查第一轮实际返回的文档，不要通过硬编码模型判断来保证重试。

### 两项真实反向测试

```bash
RUN_P3_DEEPSEEK=1 python -m unittest discover -s tests -p 'test_p3_live.py' -v
```

预期 `Ran 2 tests` 和 `OK`，共约 2 次付费调用。未显式设置开关时会跳过。第一项确认检索不足且关闭重试时不会生成。第二项用审核过的普通感冒原文配对真实的高血压文档编号，确认原有编号检查接受该编号，而模型判定内容不支持。测试不会将错误配对作为正式回答展示。

## 4. 本机一次运行记录

| 场景 | 检索轮数 | 总耗时 | 结果 |
|---|---:|---:|---|
| `q_gen_001` | 1 | 2.10 秒 | `answered`，引用 `knowledge_001` |
| `q_gen_002` | 1 | 29.82 秒 | `answered`，引用 `knowledge_002`。其中首次混合检索 27.17 秒 |
| `q_gen_003` | 1 | 2.11 秒 | `answered`，引用 `knowledge_003` |
| `retry` | 2 | 3.34 秒 | 第二轮补齐，引用 `knowledge_001`，此时模型已加载 |

本次使用 `deepseek-flash`。三道审核题都引用了目标文档。题集很小，生成和审查共用同一模型，不能据此判断医学正确率或泛化能力。P2 的两个本地专用问题未获外发授权，P3 不使用它们。

## 5. 代码与排错

- [工作流入口](../rag/agentic/workflow.py) 每个请求隔离状态、关闭外部追踪，只返回校验后的内容。出现 SDK、数据库或解析错误则返回 `error` 和异常类型，避免输出可能携带提示词或密钥的异常原文。
- [两条 LangChain 链](../rag/agentic/chains.py) 使用 `ChatPromptTemplate | RunnableLambda | PydanticOutputParser`。模型按 [DeepSeek JSON 输出说明](https://api-docs.deepseek.com/guides/json_mode/) 返回 JSON。解析前检查响应是否完整，拒绝空内容和截断对象。[结构定义](../rag/agentic/schemas.py) 限制字段和值域。
- [本地验证](../rag/agentic/verification.py) 要求每个问题要点只出现一次，支持性摘录逐字包含在指定来源。生成时只传入支持原问题的片段，每行一句且只引用一份来源。程序将每句与其标注的原文配对，检查所有句子和引用编号，缺项或不受支持时返回 `invalid_citation` 和空引用。正式结果不泄露草稿。
- [真实演示](../rag/agentic/deepseek_demo.py)、[离线测试](../tests/test_p3_chains.py)、[真实反向测试](../tests/test_p3_live.py) 分别用于观察路径、稳定回归和检验模型拒答。若出现 `external_api_blocked`，核对审核名单及确认标志。若为 `error`，检查 HTTP 状态、账户、数据库与模型目录。不要通过关闭校验或放开自由文本重试。
