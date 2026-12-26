> 历史设计记录。P8.3 已移除课程业务路由，当前架构、测试与启动命令见 [独立项目说明](../README.md)。

# medicineRAG｜基于 LangGraph 的智能检索开发方案

**评审稿 · 2026-12-24**　范围为公开医学知识问答。本文基于本地源码和交接文档，尚未实施或运行新流程。下文的轮数、开关和验收目标都是建议值。

## 1. 推荐方案

在现有 LangGraph 主图的 `knowledge` 节点内调用一个独立的检索子图。主图继续判断用户要查知识、找病例还是做统计。子图负责判断**这次检索得到的材料能否回答原问题，缺什么，下一次怎样找，何时停止**。

建议第一版允许 **1 次初检 + 最多 1 次改写重检 + 最多 1 次答案生成**。每次检索后都审核证据。证据不足就停止生成，引用失效就撤回草稿。保留单次 RAG 作为对照和回滚路径。

| 需要实践的能力 | 在本项目里的具体实现 | 评审时能看到什么 |
|---|---|---|
| LangChain | 用提示模板、模型适配器和 Pydantic 解析器组成证据评估链、引用支持度检查链 | 可替换模型，能单测正常、空值、格式错误和伪造引用 |
| LangGraph | 用独立状态、条件边和回边实现检索子图，向主图返回现有工具结果 | 同一张图能走首轮成功、重检成功、证据不足三条路径 |
| Agent 闭环 | 根据证据缺口改变查询和检索策略，观察新证据，再决定生成或退出 | 一条可复放的执行轨迹，能说明重试原因、带来的变化和代价 |

**第一轮里程碑**是用模拟检索器与模型跑通上述三条路径，验证调用次数和最终引用。此时无需启动 PostgreSQL、下载模型或调用外部 API。再接入真实检索和 DeepSeek，最后通过现有演示页验收。

## 2. 仓库现状与接入点

首次核对发现，交接文档所说的 M5 已有部分实现。以下按当前工作区规划，源码存在与运行通过分开记录。

| 已核对的位置 | 对设计的影响 |
|---|---|
| `../medical-ai/models/` 和 `../medical-ai/.venv/` | 实际目录名为 `medical-ai`，可见 BGE-M3、BGE reranker 模型目录，以及 Python 3.12 环境中的 `langgraph 1.3.3`、`langchain-core 1.9.4` 包元数据。先验证导入和依赖兼容性，根目录 `requirements.txt` 尚未列出这两个包。 |
| [主图](../agent/graph/builder.py) 与 [路由](../agent/graph/router.py) | 已有 `guard → router → knowledge / cases / stats / unsupported → format`。路由可能在知识节点之前调用外部模型，外发检查必须覆盖这一处。 |
| [知识工具](../agent/tools/rag_tools.py) 与 [RAG 服务](../rag/service.py) | 工具消费 `RAGService.stream()`，只保留终态。现有服务单次检索，构建出任意非空证据就进入生成。子图需要分别调用检索、组装、生成、校验，避免每轮重复生成。 |
| [检索器](../rag/advanced_retriever.py) 与 [证据构建器](../rag/context.py) | 检索器默认集合为 `cases_v1`，方法在构造时决定。公开知识分支须显式固定 `knowledge_v1`。现有构建器已审核来源及正文、去重、分配编号和限制字符数。 |
| [改写服务](../rag/query_rewrite.py) | 当前实现缺少历史消息时直接返回原句。单轮检索失败要增加基于证据缺口的改写方法，不能靠伪造聊天历史触发。 |
| [Agent 服务](../agent/service.py)、[演示入口](../rag/demo_web.py)、[演示页](../rag/demo.html) | `AGENT_ENABLED` 选择服务。Agent 当前用 `invoke()`，只发初始进度和终态。演示页已支持进度、字符计数和最终引用。先接 `/ws/rag`，主系统聊天和登录流程本期保持原样。 |

## 3. 子图如何运行

主图的 `knowledge_node` 继续调用 `RAGTools.search_knowledge()`。工具根据服务端开关选择传统服务或新子图，负责在父子状态之间转换。子图只接收原问题、公开确认标志和请求级依赖，不接收病例、SQL 结果或历史对话。

```mermaid
flowchart TD
    A["知识请求准入"] -->|允许| B["① 分析原问题"]
    A -->|拒绝| X["返回拦截结果"]
    B --> C["② 选择检索策略"]
    C --> D["③ 检索并审核候选片段"]
    D --> E{"④ 证据能回答原问题吗？"}
    E -->|充分| G["⑥ 按原问题生成答案"]
    E -->|缺少证据且还有预算| F["⑤ 围绕缺口改写查询"]
    F -->|新查询通过检查| C
    F -->|重复或偏离原意| N["no_answer"]
    E -->|不足且预算耗尽| N
    G --> H{"⑦ 输出安全、引用和支持度校验"}
    H -->|通过| Y["answered + 实际引用"]
    H -->|未通过| Z["撤回草稿并返回失败状态"]
    X --> T["ToolResult → 主图 format"]
    N --> T
    Y --> T
    Z --> T
```

### 3.1 准入与问题分析

1. 在主图调用 `AgentLLM.select_tool()` **之前**检查外发资格。新模式下，已审核公开知识题可直接本地路由到 `search_knowledge`。病例和统计仍走原有本地分支和权限逻辑。未获准的输入不得发给路由模型。
2. 抽出可复用的知识准入检查，直接调用子图时也执行。检查类型、长度、`RAG_ENABLED`、`SafetyGuard`、`public_only is True` 和服务端公开题白名单。首版要求 `category=knowledge` 且 `external_api_allowed=true`，两个自由文本开关均关闭。未勾选公开确认的白名单题返回 `external_api_blocked`，外部调用为零。
3. `analyze` 先用本地词表和规则提取主题、提问类型、否定或比较关系以及必须回答的子问题。例如“如果身体没有不舒服，是不是就说明没有高血压？”要保留“无不适能否排除”这一关系。禁止从题集的 `answer_points` 或 `relevant_doc_ids` 读取答案线索。

### 3.2 策略选择与知识检索

| 输入特征或反馈 | 首版动作 | 设计理由 |
|---|---|---|
| 单一明确术语，询问定义或常见表现 | `keyword` | 尝试低成本精确匹配，作为可评测的路由假设 |
| 口语、否定、多个子问题或分类不确定 | `hybrid` | 保留现有向量与关键词双路召回、RRF 融合 |
| 首轮没有合格片段，或只覆盖部分问题 | 改写后用 `hybrid` | 扩展同义表达或聚焦缺失关系，避免重复执行相同请求 |
| 候选较多且相关性难以区分 | 后续实验可开启 `rerank`，先重排前 5 条 | 当前只有 3 篇公开文档，先测收益和 CPU 耗时，再决定默认值 |

按策略缓存独立的 `AdvancedRetriever`，共用已有本地嵌入模型与检索锁。禁止在共享实例上临时修改 `method` 或 `collection`。在锁内执行搜索并复制 `last_trace`，按轮累计检索耗时。首版沿用 `dense_top_k=30`、`keyword_top_k=30`、`rrf_k=60`、`use_ann=False` 和每轮最多 5 条结果。

每轮先用 `ContextBuilder` 审核候选，只有审核通过的片段可进入评估链。跨轮按 `(doc_id, chunk_id)` 去重，优先保留上轮已支持子问题的片段，再补入新候选。重新组装时保留来源字段，按最终序列化 **3000 字符、最多 5 条**裁剪。对裁剪后的证据重新判断充分性。各轮的临时编号不得跨轮沿用，生成前冻结最终引用表。

### 3.3 证据充分性与改写

**判断依据是原问题的每个必要部分是否有材料支持。** 检索分数用于排序。不同策略分数的量纲不同，直接设一个统一阈值容易把相关但答非所问的材料判成充分。

评估分两步。空证据由本地直接判为不足。非空证据送入 LangChain 评估链，要求按子问题返回支持片段和原文摘录。以下是模拟的首轮结果。

```json
{
  "items": [
    {"aspect_id": "a1", "verdict": "missing", "supports": []}
  ],
  "missing_focus": "无明显症状与排除高血压之间的关系"
}
```

- `verdict` 限定为 `supported / missing / conflict`。支持项必须给出 `citation_id` 和原文 `quote`。本地核对子问题集合、编号和非空摘录是否逐字存在于对应片段。只有全部必要项获支持才允许生成。模型不能直接指定图的下一条边。
- 缺项且还有预算时，由 `rewrite_for_gap(original_question, analysis, missing_aspects)` 用本地同义词和问法模板生成一条检索式。保留主题、否定、限定条件，不引入新病种、数字或结论。改写只用于本地检索，下一轮评估与最终生成始终使用原问题。
- 重复查询、改写偏题、存在未解决的冲突、预算耗尽均停止并返回 `no_answer`。第二轮证据集合与首轮完全相同且支持情况未变时，可复用不足结论。模型超时、格式解析失败、数据库错误返回技术错误，单独统计，避免污染拒答指标。

### 3.4 生成与引用校验

沿用 [RAGGenerator.stream](../rag/generation.py) 的提示词和流式接口。只传原问题及冻结的审核证据，草稿留在请求内存中。生成完成后依次执行两层检查。

1. **格式和安全**。复用 `RAGService.finalize()`，检查安全输出、主动拒答、引用编号是否存在、各段是否有引用。保留 `output_blocked`、`no_answer`、`invalid_citation` 等现有状态。
2. **内容支持度**。将生成文本按句编号，把每句实质性陈述与它引用的证据配对，一次提交全部配对。要求逐句返回句子编号、判定、引用编号和原文摘录。本地校验句子覆盖率、编号归属和摘录，任何无依据、矛盾或缺引的陈述均返回 `invalid_citation`、安全提示和空引用。检查服务异常时不发布草稿。

生成提示同步要求每个事实句就近标引，减少段落末尾引用的歧义。免责声明在检查完成后由现有 `ResponseFormatter` 统一处理，页面只显示一次。支持度模型仍可能误判，最终评测需有人审样本。

## 4. 状态、链与事件契约

### 子图状态

建议在 `rag/agentic/state.py` 定义 `KnowledgeState(TypedDict)`。每次调用从空状态开始，客户端不能传入轮数、集合、审核结论或引用表。

| 字段 | 更新规则 |
|---|---|
| `original_question, public_only` | 初始化后只读。授权及最终回答始终绑定原问题 |
| `analysis, required_aspects` | 问题分析写入一次，各子问题有稳定 ID |
| `query, strategy, attempts, seen_queries` | 首轮查询等于原问题。每次执行检索计数加一，记录规范化查询，硬上限 2 |
| `evidence, assessment, missing_aspects` | 每轮覆盖，显式合并已审核证据，禁止自动累加过时编号 |
| `draft, status, answer, citations` | 草稿只在子图内使用，校验成功后才写入正式回答和引用 |
| `rounds, retrieval_seconds, stop_reason` | 记录轮次、策略、候选数、有效数、缺项数、耗时、退出原因。外层 `trace` 仅追加简短节点名 |

业务轮数由条件边控制。主服务目前设置 `recursion_limit=12`，CLI 另读 `AGENT_MAX_STEPS`。实现时验证最长子图路径和父图调用，子图建议先设 24 步作为异常兜底。同步约束外部调用超时及 SDK 重试。两轮都需评估时，目标上限为 2 次评估、1 次生成、1 次引用支持度检查，单独统计真实 HTTP 尝试次数。

### LangChain 组合方式

用 `langchain_core` 构建两个可独立测试的 Runnable。复用现有 OpenAI 兼容客户端配置，增加接收提示消息、返回 JSON 文本的非流式适配器。现有 `AgentLLM.select_tool()` 只返回工具名，保持其职责。以下为拟议接口。

```python
grade_chain = grade_prompt | RunnableLambda(call_json) | PydanticOutputParser(
    pydantic_object=EvidenceAssessment
)
verify_chain = verify_prompt | RunnableLambda(call_json) | PydanticOutputParser(
    pydantic_object=CitationAssessment
)
```

使用 `ChatPromptTemplate` 注入结构要求，将证据标为待分析数据。Pydantic 限制枚举、字段和长度，业务校验再检查摘录与来源。测试可替换 `call_json`，复放固定输出。答案生成继续走流式生成器，避免解析器缓存整个答案后才发进度。

### 前端与工具接口

- 主图仍接收 `ToolResult(tool_name="search_knowledge", ...)`。业务拒答用 `ok=True` 并保留具体 `data.status`，技术故障用 `ok=False`。保留 `answer / citations / disclaimer / retrieved_doc_ids / retrieval_seconds / total_seconds`，评测另存每轮候选与最终入选文档 ID。
- 新模式下 `AgentService` 用主图 `stream` 消费 `custom` 和 `values`。知识节点通过 `get_stream_writer()` 将请求级进度回调传给子图。只转发允许的进度字段，从父图最后的格式化状态组装唯一终态。禁止向浏览器发送整份图状态、模型推理过程和未审核片段。
- `/ws/rag` 请求格式不变。页面依次显示“正在分析问题”“第 1 次检索”“证据不足，正在调整查询”“第 2 次检索”“正在核对引用”。新模式在生成阶段只发送已生成字符数，校验通过后用 `done` 展示正文和来源。原 RAG 的 `delta` 处理继续保留。错误或断开时清空占位内容，释放资源。
- 先保留现有串行保护并测量排队耗时。避免持有全局模型锁等待 WebSocket 写入。默认关闭外部追踪与持久化检查点，日志只记录请求标识、状态和数值指标。

## 5. 一条可以复放的闭环

使用现有已审核题 `q_gen_002`。测试时人为控制首轮召回，让第二轮有机会补齐证据。下表为**预期轨迹**，实际召回顺序需要另测。

| 步骤 | 输入或观察 | 决策 |
|---|---|---|
| 原问题 | 如果身体没有不舒服，是不是就说明没有高血压？ | 识别否定关系，选择 `hybrid` |
| 第 1 轮 | 模拟只返回 `knowledge_001` 与 `knowledge_003` | 两条均无法回答该关系，判为 `missing`，生成调用数为 0 |
| 改写 | “无明显症状能否排除高血压” | 保留问句、不预设答案，重新检索 |
| 第 2 轮 | 模拟返回 `knowledge_002`，摘录与文档一致 | 判为充分，冻结引用表，仅调用一次生成 |
| 校验 | 检查引用是否指向 `knowledge_002` 并支持该句 | 通过则 `answered`。若第二轮仍无关则 `no_answer`，全程不生成 |

## 6. 开发顺序与文件清单

以下路径相对 `medicineRAG/`。每阶段独立验收，前两阶段可以先在离线环境完成。

| 阶段 | 新增或修改 | 交付与通过条件 |
|---|---|---|
| P0　固定基线 | 新增 `tests/test_knowledge_contract.py`、独立依赖清单 `requirements.txt` | 核对 WSL 依赖，固化旧服务终态、引用映射及外发限制。保留现有根依赖文件 |
| P1　跑通图 | 新增 `rag/agentic/{__init__,state,graph,nodes}.py`、`tests/test_knowledge_graph.py` | 注入模拟检索器、评估器和生成器。验证首轮成功、重试成功、耗尽拒答与重复提前停止 |
| P2　接真实检索 | 新增 `rag/agentic/{policy,retrieval}.py`，修改 `rag/query_rewrite.py`、`rag/service.py` | 抽出准入和共享组件，接通本地 pgvector，验证集合、来源、跨轮去重及预算。旧服务回归通过 |
| P3　接模型与校验 | 新增 `rag/agentic/{schemas,chains,verification}.py`，调整 `rag/generation.py` | 先验证模拟 JSON 和错引用例，再用获准公开题联调。单独记录模型调用次数与失败原因 |
| P4　主图与演示页 | 修改 `agent/graph/router.py`、`agent/tools/rag_tools.py`、`agent/service.py`、`rag/config.py`、`rag/demo.html`，按需调整 `agent/graph/builder.py` | 开关切换成功，进度实时可见，只有一个终态，病例与统计路径回归通过 |
| P5　对照评测 | 新增 `evals/run_agentic_rag.py`、`tests/test_knowledge_stream.py`，更新 `docs/agent_graph.md` | 输出逐题差异、失败样例、延迟和成本报告，决定是否默认开启 |

## 7. 如何证明闭环有用

当前 `knowledge_corpus.jsonl` 与 `generation_questions.jsonl` 各只有 3 条有效记录，默认 `top_k=5` 足以覆盖整个语料库。三道题适合做兼容性回归。检索到标准文档、引用了标准文档、每个结论都有依据是三个独立指标。

### 必须通过的自动化用例

| 用例 | 必须观察到的结果 |
|---|---|
| 首轮充分 / 首轮不足后补齐 | 检索分别为 1 / 2 次，改写为 0 / 1 次，生成均为 1 次 |
| 连续不足 / 同义改写后查询完全重复 | 分别在第 2 / 1 次检索后停止，生成 0 次，引用为空 |
| 未确认公开、未审核题、模拟隐私输入 | 包括外部路由在内，所有外部模型调用均为 0 |
| 混入病例、伪造来源、正文不一致 | 相关片段无法进入任何模型请求。用模拟客户端捕获请求体断言 |
| 引用越界、段落漏引、编号存在但内容无关 | 正式回答中不出现草稿，返回 `invalid_citation` 且引用为空 |
| 第二轮编号变化、预算裁掉关键证据 | 只认最终引用表。缺少必要证据时不得生成 |
| 模型超时、非法 JSON、断流、两请求交错 | 不误报成功，不串用证据和进度。连接存活时每请求只有一个 `done` 或 `error` |

### 真实检索对照

建议先扩充到至少 20 篇经审核的公开资料和 30 道问题，覆盖直接提问、口语同义、否定关系、多要点、库外问题各 6 道。加入同主题干扰文档。每类 4 道开发、2 道留测，近义改写按组划分。新题须单独审核后才可外发。病例题集只用于本地回归。

| 组别 | 设置 | 目的 |
|---|---|---|
| A | 现有单次 `hybrid` RAG | 当前体验和耗时基线 |
| B | 新图，固定 `hybrid`，开启证据与引用检查，禁用重试 | 量化检查带来的拒答和成本 |
| C | B + 一次改写重检 | 与 B 比较，单独观察重检收益 |
| D | C + 动态策略选择 | 与 C 比较，判断策略选择能否节约耗时或改善命中 |

固定语料、题集指纹、索引、生成模型与参数。各组直接从知识服务入口运行，另测主图端到端开销。现有 `evals/run_rag_generation.py` 直接实例化 `RAGService`，仅切换 Web 开关无法覆盖新图。

- **检索**记录首轮与最终证据召回、首个相关文档排名、触发重试数。在首轮证据不足且实际重检的可答题中，统计重检后经人工确认回答正确的比例，作为重检补救率。分母为零时记为不适用。
- **回答**分别记录人工核对的要点覆盖、引用支持率、库外题正确拒答率、可答题误拒率。逐题对比 B 与 C，列出救回和退化样本，避免只看已回答题。
- **代价**记录冷启动、热请求、首次进度、首次生成、最终回答耗时及模型请求数。给出样本数、P50、P95 和原始分子分母，小样本只作趋势参考。

**启用条件**为自动化用例全部通过，且真实留测中能找到重检补齐证据的实例，没有新增无依据的正式回答。若收益不明显，保留实验开关，优先扩大语料和复查失败样本。

## 8. 开关、回滚与参考

| 服务端配置 | 预期行为 |
|---|---|
| `RAG_ENABLED=1`、`AGENT_ENABLED=0` | 原独立 RAG，作为对照 |
| `RAG_ENABLED=1`、`AGENT_ENABLED=1`、新增 `RAG_AGENTIC_ENABLED=0` | 保留原主图及单次知识工具，新开关建议默认关闭 |
| 三个开关都为 `1` | 仅知识分支启用新图，新增 `RAG_MAX_REWRITES=1`，设为 0 可禁用重试 |

演示时保持 `AGENT_ALLOW_FREE_TEXT=0`、`RAG_ALLOW_FREE_TEXT=0`。出现回归就关闭 `RAG_AGENTIC_ENABLED` 并重启演示服务。无须改数据库表、重建索引或启动第二套向量库。运行中评估失败应安全结束该请求，禁止自动切到旧链路绕过检查。

实现时参照 LangGraph 的[子图与状态转换](https://docs.langchain.com/oss/python/langgraph/use-subgraphs)、[条件边与状态更新](https://docs.langchain.com/oss/python/langgraph/graph-api)、[流式事件](https://docs.langchain.com/oss/python/langgraph/streaming)，以及 LangChain 的 [RunnableSequence](https://reference.langchain.com/python/langchain-core/runnables/base/RunnableSequence) 和 [PydanticOutputParser](https://reference.langchain.com/python/langchain-core/output_parsers/pydantic/PydanticOutputParser)。具体调用签名以 WSL 环境的导入和离线测试结果为准。
