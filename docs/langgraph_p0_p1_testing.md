# P0 / P1 离线测试指南

本阶段使用真实 LangGraph 运行检索子图，输入、审核名单、检索、评估、改写和生成均由内存中的固定样例提供。可以验证路由、重试、引用编号和停止条件。检索效果、医学结论支持度和真实模型性能留待后续评测。现有 WebSocket 和主图尚未接入新子图。

## 在 WSL 中运行

在 Ubuntu 终端执行以下命令。已核对本机使用的是相邻目录 `medical-ai` 下的虚拟环境。无需配置密钥、启动 Docker 或下载权重。

```bash
cd ~/projects/medicineRAG
source .venv/bin/activate
PYTHON_DOTENV_DISABLED=1 python -m rag.agentic.demo
PYTHON_DOTENV_DISABLED=1 python -m unittest discover -s tests -p 'test_knowledge*.py' -v
```

`PYTHON_DOTENV_DISABLED=1` 仅作用于本次命令，避免加载项目的 `.env`。演示和子图测试通过 `tracing_context(enabled=False)` 关闭追踪。看到 Jieba 词典加载日志属于原服务导入过程。

## 用同一个问题比较两条路径

```bash
PYTHON_DOTENV_DISABLED=1 python -m rag.agentic.demo --scenario retry --max-rewrites 0
PYTHON_DOTENV_DISABLED=1 python -m rag.agentic.demo --scenario retry
```

模拟题为“如果身体没有不舒服，是不是就说明没有高血压？”。首轮只获得一段无关内容。关闭改写时返回 `no_answer`。默认允许一次改写，使用“无明显症状能否排除高血压？”重检，命中模拟文档 `knowledge_002`，最终引用为 `[S1]`。评估和生成接收的仍是原问题。

默认演示全部五个场景。用 `--scenario` 指定表中任一名称可以单独观察。

| 场景 | 检索 / 改写 / 生成次数 | 预期结果 |
|---|---|---|
| `first` | 1 / 0 / 1 | `answered`，第二条证据 `[S2]` 映射到 `knowledge_002` |
| `retry` | 2 / 1 / 1 | `answered`，重检后最终编号为 `[S1]` |
| `exhausted` | 2 / 1 / 0 | `no_answer`，停止原因为 `budget_exhausted` |
| `duplicate` | 1 / 1 / 0 | `no_answer`，改写仅改变标点，命中 `duplicate_query` |
| `bad-citation` | 1 / 0 / 1 | `invalid_citation`，无效引用与草稿均不作为正式答案返回 |

## 自动化测试与代码入口

完整测试预期输出 `Ran 18 tests` 和 `OK`。也可分开运行。

```bash
PYTHON_DOTENV_DISABLED=1 python -m unittest discover -s tests -p 'test_knowledge_contract.py' -v
PYTHON_DOTENV_DISABLED=1 python -m unittest discover -s tests -p 'test_knowledge_graph.py' -v
```

- [P0 基线测试](../tests/test_knowledge_contract.py) 共 5 项。验证旧服务的准入、证据审核、流式返回及最终校验。
- [P1 子图测试](../tests/test_knowledge_graph.py) 共 13 项。还覆盖部分证据保留、策略切换、预算裁剪、冲突、伪造评估和请求隔离。技术异常在子图边界抛出，后续由服务适配成错误事件。
- 建议先读 [graph.py](../rag/agentic/graph.py) 的 `after_assessment` 和条件边，再读 [state.py](../rag/agentic/state.py)、[nodes.py](../rag/agentic/nodes.py) 和 [demo.py](../rag/agentic/demo.py)。`invoke()` 仅返回公开输出字段。演示使用 `stream_mode="updates"` 在本地观察节点，不应转发原始中间状态给客户端。
- [共用校验函数](../rag/validation.py) 负责安全规则、引用编号及段落引用。引用内容能否支持结论由后续 P3 处理。

## 环境核对

本机 Python 3.12.3、LangGraph 1.3.3、LangChain Core 1.9.4 已通过运行验证。若遇到模块缺失，先确认解释器路径和独立依赖清单。

```bash
which python
python -m pip check
python -m pip install --no-index --dry-run -r requirements.txt
```

最后一条只检查本地已安装的依赖。该清单覆盖 P0 / P1，不包含完整业务系统及真实嵌入模型的全部运行依赖。
