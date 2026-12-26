# MedicineRAG 问答工作台

Vue 3、TypeScript、Vite 和 Lucide。问答、知识库和评测共用同一套颜色、间距和交互样式。

## 本地预览

在 WSL 的 `medicineRAG/frontend` 目录执行。建议在同一个 Linux 环境中安装 Node.js 22 和 npm，避免混用 Windows 版 npm。

```bash
npm ci
npm run dev
```

打开 [本机工作台](http://127.0.0.1:5173/)。如果已安装依赖，WSL 里只有 Linux node，也可以直接用 `node node_modules/vite/bin/vite.js`。

## 演示模式

- 默认用 P5 实验 D 组的真实问答归档。常规问答 3 条，移除目标证据 3 条，受控首轮检索 1 条。回放节奏可以调速，展示的耗时取自原实验。
- 已结束时，点击时间线只切换节点详情。回放中点击节点会跳转并暂停。回答里的引用编号可展开并定位原文。
- 右侧的分析、检索策略和改写说明是对实验条件和执行路径的整理。没有补写模型逐字推理或未记录的改写原句。
- 知识库浏览器只在 21 条公开摘要中做文本匹配。问答页回放使用其中 3 篇原有资料。
- 评测页对照 P6 本地评测的三个实验组，支持全部题和挑战题。该组未调用外部大模型。

## 本地实时模式

在已配置数据库、模型和 DeepSeek 密钥的后端环境中，从 `medicineRAG` 根目录启动服务。密钥只交给后端。

```bash
export RAG_ENABLED=1 AGENT_ENABLED=1 RAG_AGENTIC_ENABLED=1
export RAG_ALLOW_FREE_TEXT=0 AGENT_ALLOW_FREE_TEXT=0 AGENT_STAFF_DEMO=0
python -m rag.demo_web
```

进入开发页面，在右上角选择「本地实时」，选一条公开问题并提交。请求可能产生真实模型费用。开发服务器仅在本机将 `/ws/rag` 代理到 8765 端口，发送 `public_only: true`。界面根据 status 事件更新过程，收到 done 后展示最终回答和引用。停止接收会关闭连接，后端已开始的模型请求仍可能完成。

## 构建与验证

```bash
npm test
npm run build
npm run preview
```

- `dist/index.html` 为静态站点入口，可将 dist 整体托管到项目子路径。
- `dist/MedicineRAG.html` 可单独复制和离线打开。访问外部来源链接需要联网。
- 生产构建仅开放回放。只发布 dist，勿将原始评测目录、病例数据或后端配置放入站点。
- 归档更新后用 `npm run data` 重新导出，再运行测试和构建。导出脚本只读明确指定的公开摘要、问题、P5 回放和 P6 汇总，并校验来源和数量。

## 手动验收

1. 回放默认案例，调至 2×，暂停后点「重新检索」，检查 3 篇文档的顺序与摘要。恢复播放，检查最终引用 S1。
2. 在「切换案例」选移除目标证据的问法，确认没有保留上次回答或引用。切回常规检索，确认流程只有一轮。
3. 搜索 `knowledge_003`，清空后切换主题。切到评测页，验证挑战题三组通过数为 3、5、5。
4. 本地实时模式连续发送两次公开问题，观察节点和回答是否清空重建。未启动后端时应出现连接提示。
