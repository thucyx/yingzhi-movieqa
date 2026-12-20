# 映知 · 电影专业领域问答

[打开在线网页](https://thucyx.github.io/yingzhi-movieqa/)

围绕 MovieQA 构建的检索增强问答与多模型智能体项目。网页无需下载或在个人电脑启动服务；在线问答需要项目访问码。每个浏览器的会话独立保存。

## 设计

- 融合 MPST、Wikipedia、电影简介与 IMDb 元数据；不同来源独立保存并保留出处。
- 对齐 KG²RAG 的检索配置，使用 Llama 3 8B 建图/作答、mxbai-embed-large 编码、bge-reranker-large 重排。
- 借鉴 LangGraph 状态图编排思路，针对电影问答设计查询改写、图检索、初答、核验和最多三次修订的 Agent 框架。
- 最终组合：Kimi K3.1 Pro 改写、Llama 3 8B 回答与修订、GPT-6 Astra 核验。模型可通过配置替换。
- 会话管理、引用定位、流程展示，以及首答/系统总开销分开计量。

## 实验结果

MovieQA 基础实验各 200 题：闭卷 39.5%，初检 RAG 与图 RAG 均为 83.5%；原文直读为 81.0%。上下文 40 题中，图 RAG 67.5%，最终组合 Agent 87.5%。跨领域补充实验各 40 题：CoQA 官方 F1 70.34% → 82.04%；PubMedQA 准确率 70.0% → 82.5%。详见 docs/。

## 目录

`movieqa/` 核心检索、智能体、预算及网页后端；`web/` 同源交互前端；`site/` 在线页面；`deploy/` 带访问控制的公网网关与连接维护；`tools/` 数据准备、建图、评测和服务工具；`tests/` 本地验证。

## 本地部署

1. 使用 Python 3.11+ 创建虚拟环境，安装 requirements-official.txt。
2. 复制 config.final.example.json 为 config.json，准备合法获取的数据和模型，按 docs/OFFICIAL_ALIGNMENT.md 构建索引。
3. 将提供商密钥设置为配置指定的环境变量。示例配置默认不授权模型调用；仅在确认自己的模型权限、预算后启用。
4. 设置 MOVIEQA_CONFIG=config.json，运行 `python -m uvicorn movieqa.web:create_app --factory --host 127.0.0.1 --port 18090`。

在线网页由 GitHub Pages 托管，动态问答由独立 GPU 服务器提供。网关只开放受访问码保护的 API，并将不同浏览器的会话隔离；长问答通过后台任务轮询返回。服务器连接重建时自动更新 endpoint.json，网页入口保持不变。服务器维护或网络中断期间，页面仍可打开，但实时问答可能暂时不可用。

## 数据与第三方项目

本仓库不含模型权重、原始数据集、真实密钥或逐题私有调用日志。数据和模型需按各来源协议自行获取；融合剧情库不等同于 MovieQA 官方 stories。

- [MovieQA](https://movieqa.cs.toronto.edu/)
- [KG²RAG](https://github.com/nju-websoft/KG2RAG)
- [LangGraph](https://github.com/langchain-ai/langgraph)
- [CoQA](https://stanfordnlp.github.io/coqa/)
- [PubMedQA](https://pubmedqa.github.io/)

原创项目代码采用 MIT License；第三方软件、模型和数据仍遵循各自许可证，MIT 不授予其额外权利。
