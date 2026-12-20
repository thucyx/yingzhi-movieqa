# 官方 KG²RAG 实现对齐

本轮改用 Llama 3 8B 作为全部主回答模型。五源融合语料仍独立保留，MovieQA 问题和标准答案不进入建图库。

| 环节 | 本轮实现 |
|---|---|
| 建图 | Ollama `llama3:8b`；直接加载官方 `extract_triplets` 函数，保留其提示词、解析和过滤 |
| 向量编码 | Ollama `mxbai-embed-large`，通过官方所用的 `OllamaEmbedding` 接口 |
| 初检 | `VectorStoreIndex`、`VectorIndexRetriever`，余弦相似度 Top-10 |
| 图扩展 | 原版 `KGRetrievePostProcessor` |
| 图证据组织与重排序 | 原版 `GraphFilterPostProcessor`；最大生成树；`bge-reranker-large` |
| 原文排序 | 原版 `NaivePostprocessor` |
| 作答 | Llama 3 8B；官方问答模板与 `CompactAndRefine` |
| 初检 RAG 对照 | 保留向量初检 Top-10，直接交给相同回答器 |
| 原文直接问答 | 固定顺序提供该电影全部五源背景文档；过长时由同一 Compact-and-Refine 顺序读完 |
| Agent | 同一图检索与 Llama 回答器，外加查询改写、核验和最多三次修订 |

上游仓库固定为 https://github.com/nju-websoft/KG2RAG 的提交
`7d626c77b7af30b55aa3f960cde755b9549a0616`。服务器的 `vendor/KG2RAG/UPSTREAM.json`
保存逐文件校验值。适配层在加载前校验，不修改上游算法文件。

## MovieQA 必要适配

- 将来源独立的电影文档映射为上游的“文档名＋片段序号”。不同来源仍有不同文档标识，引用保留原出处。
- 复用五源语料原有内容；对超过编码模型窗口的片段只作无损细分，不摘要、不按答案筛选。
- 电影范围由所有方法共同获得的电影标识确定。该实验是官方实现的 MovieQA 适配，不是论文 HotpotQA 成绩的原样复现。
- 保留官方生成模板，在问题侧增加 MovieQA 五选一输出和来源引用的 JSON 约定；选择题必须给出最佳选项。
- 输入选项逐一提供明确的 `answer_index` 与文字，所有方法共用 0–4 编号。输出仍按模型返回的有效序号评分，不根据标准答案修改序号。
- 原生 JSON 输出约束将选择题的答案限定在有效选项内，开放对话则使用空选项索引；这不向模型提供标准答案。
- 本地模型使用原生 8K 窗口，固定随机种子及输出上限。全文顺序阅读产生的全部调用计入主回答模型，和核验后的回答修订分别记录。
- 核验原始输出完整保存；送入修订的反馈最多取前 512 个 Llama token，并标记是否超限，以给原始证据保留足够空间。不会截断剧情材料。
- 离线关系抽取的输出上限为 4,096 token；Ollama 按长度结束时，仍交由官方解析器保留可解析关系，原始结束原因完整记录。作答阶段独立采用 1,024 token 上限，截断 JSON 不作为有效答案。
- 原版题与 Codex 编写的上下文变体分别计分。构造上下文时只读取原问题与片名，不添加正确答案相关线索。

## 模型分工

| 组合 | 查询改写 | 主回答与修订 | 核验 |
|---|---|---|---|
| 全 Llama | Llama 3 8B | Llama 3 8B | Llama 3 8B |
| 组合 I | Qwen3.8-Max | Llama 3 8B | Kimi K3.1 Pro |
| 组合 II | Kimi K3.1 Pro | Llama 3 8B | GPT-6 Astra |

每种组合同时测试关闭查询改写的消融。所有对照都能获得相同历史；直接检索使用固定拼接，完整 Agent 使用改写后的完整问题进行检索、初答和修订，回答器的 conversation 为空，避免再次处理原历史。核验读取完整对话和原始证据，修订读取上一版答案。支持不足不会触发拒答。

## 复现环境

采用 LlamaIndex Core 0.12.20、FlagEmbedding 1.3.4，以及对应的 Ollama 接口包。
上游 requirements 中 NetworkX 2.5.1 与 LlamaIndex 所需 NetworkX >=3.0 存在约束冲突；
本轮固定 NetworkX 3.4.2，图处理源码保持原样，并用固定输入验证适配器与直接调用上游处理器的一致性。

安装、模型下载和运行均在 RTX4090 服务器数据盘完成，不下载到本机。
本次增量运行入口为 `tools/run_resolved_v4.py --config config_resolved_v4.json`，默认只预检，执行还需要配置中的本轮调用授权。

主回答效率采用 answerer_initial，只统计首次作答，排除核验后的 repair 调用。全文直读的首次作答仍包含其全部阅读调用。所有费用和用量台账保留实际总量。最终比较中 6 组完整 Agent 为新版重跑，其余 11 组控制方法输入未变，复用 v3 原始记录；逐组协议见 report_facts.json 的 run_provenance。
