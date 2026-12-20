# 跨领域补充实验

状态：两数据集的 80 道题及 160 条配对评测记录已完成。下列正式结果由完整实测汇总自动生成。

本实验复用最终系统的组合 II，将同一 Agent 流程迁移到真实多轮对话和生物医学摘要问答。仅比较图 RAG 与完整 Agent，不重复 MovieQA 的完整模型矩阵。

## 数据与固定抽样

| 数据集 | 选样 | 评分 |
|---|---|---|
| CoQA | 官方 dev 的 mctest、gutenberg、race、cnn、wikipedia 各 8 个独立对话；每个对话选一道第 2—4 轮的可回答问题，共 40 题 | 官方多参考答案 F1，另保存 EM |
| PubMedQA | 官方 500 题测试集的 40 题子样本；yes 22 题、no 14 题、maybe 4 题 | 准确率与 macro-F1 |

固定抽样种子为 `20261213`。样本、输入证据、配置和代码版本在推理前冻结；两种方法使用完全相同的题目及文档范围。

CoQA 当前题的主答案及全部附加参考答案均不能是 `unknown`。输入保留此前的真实问题及主标注答案，最多三轮；这些历史为固定历史下的逐轮问答提供上下文。当前答案、后续问答、附加答案及答案跨度不进入模型或知识图谱。每个对话只选一道题，避免将同一对话的多个轮次当作独立样本。

PubMedQA 仅使用 `QUESTION`、`CONTEXTS` 和章节 `LABELS`，以 PMID 标识文档。`LONG_ANSWER` 完全排除，不用于模型输入或评分；评分只使用 `final_decision` 与官方测试标签，两者不进入建图、检索、改写、回答或核验。`maybe` 是合法分类，不代表拒答。

## 模型与执行流程

| 部件 | 配置 |
|---|---|
| 建图、初答与修订 | Llama 3 8B（`llama3:8b`） |
| 查询改写 | Kimi K3.1 Pro |
| 证据核验 | GPT-6 Astra（xhigh） |
| 文本向量编码 | `mxbai-embed-large` |
| 重排序 | `bge-reranker-large` |
| 图扩展、证据组织与回答合成 | 现有官方 KG²RAG 实现及版本 |

图 RAG 直接读取原问题和此前对话。完整 Agent 先消解指代，生成独立完整问题，再交给同一个检索器与回答器；首次作答和后续修订均使用这一完整问题。核验使用原上下文及真实证据，最多要求三次修订，每次修订后重新核验，到达上限返回最近的有效答案。

文档按既有编码长度限制无损分块，初检与最终证据上限继续为 10 个片段。两组都是给定文档范围内的问答；短摘要可能整体进入证据。正式结论分别解释工作流程的迁移表现和首次作答效率。

## 指标口径

- CoQA 使用官方 `CoQAEvaluator.compute_turn_score(story_id, turn_id, prediction)`，只对冻结的 40 题求均值。多参考评分保留官方逐次排除一条参考的规则。
- PubMedQA 沿用官方准确率与 macro-F1 定义，在固定 40 题上计算；这是官方测试集子样本，不是全部 500 题成绩。
- 保存首次与最终答案的分数。主效率只统计第一次 Llama 作答请求的耗时及输入、输出 token，不累计修订或辅助模型调用。
- 全部实际调用计入费用账本。正式结果以完成的配对问题为单位，不用服务中断替代模型评分。
- 不将 CoQA F1 和 PubMedQA 准确率合并成一个整体正确率，也不添加模型评分裁判。

## 已确认的调用预算

本轮 Llama 3 8B 最多 800 次生成，其中建图最多 400 次；Kimi K3.1 Pro 最多 80 次，本轮费用硬限 30 元并继续遵守项目累计 300 元限制；GPT-6 Astra 最多 320 次，输出含思考最多 2,621,440 token，按账户实际计费。重试计入相应上限。

数据、模型、图谱与逐题记录保留在 RTX4090 服务器数据盘。提交材料包含代码、协议和正式指标，不包含密钥、大模型或原始数据全集。

## 官方来源

- [CoQA 项目](https://stanfordnlp.github.io/coqa/)
- [CoQA dev](https://nlp.stanford.edu/data/coqa/coqa-dev-v1.0.json)
- [CoQA 评分器](https://github.com/stanfordnlp/coqa-baselines/blob/master/scripts/evaluate-v1.0.py)
- [PubMedQA 项目](https://pubmedqa.github.io/)
- [PubMedQA 专家标注数据](https://github.com/pubmedqa/pubmedqa/blob/master/data/ori_pqal.json)
- [PubMedQA 官方测试标签](https://github.com/pubmedqa/pubmedqa/blob/master/data/test_ground_truth.json)
- [PubMedQA 官方评分](https://github.com/pubmedqa/pubmedqa/blob/master/evaluation.py)

## 已完成的跨领域结果

图 RAG 与完整 Agent 均在固定的同一 40 题上完成评测。

| 数据集与指标 | 图 RAG | 完整 Agent | 变化（百分点） |
|---|---:|---:|---:|
| CoQA F1 | 70.3% | 82.0% | +11.7 |
| PubMedQA 准确率 | 70.0% | 82.5% | +12.5 |
| PubMedQA macro-F1 | 55.3% | 69.9% | +14.6 |

| 数据集 | 方法 | 首次作答秒/题 | 首次输入 token/题 | 首次输出 token/题 |
|---|---|---:|---:|---:|
| CoQA | 图 RAG | 0.77 | 824 | 49 |
| CoQA | 完整 Agent | 0.72 | 774 | 50 |
| PubMedQA | 图 RAG | 0.62 | 742 | 38 |
| PubMedQA | 完整 Agent | 0.59 | 746 | 37 |

CoQA 效率仅比较两方法均有首次请求的同一 39 题。
PubMedQA 效率仅比较两方法均有首次请求的同一 40 题。

协议：`cross-domain-v1`。原始汇总：`cross_domain_results.json`。
