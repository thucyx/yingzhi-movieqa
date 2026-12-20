# 最终系统选样与报告展示

最终采用组合 II：Kimi K3.1 Pro 负责查询改写，Llama 3 8B 负责初答和修订，GPT-6 Astra 负责核验。服务器网页使用 config_web_final.json，提交包提供默认关闭调用的 config.final.example.json。

同一 40 道上下文题上，图 RAG 的最终正确率为 67.5%，组合 II 为 87.5%，提高 20.0 个百分点；首次作答请求均时从 1.3614 秒降至 1.2651 秒，减少 7.1%，首次输入从 2305.825 降至 2273.25 token/题，减少 1.4%。以上时间、token 仅指首次作答。

报告采用双栏 LaTeX。主实验只比较图 RAG 和完整 Agent，查询改写对照独立为消融表；准确率以百分比、净增以百分点展示。基础部分突出闭卷、初检 RAG、图 RAG；原文直接问答作为拓展实验。图表参考 topconference-paper-plot 的标注矩阵、配对点图和多面板风格，使用 TikZ/PGFPlots 矢量重绘。

在 MovieQA 之外，我使用同一组合完成 CoQA 与 PubMedQA 各 40 题的补充配对实验。CoQA F1 为 70.3% → 82.0%，PubMedQA 准确率为 70.0% → 82.5%。新增协议和源码独立冻结，原 MovieQA 评测记录及源码快照保持不变。
