# 第三阶段模型与机制对照报告

- `phase3_explorer.html`：离线交互页面，内嵌汇总数据，可筛选、绘图及导出当前选择。
- `phase3_report.pdf`：中文报告，包含真实任务、低数据量、合成数据、C0/C1/C2 配对比较及全部 30 项机制对照。
- `main_model_summary.csv`：两个真实任务中 9 类模型各三个种子的均值及标准差；包含速度测试硬件。
- `model_runs.csv`：253 条完成运行的逐次指标及对应数据、划分哈希。
- `information_summary.csv`、`information_paired_seeds.csv`：同划分、同种子、匹配批次的 C0/C1/C2 准确率及 AUROC 差异，分别为汇总和逐种子表。
- `lowdata_summary.csv`、`synthetic_summary.csv`：低数据比例及合成任务的模型比较。
- `mechanism_summary.csv`、`mechanism_results.csv`：三种子干预汇总和 30 条逐项结果，后者为逐项结果。

三种子使用同一测试划分，标准差不是跨划分或总体置信区间。模型对照中 CGTNet 的 seed 17 基准运行于 RTX 4090，其他两种子运行于 RTX 4090 D；主表延迟不是严格同硬件对比。MBJ seed 42 的 zero_graph_embedding 项使用单独验证的配对诊断基线，与通过原始基线门槛的其他项不属同一证据等级；MBJ seed 17 存在基线漂移。具体证据及限制见 PDF 末页。
