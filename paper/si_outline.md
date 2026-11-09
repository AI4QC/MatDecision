# Supplementary Information 大纲

更新：2026-11-10。与 [outline.md](outline.md) v7 和 [figures/figure_outline.md](figures/figure_outline.md) 对应。

**数据状态**：
- **已有**：仓库 CSV 中已有数据，可直接作图或制表；
- **待算**：原始预测或日志在香港集群上，需要运行分析脚本；
- **待补**：需要新的实验。

数据来源缩写：
- `P3` = `reports/phase3_20261109/`
- `P2` = `docs/research/evidence/2026-10-30/phase2-current-summary.csv`
- `P1` = `docs/research/evidence/2026-10-26/phase1_result_anchor.json`

**放进 SI 的原则**：主结论的证据必须出现在正文。与主结论方向相反的结果（例如 Qwen 分类头在 C2 上的正向差值）留在正文，不移入 SI。SI 只放三类内容：完整性与可重复性材料、主图的逐项展开、不同协议下的重复结果。

---

## Supplementary Notes

| 编号 | 内容 | 对应正文 | 状态 |
|---|---|---|---|
| Note S1 | 数据集与划分：JARVIS MBJ 与 spillage 的来源版本、标签定义（MBJ 带隙的分类阈值）、结构分组规则、训练/验证/校准/测试样本数、划分哈希 | Methods | 已有（`P3/model_runs.csv` 的 split_hash、rows_sha256；`docs/research/evidence/2026-10-26/jarvis_classification_protocols.json`） |
| Note S2 | 文本输入模板 C0–C3 与 C1 加随机坐标，每种给一个完整示例；原子数显式给出的理由；数值精度 | II.A | C0–C2 已有；C3 与随机坐标对照待补 |
| Note S3 | 合成任务：类别项与成对距离项的定义、周期边界与截断、阈值只在训练集上拟合、构型分组；相对 Alampara 等人的改动 | II.B | 已有（需从数据生成脚本整理成文字） |
| Note S4 | 模型与训练：D0、D7、D8 与 Qwen3.5-2B 的版本、revision 与许可证；D0 的谱系线索（Hugging Face 元数据：decider-2b → Qwen3.5-2B-Base，待作者确认）及 Qwen 对照所用版本；分类头与标签生成的概率计算方式；三种 GNN 的配置；融合模型的结构与冻结设置 | Methods | 已有（需整理；`docs/research/evidence/2026-10-26/decision_model_snapshot.json`）；谱系待确认 |
| Note S5 | 反事实图的构造：同组成供体的选取规则（只在同一分区内选，不使用测试标签）、供体覆盖率、保留组成去除几何的图的构造、以错配图重新训练的设置 | II.C | 待补 |
| Note S6 | 统计方法：组级配对 bootstrap（以结构/组成组为重采样单位，三个种子共用同一组重采样）、多划分合并规则、反事实对照的子集规则、TOST 等效检验与界限的确定方法、McNemar 检验、仅用于 H1–H3 的 Holm 校正；预先登记的 H1–H3 及登记日期 | Methods | 方法已有（`scripts/analysis/paired_bootstrap.py`）；登记待补 |
| Note S7 | 基线审计与数值一致性：MBJ seed 17 的无干预复算漂移（1/3639 个预测类别改变）；seed 42 置零对照使用的独立诊断基线；预测文件的哈希核对与指标重算 | Methods | 已有（`P3/README.md`、`P3/phase3_report.pdf` 末页） |
| Note S8 | 计时协议：批大小、预热、测量范围（端到端或仅前向）、硬件型号 | II.F（Fig. S3d） | 已有；同一设备重测待补 |
| Note S9 | 对照基线的构造：参数量匹配的纯文本预测头（参数量的计算方式）、概率集成（权重只在验证集上确定）、GNN 加 Magpie 组成与晶格特征（特征列表与网络结构） | II.C、II.D | 待补 |

## Supplementary Figures

17 个单项合并为 5 张多面板图，每张图对应正文的一节，图题即结论句。面板的数据来源与状态逐行列出。

### Fig. S1. Language models do not use atomic coordinates written as text（对应 II.A、II.B）

| 面板 | 内容 | 数据来源 | 状态 |
|---|---|---|---|
| a | 信息阶梯的逐种子结果：三类文本模型 × 两个任务，C0、C1、C2 的 AUROC 与准确率 | `P3/information_paired_seeds.csv` | 已有 |
| b | 合成任务的完整 α 曲线（0、0.2、0.4、0.5、0.6、0.8、1），AUROC 与 NLL | 新实验 | 待补 |
| c | C1 与 C2 的训练和验证损失曲线，用于排除“C2 未收敛” | 集群训练日志 | 待算 |
| d | C2 输入的 token 长度分布，以及按模型最大长度计算的坐标覆盖率 | 输入数据与 tokenizer | 待补（CPU） |

### Fig. S2. Additional evidence that fusion gains derive from material-specific geometry（对应 II.C）

| 面板 | 内容 | 数据来源 | 状态 |
|---|---|---|---|
| a | 反事实对照在 CGTNet 与 AtomNet 融合上的结果，格式同图 3b | 新实验 | 待补 |
| b | 推理时干预（CGTNet 融合）的全部 30 项：错配图、置零，以及“错配减置零”的逐种子差值（探索性） | `P3/mechanism_results.csv`；配对 bootstrap | 均值已有；区间待算 |
| c | 各种子融合头对图分支的依赖程度（置零前后的平均概率总变差）与错配图引起的 AUROC 下降（探索性） | 配对 bootstrap 输出的 mean_tv | 待算 |
| d | 同组成多晶型对：组成相同、标签不同的结构对数量；D0（C1、C2）、GNN 与融合模型在这些结构对上的区分准确率 | 逐样本预测与 `rows.jsonl` | 待算 |

### Fig. S3. Data efficiency, reliability and cost（对应 II.F）

| 面板 | 内容 | 数据来源 | 状态 |
|---|---|---|---|
| a | 低数据：五种模型 × 两个任务 × 1%、10%、100% 的 AUROC，种子标准差为误差线 | `P3/lowdata_summary.csv`（与主表的测试集 ID 是否一致待核对） | 一个划分已有 |
| b | 校准前后的可靠性图（D0、ALIGNN、D0 + ALIGNN），以及全部模型的 ECE、NLL、Brier | 汇总值在 `P3/model_runs.csv`；可靠性图需逐样本预测 | 汇总已有；可靠性图待算 |
| c | risk–coverage 曲线，全部模型，两个任务 | 逐样本预测 | 待算 |
| d | AUROC 与推理时延（p50，对数轴）的散点图，标注硬件 | `P3/model_runs.csv` 的 bench_* 与 benchmark_gpu 列 | 已有；同一设备重测待补 |

### Fig. S4. Main contrasts replicate across splits and decision-tuned models（对应 II.B、II.C）

| 面板 | 内容 | 数据来源 | 状态 |
|---|---|---|---|
| a | H1–H3 与信息分解在 ≥3 个独立划分上的结果，每个划分一列 | 新实验 | 待补 |
| b | 第二阶段协议下三种决策微调模型（D0、D7、D8）单独与融合 CGTNet 后的 AUROC（测试集 1,815 和 1,137 个材料，划分与正文不同） | `P2` | 已有 |

### Fig. S5. Scope: composition-only tasks, fusion architecture and earlier results（对应 Discussion 的局限）

| 面板 | 内容 | 数据来源 | 状态 |
|---|---|---|---|
| a | 只有组成信息的任务：Glass 与 Expt-is-metal 上 D0、D7、D8、LightGBM、Roost 的 AUROC | `P2` | 已有 |
| b | 融合结构的敏感性：F1（拼接头）与 F2 在 MBJ、spillage 上的结果；F2 低于语言模型单独 | `P2` | 已有 |
| c | 第一阶段 Matbench `mp_is_metal`：语言模型、CGTNet、F1、F2 的 OOF AUROC 与训练成本 | `P1`；草稿 `figures/F2/`（需由五面板压缩为两面板） | 已有草稿 |

**合并原则**：探索性结果（S2b、S2c）与确认性结果放在同一张图时，在面板标题中注明“探索性”。第二阶段、第一阶段的结果用不同划分，只放在 S4b、S5 中，不与正文的数据混合作图。

## Supplementary Tables

| 编号 | 内容 | 数据来源 | 状态 |
|---|---|---|---|
| Table S1 | 数据统计：两个任务的训练/验证/校准/测试样本数与结构/组成组数、正类比例、划分哈希；合成任务的同类信息 | `P3/model_runs.csv`；组数与正类比例从 `rows.jsonl` 计算 | 部分已有；组数与正类比例待算 |
| Table S2 | 全部模型的完整指标：准确率、balanced accuracy、macro-F1、AUROC、PR-AUC；原始与校准后的 ECE、NLL、Brier | `P3/model_runs.csv`、`P3/main_model_summary.csv` | 已有 |
| Table S3 | 超参数与训练成本：学习率、批大小、累积步数、训练轮数、GPU 型号、GPU·h | `P3/model_runs.csv`（batch_size、accumulation）；训练日志 | 部分已有；GPU·h 待算 |
| Table S4 | 全部配对对比的结果（54 组）：逐种子与合并的 ΔAUROC、Δ准确率、组级 bootstrap 95% 区间、组数、McNemar p 值。Holm 校正只出现在 Table S8 的 H1–H3 中 | `scripts/analysis/paired_bootstrap.py` | 待算（同学正在运行） |
| Table S5 | 合成任务全部结果：五种模型 × 三个 α，准确率、AUROC、ECE、时延 | `P3/synthetic_summary.csv` | 已有 |
| Table S6 | 推理时干预逐项结果：协议、参考准确率、干预后准确率、差值、基线类型 | `P3/mechanism_results.csv` | 已有 |
| Table S7 | 同组成供体的覆盖率：每个任务中有同组成供体的测试材料比例，按组成复杂度分层 | 新分析 | 待补（CPU） |
| Table S8 | 预先登记的假设：H1–H3 的定义、主指标、等效界限、检验方法与登记日期 | 新文件 | 待补，必须在新划分运行前完成 |
| Table S9 | 运行来源：每个运行的名称、checkpoint SHA-256、预测文件 SHA-256、数据目录与来源说明 | `P3/model_runs.csv`、`P3/mechanism_results.csv` | 已有 |

---

## 汇总

- **已有，可直接整理**：Note S1、S3、S4、S7、S8；Fig. S1a、S3a（一个划分）、S3d、S4b、S5a–c；Table S2、S5、S6、S9。
- **待算，需集群上的预测或日志**：Fig. S1c、S2b（区间）、S2c、S2d、S3b（可靠性图）、S3c；Table S1（组数与正类比例）、S3（GPU·h）、S4。
- **待补，需新实验或新分析**：Note S2（C3 与随机坐标对照）、S5、S6（登记）、S9；Fig. S1b、S1d、S2a、S4a；Table S7、S8。

“已有”中有部分项目需要先整理成文字或表格，表中已注明。

**集群上一次可以完成的“待算”项**：同学运行 `paired_bootstrap.py` 时，可以顺带导出：
- Fig. S1c 所需的训练日志；
- Fig. S3b、S3c 所需的逐样本预测；
- Table S1 所需的组数与正类比例；
- Fig. S2d 所需的同组成多晶型对；
- 低数据与主表测试集 ID 的一致性。

这样“待算”项一次就能补齐。
