# Figure Outline (v008 — Figures 1–9)

## 全文图表设计与数据约定

- **叙事主线与九张主图分工：** 遵循“一图一核心主题、同图子图完全同构”的原则，全文共规划 **9 张主图（Figures 1–9）** 与 **1 张主表（Table 1）**，与主文各段落形成精准的一一锚定：
  - **Figure 1**（对应 `Introduction I3–I4`、`Results 3.1 R1-P1`）：端到端架构与三维评测流水线三联图（`F1a` 材料双模态输入与语义决策问题构建 $\rightarrow$ `F1b` 通用语义决策模型与晶体 GNN 协同架构 $\rightarrow$ `F1c` 直接概率输出、温度校准与三维评价闭环）。
  - **Figure 2**（对应 `Results 3.1 R1-P1 – R1-P4`）：纯决策模型在四项组成与结构任务上的分类性能（$2\times 2$ 同构布局，`F2a–F2d` 均采用**多模型 ROC 曲线对比 + 右下角内嵌代表性决策模型 $2\times 2$ 混淆矩阵**）。
  - **Figure 3**（对应 `Results 3.2 R2-P1 – R2-P2`）：结构任务（`F3a` MBJ、`F3b` Spillage）上单模态（纯文本决策、独立 GNN）与 Decision＋GNN 融合的**绝对性能对比（$1\times 2$ 分组哑铃/点—误差棒图）**。
  - **Figure 4**（对应 `Results 3.2 R2-P3 – R2-P4`）：图融合相对纯决策文本（`F4a`）与相对独立晶体 GNN（`F4b`）的**双参照配对增益水平森林图（$1\times 2$，$\Delta\text{AUROC}$ 及 95% 组级 bootstrap 区间）**。
  - **Figure 5**（对应 `Results 3.3 R3-P1 – R3-P2`）：组成任务（`F5a` Expt-is-metal、`F5b` Glass）上跨模型规模（0.6B–4B）的**精度—推理时延—单次训练 GPU·h 气泡散点图（$1\times 2$，突出 0.6B 轻量化降本提速 ~38%）**。
  - **Figure 6**（对应 `Results 3.3 R3-P3 – R3-P4`）：结构任务（`F6a` MBJ、`F6b` Spillage）九系统的**精度—批量推理时延二维选型图谱（$1\times 2$，突出分层工具箱与图融合 +8.6% 温和边际时延）**。
  - **Figure 7**（对应 `Results 3.4 R4-P1`）：图融合对独立集温度校准后**总体概率评分（`F7a` $\Delta\text{NLL}_{\text{cal}}$、`F7b` $\Delta\text{Brier}_{\text{cal}}$）的一致改善（$1\times 2$ 水平差值图）**。
  - **Figure 8**（对应 `Results 3.4 R4-P2 – R4-P3`）：基于预测置信度的高把握候选筛选**风险—覆盖率曲线（`F8a` Risk–Coverage Curves，对应 `R4-P2`）**与**温度校准前后可靠性曲线（`F8b` Reliability Diagrams，对应 `R4-P3`）**（$1\times 2$ 连续概率评估曲线图）。
  - **Figure 9**（对应 `Results 3.4 R4-P4`）：结构任务（`F9a` MBJ、`F9b` Spillage）各模型在温度校准前后的 **15 分箱期望校准误差（ECE15）分组对比图（$1\times 2$）**。
- **数据源定位约定：**
  - `S = sources/`（本仓库已固定的汇总数据表）；
  - `X = sources/pr5-20261117/p0-extracts/`（紧凑提取的概率、80%覆盖率风险与严格同组成结构对表）；
  - `P0 = /home/sshusers/ting-hiuyu/jev/artifacts/phase3-p0-20261110/p0/`（由 `S/p0-source-map-20261117.json` 固定 SHA-256 的后处理曲线与配对统计源表）；
  - `RAW_PRED =` 各运行保存的测试集逐样本预测记录（含真实标签 `y_true`、预测正类概率 `y_prob` 及类别判别 `y_pred`，用于提取 ROC 曲线逐阈值 FPR/TPR 轨迹与 $2\times 2$ 混淆矩阵计数）。
- **视觉编码与统计标注规范：**
  - **模型家族配色：** 通用语义决策模型（蓝色系）、普通 LLM 读出对照（紫色系）、独立晶体 GNN（橙色系）、Decision＋GNN 融合模型（绿色系）、传统组成基线（灰色系）；同一模型配置跨图保持一致的颜色、点型与线型。
  - **指标与误差区分：** 分类指标（AUROC、Accuracy）基于未改变排序的原始预测计算；概率质量（NLL、Brier、ECE15）明确标注校准前（`raw`）或独立集温度校准后（`calibrated`）。跨训练种子标准差（`Seed SD`）与基于化学组成组的 2000 次配对 bootstrap 95% 置信区间（`95% Group Bootstrap CI`）采用不同图例样式区分标注。

---

## Figure 1. End-to-end semantic decision and graph-integration framework

- **对应正文与核心信息：** 对应 `Introduction I3–I4` 与 `Results 3.1 (R1-P1)`。采用 **$1\times 3$ 从左到右（或自上而下）的连贯数据流架构图（`F1a → F1b → F1c`）**，将输入构建、模型与融合架构、以及概率输出与三维评价串联为一个有机整体。
- **F1a｜材料双模态输入与语义决策问题构建（Input & Prompt Formulation）**
  - **图表类型：** 双分支输入构建示意图（Dual-branch Input Formulation Schematic）。
  - **具体数据与内容：** 从同一目标材料出发构建两路互补表征：（1）**上分支（结构化语义决策提示）**：提取化学组成（$C_0$）与晶格宏观描述（$C_1$），组装为标准决策三元组 `[Material Description] + [Property Question] + [Candidate Labels]`；（2）**下分支（三维周期晶体图）**：由晶胞原子坐标构建原子节点与键长/键角有向边图表示 $G=(V, E)$。
- **F1b｜通用语义决策模型与晶体 GNN 协同架构（Pure Decision & Graph-Fused Architecture）**
  - **图表类型：** 模块化神经网络架构框图（Modular Network Architecture Diagram，直接承接 `F1a` 输入箭头）。
  - **具体数据与内容：** 上路语义决策提示进入 **Typed Decision Backbone（JevEmbed 0.6B / THIS-THAT 1.0 2B / Decider 4B v3）**，通过隐状态或嵌入空间直接对齐提取判别表征 $h_{\text{dec}}$（右上角以小对比框标示其与传统自回归生成 LLM 逐 token 解码的区别，并包含普通 LLM 分类头/标签生成对照）；下路晶体图进入 **Crystal GNN Encoder（CGTNet / AtomNet / ALIGNN）** 提取结构表征 $h_{\text{graph}}$。展示单模态独立读出（Pure Decision / Standalone GNN）与特征拼接协同（$h_{\text{dec}} \oplus h_{\text{graph}}$，Decision＋GNN Fusion）。
- **F1c｜直接类别概率输出、温度校准与三维评测闭环（Calibrated Probability & 3D Evaluation Loop）**
  - **图表类型：** 输出读出与三维评测闭环示意面板（Output & Evaluation Triad Schematic，直接承接 `F1b` 输出箭头）。
  - **具体数据与内容：** 判别头一步输出候选类别的归一化概率分布 $\rightarrow$ 经独立校准集**温度缩放（Temperature Scaling）**生成校准后类别概率 $P_{\text{cal}}(y|x)$ $\rightarrow$ 驱动右侧并列的三大评测维度微缩图标：（1）**Predictive Accuracy**（ROC、混淆矩阵与组级配对 $\Delta\text{AUROC}$，对应 Figures 2–4）；（2）**Computational Efficiency**（单卡 48GB 适配 GPU·h 与推理 p50 时延，对应 Figures 5–6）；（3）**Probability Quality & Screening**（校准 NLL/Brier、Risk–Coverage 筛选与可靠性曲线，对应 Figures 7–9）。

---

## Figure 2. Pure decision models across composition and structure tasks

- **对应正文与核心信息：** 对应 `Results 3.1 (R1-P1 – R1-P4)`。采用 **$2\times 2$ 四任务同构布局**，全面展示纯决策模型在两项组成任务与两项结构任务中的分类性能、模型规模梯度及相对传统组成基线和普通 LLM 两种读出的对比。**四个子图统一采用“多模型 ROC 曲线对比图 + 右下角内嵌代表性决策模型的 $2\times 2$ 混淆矩阵”**。
- **F2a｜Expt-is-metal 组成分类：多模型 ROC 曲线 + 右下角 Decider 4B 混淆矩阵**
  - **图表类型：** 主图为多模型 ROC 曲线图（Multi-model ROC Curve Plot，含对角参考虚线 $y=x$）；**右下角内嵌 $2\times 2$ 归一化混淆矩阵热力图（Bottom-Right Inset Confusion Matrix Heatmap）**。
  - **具体数据与字段：**
    - **汇总指标源：** `S/published-three-objective-summary.csv`（筛选 `panel=composition_phase2, task=expt_is_metal`，5 个模型：`Decider 4B v3`、`THIS-THAT 1.0`、`JevEmbed 0.6B`、`Roost`、`LightGBM`，列：`auroc, accuracy`）及 `S/phase2-performance.csv`（筛选 `task=expt_is_metal, model in (D0, D7, D8)`，列：`raw_roc_auc_mean, raw_roc_auc_sd, raw_accuracy_mean, raw_accuracy_sd`）。
    - **曲线与混淆矩阵源：** 对应 5 个模型五折测试集逐样本预测 `RAW_PRED`（字段 `y_true, y_prob` 计算 FPR–TPR 曲线轨迹；右下角 Inset 提取最优纯决策模型 **Decider 4B v3** 的 `y_true, y_pred` 构建 $2\times 2$ 混淆矩阵：TN、FP、FN、TP 比例与计数）。
  - **视觉重点：** 图例直接标注各模型 `AUROC ± SD`（高亮 **Decider 4B v3: 0.9614 ± 0.0012**，高于 LightGBM `0.9581` 与 Roost `0.9566`）；右下角混淆矩阵标注整体准确率 `ACC = 89.77%`。
- **F2b｜Glass 组成分类：多模型 ROC 曲线 + 右下角 Decider 4B 混淆矩阵**
  - **图表类型：** 主图为多模型 ROC 曲线图；**右下角内嵌 $2\times 2$ 归一化混淆矩阵热力图（Inset Confusion Matrix）**。
  - **具体数据与字段：**
    - **汇总指标源：** `S/published-three-objective-summary.csv`（筛选 `panel=composition_phase2, task=glass`，同 5 个模型，列：`auroc, accuracy`）及 `S/phase2-performance.csv`（筛选 `task=glass, model in (D0, D7, D8)`，列：`raw_roc_auc_mean, raw_roc_auc_sd, raw_accuracy_mean, raw_accuracy_sd`）。
    - **曲线与混淆矩阵源：** 对应测试集逐样本预测 `RAW_PRED`（主图绘制 5 模型 ROC 曲线；右下角 Inset 绘制 **Decider 4B v3** 的 $2\times 2$ 混淆矩阵）。
  - **视觉重点：** 呈现不同物理化学性质下的模型排序（LightGBM `0.9306`、Roost `0.9012`、Decider 4B v3 `0.8865 ± 0.0006`、THIS-THAT `0.8812 ± 0.0025`、JevEmbed `0.8545 ± 0.0019`）；右下角混淆矩阵标注 Decider 4B v3 的分类分布（`ACC = 83.08%`）。
- **F2c｜JARVIS MBJ 结构分类：纯决策与普通 LLM 读出 ROC 曲线 + 右下角 THIS-THAT 混淆矩阵**
  - **图表类型：** 主图为三读出模型 ROC 曲线对比图；**右下角内嵌 $2\times 2$ 归一化混淆矩阵热力图（Inset Confusion Matrix）**。
  - **具体数据与字段：**
    - **汇总指标源：** `S/phase3-main-model-summary.csv`（筛选 `dataset=jarvis_mbj, model in ("THIS-THAT C1", "Qwen classifier C1", "Qwen generation C1")`，列：`raw_roc_auc_mean, raw_roc_auc_sd, raw_accuracy_mean, raw_accuracy_sd`）。
    - **曲线与混淆矩阵源：** 对应三个训练种子（`17, 42, 2026`）在测试集（$N=3,639$）上的逐样本预测 `RAW_PRED`（主图绘制三模型跨种子平均 ROC 曲线及 $\pm 1\text{ SD}$ 带；右下角 Inset 绘制 **THIS-THAT C1** 的跨种子平均归一化 $2\times 2$ 混淆矩阵）。
  - **视觉重点：** 标出 **THIS-THAT C1 (`AUROC 0.9615 ± 0.0032, ACC 90.02%`)** 明显高于普通 LLM 分类头 **Qwen classifier C1 (`0.9426 ± 0.0149, ACC 87.28%`)**，并与自回归标签生成 **Qwen generation C1 (`0.9616 ± 0.0010, ACC 90.02%`)** 达到相近的高精度水平。
- **F2d｜JARVIS Spillage 结构分类：纯决策与普通 LLM 读出 ROC 曲线 + 右下角 THIS-THAT 混淆矩阵**
  - **图表类型：** 主图为三读出模型 ROC 曲线对比图；**右下角内嵌 $2\times 2$ 归一化混淆矩阵热力图（Inset Confusion Matrix）**。
  - **具体数据与字段：**
    - **汇总指标源：** `S/phase3-main-model-summary.csv`（筛选 `dataset=jarvis_spillage, model in ("THIS-THAT C1", "Qwen classifier C1", "Qwen generation C1")`，同四列指标）。
    - **曲线与混淆矩阵源：** 对应三个训练种子在测试集（$N=2,287$）上的逐样本预测 `RAW_PRED`（主图绘制三模型 ROC 曲线；右下角 Inset 绘制 **THIS-THAT C1** 的 $2\times 2$ 混淆矩阵）。
  - **视觉重点：** 标出 **THIS-THAT C1 (`AUROC 0.8296 ± 0.0120, ACC 77.18%`)** 同时高于 **Qwen classifier C1 (`0.8250 ± 0.0112, ACC 76.94%`)** 和 **Qwen generation C1 (`0.8137 ± 0.0185, ACC 75.54%`)**。

---

## Figure 3. Absolute classification performance of unimodal and graph-fused models

- **对应正文与核心信息：** 对应 `Results 3.2 (R2-P1 – R2-P2)`。由原 `F3a–F3b` 独立而成，采用 **$1\times 2$ 并排同构布局（`F3a` MBJ、`F3b` Spillage）**，专门展示两项结构任务上单模态（纯文本决策、三种独立晶体 GNN）与对应 Decision＋GNN 融合模型的绝对分类精度（AUROC 均值 $\pm$ 种子 SD 及 Accuracy 标注）。
- **F3a｜JARVIS MBJ 单模态与图融合绝对 AUROC 对比**
  - **图表类型：** 分组配对哑铃图 / 点—误差棒对比图（Grouped Paired Dumbbell / Point-SD Plot，按 CGTNet、AtomNet、ALIGNN 三组图骨干分组，连接独立 GNN、纯文本参考线与融合模型）。
  - **具体数据与字段：** 来源 `S/phase3-main-model-summary.csv`（筛选 `dataset=jarvis_mbj`，7 个系统：`THIS-THAT C1`、`CGTNet`、`THIS-THAT + CGTNet`、`AtomNet`、`THIS-THAT + AtomNet`、`ALIGNN`、`THIS-THAT + ALIGNN`；主轴取 `raw_roc_auc_mean`，误差棒取跨种子标准差 `raw_roc_auc_sd`，点旁标注 `raw_accuracy_mean`）。
  - **视觉重点：** 每一组图骨干中，绿色融合模型均高于蓝色纯文本基准线（`0.9615`）与橙色独立 GNN；高亮 **THIS-THAT + AtomNet (`AUROC 0.9698 ± 0.0009, ACC 91.32%`)** 与 **THIS-THAT + ALIGNN (`AUROC 0.9686 ± 0.0013, ACC 91.32%`)**。
- **F3b｜JARVIS Spillage 单模态与图融合绝对 AUROC 对比**
  - **图表类型：** 同 `F3a`（Grouped Paired Dumbbell / Point-SD Plot）。
  - **具体数据与字段：** 来源 `S/phase3-main-model-summary.csv`（筛选 `dataset=jarvis_spillage`，同 7 个系统，列：`raw_roc_auc_mean, raw_roc_auc_sd, raw_accuracy_mean`）。
  - **视觉重点：** 三组融合模型均高于纯文本基准线（`0.8296`）和对应独立 GNN；高亮 **THIS-THAT + ALIGNN (`AUROC 0.8551 ± 0.0084, ACC 78.50%`)**。

---

## Figure 4. Paired bootstrap gains of graph integration over text and graph baselines

- **对应正文与核心信息：** 对应 `Results 3.2 (R2-P3 – R2-P4)`。由原 `F3c–F3d` 切分独立而成，采用 **$1\times 2$ 并排同构水平森林图布局（`F4a` 融合减纯文本、`F4b` 融合减独立 GNN）**，专门展示基于化学组成组的 2000 次配对 bootstrap 增量效应（$\Delta\text{AUROC}$ 及 95% 置信区间）。
- **F4a｜图融合相对纯决策文本的配对增益（$\Delta\text{AUROC}$: Fusion − Pure Decision Text）**
  - **图表类型：** 水平森林图（Horizontal Forest Plot，带 $\Delta\text{AUROC} = 0$ 垂直零线，按 MBJ 与 Spillage 分组排列 6 条配对对比）。
  - **具体数据与字段：** 来源 `S/p0-fusion_interval_summary.csv`（筛选 `dataset in ("jarvis_mbj", "jarvis_spillage"), family="fusion_vs_text", seed="pooled"`，共 6 行；点估计取 `delta_auc`，水平误差条取 95% 组级 bootstrap 区间 `[delta_auc_lo, delta_auc_hi]`）。
  - **视觉重点：** 标注代表性正向增量：MBJ 上 `+AtomNet` 为 **`+0.00827 [0.00597, 0.01063]`**，`+ALIGNN` 为 **`+0.00709 [0.00447, 0.00980]`**；Spillage 上 `+ALIGNN` 为 **`+0.02543 [0.01650, 0.03477]`**，`+AtomNet` 为 **`+0.00683 [0.00418, 0.00948]`**，同时完整呈列 Spillage `+CGTNet` 的 `+0.00588 [-0.00056, 0.01169]`。
- **F4b｜图融合相对独立晶体 GNN 的配对增益（$\Delta\text{AUROC}$: Fusion − Standalone GNN）**
  - **图表类型：** 同 `F4a`（Horizontal Forest Plot，带 $\Delta\text{AUROC} = 0$ 垂直零线，与 `F4a` 共享纵轴行顺序）。
  - **具体数据与字段：** 来源 `S/p0-fusion_interval_summary.csv`（筛选 `dataset in ("jarvis_mbj", "jarvis_spillage"), family="fusion_vs_graph", seed="pooled"`，共 6 行；列：`delta_auc, delta_auc_lo, delta_auc_hi`）。
  - **视觉重点：** 全部 6 组配置的 95% 配对区间均完全位于零线右侧（如 Spillage `+AtomNet` 相对独立 AtomNet 提升 **`+0.03903 [0.02567, 0.05269]`**，`+ALIGNN` 相对独立 ALIGNN 提升 **`+0.02105 [0.01208, 0.03005]`**），直观反映语言决策分支对独立图模型的稳定增强。

---

## Figure 5. Efficiency and accuracy trade-offs across decision model scales on composition tasks

- **对应正文与核心信息：** 对应 `Results 3.3 (R3-P1 – R3-P2)`。由原 `F4a–F4b` 切分独立而成，采用 **$1\times 2$ 并排同构气泡散点图布局（`F5a` Expt-is-metal、`F5b` Glass）**，专门展示组成任务上跨模型规模（0.6B JevEmbed、2B THIS-THAT、4B Decider）及组成基线在分类精度（AUROC）、批量推理中位时延（p50 ms）与单次训练适配成本（GPU·h）三者之间的取舍，无需与结构任务混排。
- **F5a｜Expt-is-metal 精度—推理时延—单卡适配开销气泡散点图**
  - **图表类型：** 二维取舍气泡散点图（2D Trade-off Bubble Scatter Plot with Callout Arrow）。
  - **具体数据与字段：** 来源 `S/published-three-objective-summary.csv`（筛选 `panel=composition_phase2, task=expt_is_metal`，模型：`Decider 4B v3`、`THIS-THAT 1.0`、`JevEmbed 0.6B`、`Roost`；横轴取 `p50_ms`，纵轴取 `auroc`，气泡面积编码单次训练开销 `training_gpu_hours`）及 `S/phase2-performance.csv`（附加 `latency_p50_ms_sd` 与 `raw_roc_auc_sd` 误差棒）。
  - **视觉重点：** 用引导箭头高亮轻量化路径 `THIS-THAT 1.0 (144.1 ms, 0.071 GPU·h)` $\rightarrow$ `JevEmbed 0.6B (89.7 ms, 0.052 GPU·h)`：**推理中位时延降低 37.8%，单次适配 GPU·h 降低 27.4%**，同时保持 `0.9440` 的 AUROC。
- **F5b｜Glass 精度—推理时延—单卡适配开销气泡散点图**
  - **图表类型：** 同 `F5a`（2D Trade-off Bubble Scatter Plot with Callout Arrow）。
  - **具体数据与字段：** 来源 `S/published-three-objective-summary.csv`（筛选 `panel=composition_phase2, task=glass`，同四模型，列：`p50_ms, auroc, training_gpu_hours`）及 `S/phase2-performance.csv`（误差棒 `latency_p50_ms_sd, raw_roc_auc_sd`）。
  - **视觉重点：** 用引导箭头标注 `THIS-THAT 1.0 (144.3 ms, 0.203 GPU·h)` $\rightarrow$ `JevEmbed 0.6B (90.0 ms, 0.126 GPU·h)`：**推理中位时延降低 37.6%，单次适配 GPU·h 降低 38.0%**。

---

## Figure 6. Accuracy and inference latency trade-offs across structure-task model families

- **对应正文与核心信息：** 对应 `Results 3.3 (R3-P3 – R3-P4)`。由原 `F4c–F4d` 切分独立而成，采用 **$1\times 2$ 并排同构散点图布局（`F6a` JARVIS MBJ、`F6b` JARVIS Spillage）**，专门展示结构任务九大系统（纯决策、普通 LLM 两种读出、三种独立 GNN、三种 Decision＋GNN 融合）的“精度—批量推理时延”分层选型图谱。
- **F6a｜JARVIS MBJ 九系统精度—推理时延选型图谱**
  - **图表类型：** 二维带十字误差棒的取舍散点图（2D Trade-off Scatter Plot with Cross SD Bars）。
  - **具体数据与字段：** 来源 `S/phase3-main-model-summary.csv`（筛选 `dataset=jarvis_mbj`，全部 9 个主系统；横轴取 `bench_p50_ms_mean ± bench_p50_ms_sd`，纵轴取 `raw_roc_auc_mean ± raw_roc_auc_sd`；CGTNet 因含 1 个 RTX 4090 种子采用空心点型区分标注）。
  - **视觉重点：** 标出三大分层选型区：（1）左上方**高吞吐初筛区**（独立 AtomNet `8.9 ms, AUROC 0.9585`）；（2）中部**纯文本决策区**（THIS-THAT C1 `92.0 ms, AUROC 0.9615`）；（3）右上方**高精度融合精选区**，用引导箭头标出 `THIS-THAT C1 (92.0 ms)` $\rightarrow$ `THIS-THAT + AtomNet (99.9 ms)`：**仅以 +8.6% 的温和时延增加换取 AUROC 提升至 0.9698**。
- **F6b｜JARVIS Spillage 九系统精度—推理时延选型图谱**
  - **图表类型：** 同 `F6a`（2D Trade-off Scatter Plot with Cross SD Bars）。
  - **具体数据与字段：** 来源 `S/phase3-main-model-summary.csv`（筛选 `dataset=jarvis_spillage`，全部 9 个主系统，列：`bench_p50_ms_mean, bench_p50_ms_sd, raw_roc_auc_mean, raw_roc_auc_sd`）。
  - **视觉重点：** 清晰呈现从高速独立 GNN（ALIGNN `33.4 ms, AUROC 0.8340`）到最高精度融合系统（`THIS-THAT + ALIGNN, 128.3 ms, AUROC 0.8551`）的性能—开销梯度。

---

## Figure 7. Improvements in calibrated proper scoring rules (NLL and Brier score) from graph integration

- **对应正文与核心信息：** 对应 `Results 3.4 (R4-P1)`。由原 `F5a` 切分独立而成，采用 **$1\times 2$ 并排同构水平差值图布局（`F7a` 校准后 NLL 改善、`F7b` 校准后 Brier 评分改善）**，专门展示全部六组 Decision＋GNN 融合配置相对纯决策文本和独立 GNN 在总体概率质量上的一致改善。
- **F7a｜图融合对温度校准后负对数似然（$\Delta\text{NLL}_{\text{cal}}$）的改善**
  - **图表类型：** 水平双参照差值点柱图（Horizontal Dual-reference Delta Plot，带 $\Delta\text{NLL}_{\text{cal}} = 0$ 垂直参考虚线）。
  - **具体数据与字段：** 来源 `S/published-fusion-joint-gains.csv`（全部 6 组融合配置：`jarvis_mbj` 与 `jarvis_spillage` $\times$ `CGTNet, AtomNet, ALIGNN`；同一行并列绘制相对纯决策文本的差值 `cal_nll_delta_text` 与相对独立 GNN 的差值 `cal_nll_delta_graph`）。
  - **视觉重点：** 全部 6 组融合配置相对两类单模态的 12 个 $\Delta\text{NLL}_{\text{cal}}$ 均位于零线左侧（负值表示概率损失下降）；高亮标注 `MBJ + AtomNet` 相对纯文本 **NLL 下降 12.0%（`0.2521 → 0.2219`）**，`Spillage + ALIGNN` 相对纯文本 **NLL 下降 6.6%（`0.4456 → 0.4162`）**。
- **F7b｜图融合对温度校准后 Brier 评分（$\Delta\text{Brier}_{\text{cal}}$）的改善**
  - **图表类型：** 同 `F7a`（Horizontal Dual-reference Delta Plot，带 $\Delta\text{Brier}_{\text{cal}} = 0$ 垂直参考虚线，与 `F7a` 共享纵轴配置顺序）。
  - **具体数据与字段：** 来源 `S/published-fusion-joint-gains.csv`（同 6 组配置，绘制 `cal_brier_delta_text` 与 `cal_brier_delta_graph`）。
  - **视觉重点：** 全部 12 个对比项均位于零线左侧；高亮标注 `MBJ + AtomNet` 相对纯文本 **Brier 评分下降 13.0%（`0.1504 → 0.1309`）**，`Spillage + ALIGNN` 相对纯文本 **Brier 评分下降 7.0%（`0.2976 → 0.2767`）**。

---

## Figure 8. Confidence-based selective prediction and calibration reliability curves

- **对应正文与核心信息：** 对应 `Results 3.4 (R4-P2 – R4-P3)`。由原 `F5b–F5c` 切分独立而成，采用 **$1\times 2$ 并排连续评估曲线布局（`F8a` 风险—覆盖率筛选曲线，对应 `R4-P2`；`F8b` 温度校准前后可靠性曲线，对应 `R4-P3`）**，展示代表性单模态与融合系统在高置信候选材料筛选与分箱置信度校准上的连续分布表现。
- **F8a｜基于预测置信度的高把握候选筛选：风险—覆盖率曲线（Risk–Coverage Curves）**
  - **图表类型：** 双任务分面选择性预测折线图（Two-task Faceted Selective Prediction Line Plot，附 80% 覆盖率垂直参考虚线）。
  - **具体数据与字段：**
    - **曲线源：** `P0/risk_plot_source.csv`（筛选代表性主配置：MBJ 取 `THIS-THAT C1, AtomNet, THIS-THAT + AtomNet`；Spillage 取 `THIS-THAT C1, ALIGNN, THIS-THAT + ALIGNN`；横轴为实际保留样本覆盖率 `coverage`，纵轴为保留样本分类错误率 `risk`）。
    - **80% 工作点与 AURC 源：** `X/main-probability-summary.csv`（提取 `risk80_mean, risk80_seed_sd, risk80_actual_coverage_mean, tie_aware_aurc_mean`）。
  - **视觉重点：** 展示随着剔除低置信度预测（覆盖率从 1.0 向左收缩），保留候选材料的分类错误率单调下降；在 80% 覆盖率工作点及整体 AURC 上，融合模型均保持更低的筛选风险。
- **F8b｜代表性配置的温度校准前后可靠性曲线（Reliability Diagrams）**
  - **图表类型：** 双任务分面校准可靠性折线图（Two-task Faceted Calibration Reliability Curve Plot，含 $y=x$ 完美校准对角参考虚线）。
  - **具体数据与字段：** 来源 `P0/reliability_plot_source.csv`（同 `F8a` 代表性系统，键：`dataset, model, phase, bin`；横轴为 15 分箱内平均预测置信度 `confidence`，纵轴为分箱内实际分类准确率 `accuracy`；对比校准前 `phase="raw"` 浅色虚线与独立集温度校准后 `phase="calibrated"` 深色实线）。
  - **视觉重点：** 直观呈现独立集温度缩放校准使预测置信度向对角理想线 $y=x$ 收敛的效果，并反映不同置信区间的局部分布特征。

---

## Figure 9. Expected calibration error (ECE15) across structure-task configurations

- **对应正文与核心信息：** 对应 `Results 3.4 (R4-P4)`。由原 `F5d` 切分独立而成，采用 **$1\times 2$ 并排同构分组对比图布局（`F9a` JARVIS MBJ、`F9b` JARVIS Spillage）**，完整展示两项结构任务上单模态与融合模型在温度校准前（`raw`）和校准后（`calibrated`）的 15 分箱期望校准误差（ECE15）。
- **F9a｜JARVIS MBJ 原始与温度校准后 ECE15 对比**
  - **图表类型：** 分组点柱对比图（Grouped Paired Dot-Bar Chart with Seed SD Error Bars，对比 `raw` 与 `calibrated` 相位及单模态 vs. 融合）。
  - **具体数据与字段：** 来源 `X/main-probability-summary.csv`（筛选 `dataset="jarvis_mbj"`, `phase in ("raw", "calibrated")`，列：`ece15_mean, ece15_seed_sd`）及 `S/published-fusion-joint-gains.csv`（列：`cal_ece_fusion, cal_ece_text, cal_ece_graph`）。
  - **视觉重点：** 展示温度校准对各模型 ECE15 的普遍降低作用，以及 MBJ 任务上融合模型达到的低校准误差（`THIS-THAT + ALIGNN: 0.0092 ± 0.0026`，`THIS-THAT + AtomNet: 0.0099 ± 0.0033`，`THIS-THAT + CGTNet: 0.0134 ± 0.0020`）。
- **F9b｜JARVIS Spillage 原始与温度校准后 ECE15 对比**
  - **图表类型：** 同 `F9a`（Grouped Paired Dot-Bar Chart with Seed SD Error Bars）。
  - **具体数据与字段：** 来源 `X/main-probability-summary.csv`（筛选 `dataset="jarvis_spillage"`, `phase in ("raw", "calibrated")`，列：`ece15_mean, ece15_seed_sd`）及 `S/published-fusion-joint-gains.csv`。
  - **视觉重点：** 展示 `THIS-THAT + ALIGNN` 校准后 ECE15 的降低（`0.0199` vs. 纯文本 `0.0211`、独立 ALIGNN `0.0265`），同时客观呈现 `THIS-THAT + CGTNet`（`0.0221`）与 `THIS-THAT + AtomNet`（`0.0233`）上分箱 ECE15 与总体 proper 评分（Figure 7 的 NLL/Brier 改善）的指标视角差异。

---

## Table 1. Summary of principal model configurations across three dimensions

- **对应正文与结构：** 综合支撑 `Results 3.1–3.4`。按两项 Matbench 组成任务（`Expt-is-metal`、`Glass`）与两项 JARVIS 结构任务（`MBJ`、`Spillage`）分组行；每一行严格对应同一模型、同一输入视图与训练协议。
- **具体数据与列字段：** 来源 `S/published-three-objective-summary.csv`、`S/phase2-performance.csv` 与 `S/phase3-main-model-summary.csv`。列依次为：
  1. `Task & Split Protocol`（任务名称、样本量与五折/固定组成组划分）；
  2. `Model & Family`（模型名称与规模/骨干类别）；
  3. `Accuracy (mean ± SD)`（分类准确率）；
  4. `AUROC (mean ± SD)`（ROC 曲线下面积）；
  5. `Inference Latency p50 (ms)`（批量推理中位时延，及组成任务单次适配 `GPU·h`）；
  6. `Calibrated NLL / Brier / ECE15`（独立集温度校准后的三项核心概率指标）。

---

## Supplementary Figures and Tables (SI 图表规格)

- **FS1 & Table S1｜任务数据分布、输入模板与模型超参数总览（支撑 SI S1、主文 Methods M1–M3）**
  - **图表类型：** 数据集样本/组成组分区统计条形图 + 完整模型配置与超参数明细表。
  - **具体数据：** `S/phase3-main-model-summary.csv`（`train_n, test_n, split_hash, rows_sha256`）、模型卡记录 `S/model-card-provenance-20261117.json` 及各实验配置文件（`configs/`）。
- **FS2 & Tables S2–S3｜完整分类指标与全部 54 项配对 Bootstrap 森林图（支撑 SI S2、主文 Results 3.1–3.2、M5）**
  - **图表类型：** 多分面水平森林图（Faceted Horizontal Forest Plot，覆盖融合、输入视图与机制干预全部 54 项配对对照）+ 扩展分类指标表（含 `balanced_accuracy, macro_f1, pr_auc`）。
  - **具体数据：** `S/phase2-performance.csv`、`P0/paired_intervals.csv`（全部 216 行 = 54 项对照 $\times$ 3 种子及 `pooled`，字段：`delta_accuracy, delta_auc, delta_p_true` 及其 95% 组 bootstrap 区间 `*_lo, *_hi`、样本级 `mcnemar_p` 与 `mean_tv`）。
- **FS3 & Tables S4–S5｜全部九类主模型的原始/校准概率曲线与硬件耗时详表（支撑 SI S3、主文 Results 3.3–3.4）**
  - **图表类型：** 全模型 $2\times 2$ 分面可靠性曲线网格（Raw vs. Calibrated Reliability Grid）+ 全模型 Risk–Coverage 曲线网格 + 36 行概率指标表与硬件吞吐量表。
  - **具体数据：** `X/main-probability-summary.csv`（18 主配置 $\times$ `raw/calibrated` 共 36 行，含 `nll, brier, ece15, tie_aware_aurc, risk80` 的 `mean ± sd`）、`P0/reliability_plot_source.csv`（全 9 模型 288 行）、`P0/risk_plot_source.csv`（全 9 模型 1728 行）、`S/phase3-main-model-summary.csv`（`benchmark_gpu_by_seed, bench_p50_ms_mean/sd, bench_materials_per_second_mean/sd`）及 `S/published-three-objective-summary.csv`（`training_gpu_hours`）。
- **FS4｜低数据量（1%/10%/100%）学习曲线与早期协议/融合连接器对比（支撑 SI S4、主文 Discussion D2–D3）**
  - **图表类型：** 对数横轴多模型学习曲线折线图（Log-scale Sample Fraction Learning Curve Plot: 1%, 10%, 100%）+ 早期结构任务家族（D0/D7/D8、F1 vs. F2 图 token 融合）分组对比柱状图。
  - **具体数据：** `S/phase3-lowdata-summary.csv`（20 行 1% 与 10% 训练子集结果，列：`training_percent, dataset, model, raw_roc_auc_mean/sd, raw_accuracy_mean/sd`）连接 `S/phase3-main-model-summary.csv`（100% 全量结果）；早期结构协议数据取自 `S/phase2-performance.csv`（筛选 `task in ("jarvis_mbj", "jarvis_spillage")`）。
- **FS5｜C0/C1/C2 文本输入视图配对消融、Token 长度预算与训练收敛轨迹（支撑 SI S5、主文 Results 3.2、Discussion D2）**
  - **FS5a（输入视图配对消融）：** 水平森林图（Horizontal Forest Plot），数据源 `S/p0-information_interval_summary.csv`（18 行，三类语言模型家族在两任务上的 `C1-C0, C2-C1, C2-C0` 配对 `delta_auc` 与 95% 区间 `[delta_auc_lo, delta_auc_hi]`）。
  - **FS5b（Token 预算分布）：** 分区统计点距图（Min–Median–Max Range Plot），数据源 `P0/token_budget_summary.csv`（120 行，键：`dataset, family, view, partition`，列：`min_tokens, median_tokens, max_tokens, over_budget`，展示全部正式视图 0% 超限）。
  - **FS5c（训练与验证收敛轨迹）：** 多面板损失收敛折线图（Epoch Convergence Line Plot），数据源 `P0/training_curves.csv`（2416 行，横轴 `epoch`，纵轴 `train_loss, val_loss` 及 `best_val_epoch` 垂直标记）。
- **FS6 & Table S6｜合成几何探针、30 项推理时图特征干预与严格同组成结构对分析（支撑 SI S6、主文 Results 3.2、M5）**
  - **FS6a（合成几何探针 $\alpha \in \{0, 0.5, 1.0\}$）：** 随组成类别项权重 $\alpha$ 变化的分组折线/点图（Grouped Alpha-Response Curve；$\alpha=0$ 时标签完全由几何决定），数据源 `S/phase3-synthetic-summary.csv`（18 行，键：`dataset in ("alpha_0", "alpha_0p5", "alpha_1"), model`，列：`raw_roc_auc_mean/sd, raw_accuracy_mean/sd`）。
  - **FS6b（30 项推理时图干预实验）：** 水平差值条形图（Horizontal Accuracy Drop Bar Chart），数据源 `S/phase3-mechanism-results.csv`（30 行，按干预类型展示 `accuracy_difference * 100` 百分点变化，并以不同形状区分 `protocol` 及种子基线状态）。
  - **FS6c（严格同组成同原子数相反标签结构对排序）：** 分组点—误差棒图（Grouped Point-SD Plot），数据源 `X/main-strict-same-atom-pairs.csv`（18 行，列：`pair_ranking_mean, pair_ranking_seed_sd, n_pairs_per_seed, n_groups_with_opposite_labels`）。
  - **FS6d（同组成供体覆盖率统计）：** 分区堆叠比例条形图（Partition Coverage Bar Plot），数据源 `P0/same_composition_coverage.csv`（8 行，列：`task, partition, n, any_donor, same_atom_donor, same_atom_coverage`）。
- **Table S7｜数据快照、253 个运行标识与后处理源表 SHA-256 溯源索引（支撑 SI S7、主文 Methods）**
  - **具体数据：** 汇总 `S/source-index.json`、`S/p0-source-map-20261117.json` 与 `S/pr5-20261117/p0-artifact-status.json` 中的文件路径、数据行数及 SHA-256 校验值。
