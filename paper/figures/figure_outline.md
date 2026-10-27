# Figure outline — 当前状态

As of: 2026-10-28 · 期刊／尺寸：PRX Intelligence，APS 双栏 REVTeX（单栏 8.6 cm，通栏 17.8 cm）[CHECK: 以投稿模板实测为准] · Backend: Python (matplotlib)
主图集：F1–F6 · SI 图集：S1–S7
Style config：`paper/figures/python/figure_style.py`（r1，2026-10-28；配色、字号、字体回退）
交付：尚未定义（预期 `delivery/figures/PDF` + `source_data` + `python`；PPTX 视作者需要）

> 本大纲是**计划稿**。主线论点尚未在 Checkpoint A/B 确认，C#/E# 还不存在；下表用阶段二计划的假设 H1–H4（`docs/plans/2026-10-26-next-phase-material-decisions.zh-CN.md` §二）临时代替 C#。Stage 2 定义 C# 后，把 H# 列替换为 C#，并在 `03_storyline.md` 的 F# 计划中正式登记。
>
> **拟定主线**（[CHECK] 待作者确认）：通用决策模型在由组成主导的性质上已能与 GNN 竞争；几何信息的增益随性质对局域结构的依赖程度增加；校准后的概率可直接用于材料筛选。F4 是全文核心图。

## 当前图表总览

| ID / 位置 | 科学问题 → 有界结论 | 面板／作用／排布 | 数据＋绘图来源 | 当前输出／图注 | 状态／下一步 |
|---|---|---|---|---|---|
| F1 / 主图 | 方法如何把一个晶体变成可校准的分类决策？ | 通栏流程图：输入 → 两种表示 → 两个编码器 → 三种读出 → 概率／校准 → 筛选 | 绘图：`python/f1_workflow.py`；文本摘录由 `src/matdecision/data/representations.py` 生成 | `F1/F1_workflow.{pdf,png}`；`F1/caption.md` | draft r1；待作者看稿，示例材料可换成数据集记录 |
| F2 / 主图 | 首批完整实验：决策模型、GNN 与融合在 `mp_is_metal` 上的表现与代价 | a 准确率；b AUROC（3 种子点＋均值）；c 同种子配对差值；d 时延；e 训练 GPU·h（父模型＋融合增量堆叠） | `docs/research/evidence/2026-10-26/phase1_result_anchor.json`；绘图 `python/f2_phase1.py` | `F2/F2_phase1.{pdf,png}`；`F2/caption.md` | draft r1；待作者看稿；主图／SI 去留待决 |
| F3 / 主图 | H1：纯决策模型在多类性质上是否有竞争力？ | 每任务一个小面板：决策模型 vs 多数类／LightGBM／Roost 或 GNN／公开榜单最佳 | 阶段 C 输出（未产生） | 无 | planned；等待阶段 C |
| F4 / 主图（核心） | H3：几何信息在什么性质上有用？ | a 融合增益按预设“几何依赖度”排序；b 参数量匹配分类头与错配图对照；c 第二骨干（ALIGNN）复现 | 阶段 D 输出（未产生）＋ F2 的 `mp_is_metal` 点 | 无 | planned；需先**预登记**性质排序 |
| F5 / 主图 | 收益来自哪里？ | a 组成文本 vs 结构文本 vs 图；b 基础骨干＋普通分类头 vs 决策 checkpoint；c 1%／10%／100% 训练量；d 多晶型材料上的错误互补 | 阶段 E 消融（未产生） | 无 | planned |
| F6 / 主图 | H4：校准后的概率能否支撑筛选？ | a 可靠性图（原始 vs 校准）；b risk–coverage／AURC；c 组成 OOD 下的退化；d 保形预测覆盖率与集合大小 | 逐样本预测（阶段一在服务器归档，本地缺失；阶段二未产生） | 无 | **blocked**：阶段一 a/b 缺逐样本预测文件 |
| H2 归属 | H2（小模型降成本保精度）放在 F3 的成本面板，还是单独一图？ | — | 阶段 B／C | — | 待决，见总结 |
| S1 / SI | 数据与防泄漏协议 | 各任务规模、划分、`id_disjoint` 移除的重叠 ID、分组方式 | `data/phase2_manifest.json`、`data/metadata/phase2_*_audit.json` | 无 | 可起草（数据审计已存在） |
| S2 / SI | 计分口径：OOF 与官方逐折均值 | 每折／每种子分数，与 Matbench 榜单并列 | 逐折 CSV（`per_fold_seed.csv`，本地缺失） | 无 | blocked：需取回服务器归档 |
| S3 / SI | 阶段 B 筛选过程 | 27 个配置的学习曲线、预算截断标记、显存 | 阶段 B 输出 | 无 | planned |
| S4 / SI | ECE 分箱敏感性 | 等宽 vs 等频分箱 | 逐样本预测 | 无 | planned |
| S5 / SI | 提示词与候选顺序敏感性 | 换序／换措辞后的指标变化 | 待设计 | 无 | planned [CHECK: 是否纳入阶段二] |
| S6 / SI | F2 与 F1 的细节对比 | 图 token 数、冻结／解冻 LoRA 消融 | 阶段 D | 无 | planned |
| S7 / SI | 时延分解 | 端到端 vs 模型前向；batch 1/8/32 吞吐 | 阶段 C 同卡计时 | 无 | planned |

## F1 — 方法流程

- 问题／结论／限制：读者在 F1 看懂“同一个晶体如何同时进入文本决策模型和晶体图模型，如何得到可校准的概率”。不承载任何定量结果；概率条为示意值。
- 主图理由：期刊读者跨物理与 ML，两条表示路径与候选 token 读出是理解后续所有图的前提。
- 尺寸：通栏 178 × 84 mm（毫米坐标直接作图，按印刷尺寸渲染）。
- 当前修订：r1（2026-10-28）。输出 `F1/F1_workflow.pdf`（矢量）与 `.png`（600 dpi）；图注 `F1/caption.md`；脚本 `python/f1_workflow.py`（在仓库根目录运行）。尚未提交 git，旧版不可恢复（首版无需）。
- 已实现 vs 计划：实线 = 已实现（pure、GNN、F1、F2、温度校准、risk–coverage）；虚线框 = 阶段二计划（另外 8 个决策模型；ALIGNN、AtomNet、Roost；保形预测集合）。
- 视觉焦点：决策 LM 框中的 token 条——F2 图 token（青绿）前置于提示词 token，读取 answer 位置。
- 已核对与代码一致：pure／F2 走候选 token 读出（`models/fusion.py` `PureStrategy`、`GraphTokenStrategy`）；F1 拼接 h 与 g 后接新头（`ConcatenationStrategy`）；GNN 平均池化接线性头（`models/gnn.py`）；温度只在 cal 拟合（`evaluate.py`）。
- PPTX 可编辑性：当前只有 matplotlib 矢量 PDF；若需要 PPTX，再用 python-pptx 重建为 native objects。
- QA：600 dpi PNG 全图目测，无文字重叠、无缺字形（`→`、`⊕` 通过字体回退到 DejaVu Sans）；尚未在排版页面上按实际尺寸检查。
- 下一步：作者看稿；决定示例材料是否换成 `mp_is_metal` 中带 mp-id 的真实记录（需要本地数据）。

### 面板数据来源

| 面板 | 作用 | 输入 | 选择／变换 | 单位／n | 生成命令 |
|---|---|---|---|---|---|
| 文本摘录 | 展示真实提示词格式 | 示意 NaCl 晶胞：`Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na","Cl"], …)` | `_represent_material(..., "compact")`＋`encode_prompt` 同款布局；超过 46 字符的行截断加 “…” | — | `python3 paper/figures/python/f1_workflow.py`（cwd = 仓库根） |
| 概率条 | 示意 | 无数据 | 固定值 0.82／0.18，图注注明 schematic | — | 同上 |
| risk–coverage 曲线 | 示意 | 无数据 | 解析函数，仅示意形状 | — | 同上 |

### 图形素材来源

| 素材 | 含义；示意或观测 | 来源 | 结构身份 | 渲染 |
|---|---|---|---|---|
| 晶体缩略图 | 示意：岩盐 NaCl 常规晶胞，斜投影 | 本地代码绘制 | NaCl，Fm-3m，a = 5.64 Å（示意值，不对应数据集记录） | `draw_crystal()` |
| 周期图图标 | 示意：一个晶胞、周期像与截断圆 | 本地代码绘制 | 二维示意，不是真实图 | `draw_graph()` |

### 当前图注

见 `F1/caption.md`（唯一权威版本）。

## F2 — 首批完整实验（`mp_is_metal`）

- 问题／结论／限制：在官方五折 × 3 种子下，纯决策模型比 CGTNet-R 高 1.37 个百分点准确率（同种子配对），F1／F2 再高 0.30／0.23 个百分点；代价是时延约 12 倍、含父模型的训练 GPU·h 约 31–32 倍（融合）或 26 倍（纯模型）。**限制**：单一任务、单一 GNN 骨干；OOF 合并分数不能与官方逐折均值比高低；时延来自共享节点；n = 3 种子，离散不是置信区间。
- 主图理由：目前唯一完整的结果；若 F3/F4 完成后它只是其中一个点，则降为 SI 或并入 F4（见总结“待决”）。
- 尺寸：通栏 178 × 50 mm；a、b 25 mm 宽，c 21 mm，d、e 各 22 mm 共用模型行。
- 当前修订：r1（2026-10-28）。输出 `F2/F2_phase1.pdf`（矢量）与 `.png`（600 dpi）；图注 `F2/caption.md`；脚本 `python/f2_phase1.py`（在仓库根目录运行）。尚未提交 git。
- 视觉焦点：c（配对差值）。种子间离散远小于模型间差异，是本图最可靠的信息。
- 编码：种子用形状（圆 = 17、方 = 42、三角 = 2026），a–d 统一；颜色按 `figure_style.py` 语义配色（F2 用浅青绿区分 F1）。
- QA：数值与锚点 JSON 逐项核对（准确率均值 87.55／88.92／89.22／89.15%，Δ 1.37／0.30／0.23 pp，时延约 10／123／134／137 ms，GPU·h 11／293／350／358）；脚本内断言父模型＋融合增量等于锚点中的完整路径总和。600 dpi 全图目测无重叠；尚未在排版页面检查。
- PPTX 可编辑性：仅 matplotlib 矢量 PDF。

### 面板数据来源

| 面板 | 作用 / H# | 输入文件 + 字段 | 选择／划分／变换 | 单位／实验单元／n／不确定度 | 派生数据 + 命令 |
|---|---|---|---|---|---|
| a | H1 锚点 | `phase1_result_anchor.json` → `models.<m>.oof_metrics.raw.accuracy.{values,mean}` | 四条路径全部；OOF = 每种子合并 5 个外折 | %；单元 = 模型种子；n = 3；点 + 均值线 | `python3 paper/figures/python/f2_phase1.py`（cwd = 仓库根） |
| b | H1 锚点 | `…raw.roc_auc.{values,mean}` | 同上；未校准概率 | 无量纲；n = 3 | 同上 |
| c | H1、H3 锚点 | `paired_accuracy_delta_pp.{pure_minus_gnn,f1_minus_pure,f2_minus_pure}` | 同种子配对 | 百分点；n = 3；条 = 均值 | 同上 |
| d | 成本 | `models.<m>.p50_ms_by_seed` | 每种子一个点 | ms，对数轴；batch 1 端到端；共享节点 | 同上 |
| e | 成本 | `training_cost_gpu_hours.{pure,gnn,f1,f2,f1_complete_parent_plus_fusion_path,f2_complete_parent_plus_fusion_path}` | 融合 = 父模型（pure + gnn）＋融合增量 | GPU·h；15 次成功运行之和 | 同上 |

- 来源状态：committed-file（汇总值）。锚点注明 `source_archive_reverified: false`、`raw_predictions_recomputed_this_review: false` —— 投稿前需从服务器归档重算。

### 当前图注

见 `F2/caption.md`（唯一权威版本）。

## F3 — 跨性质：纯决策模型的竞争力（H1）

- 问题：在 `expt_is_metal`、`glass`（组成）与 JARVIS MBJ、spillage（结构）上，决策模型相对廉价基线与同模态强基线处于什么位置？
- 面板：每任务一个小面板（2 × 2 或 1 × 4），横轴为模型，纵轴为该任务官方主指标（Matbench：ROC-AUC；JARVIS：ACC）。公开榜单最佳画成水平参考线并注明计分口径。
- 必须完整对比：所有预注册的固定模型都出现；若外折内选型导致不同折选中不同模型，单独标“选型流程”。
- 不跨任务混加指标，不画总分。
- 状态：planned，依赖阶段 C。

## F4 — 几何在什么性质上有用（核心图，H3）

- 问题：融合增益是否随性质对局域结构的依赖程度增加？
- 前提：**在看结果之前**写下性质的几何依赖排序及理由（例如：金属性、玻璃形成能力 ≈ 组成主导；MBJ 带隙、SOC spillage ≈ 更依赖几何）。[CHECK: 作者确认排序与依据，记录到 02_logic.md]
- 面板：
  - a：每个结构任务的 F1−pure、F1−GNN（同种子配对差值，点 + 分组 bootstrap 区间），按预设排序排列；包含 `mp_is_metal` 首批数据。
  - b：对照——参数量匹配分类头、错配／随机图（各自划分内构造）。增益若在错配图下消失，才支持“来自几何”。
  - c：换用 ALIGNN 作为 GNN 父模型后，增益方向是否保持。
- 结论边界：只有至少两个结构性质上一致的增益，才写“几何融合具有跨性质价值”（计划 §6.1）。
- 状态：planned，依赖阶段 D。

## F5 — 收益来源（机制）

- 面板：a 表示消融（组成文本／结构文本／图）；b 基础骨干＋普通分类头 vs 决策 checkpoint（区分语言预训练与决策训练）；c 训练量 1%、10%、100% 的学习曲线；d 多晶型材料（同组成、不同结构）上纯模型与 GNN 的错误互补。
- d 是最接近“物理洞见”的面板：错误集中在哪类结构或化学体系。
- 状态：planned，依赖阶段 E。

## F6 — 概率可靠性与筛选（H4）

- 面板：a 可靠性图（原始 vs 校准，等宽 15 箱）；b risk–coverage 曲线与 AURC，标注 50%／80%／90% 覆盖率下的错误率（阈值只在验证／cal 集确定）；c 组成 OOD 划分下的指标退化；d 保形预测：目标 90%／95% 与实际覆盖率、集合大小。
- 限制：保形保证只在 IID 交换性下成立；OOD 只报告实测覆盖。
- 状态：**blocked** —— 阶段一的 a/b 需要逐样本预测（`outputs/` 未在本仓库）；阶段二尚未产生。

## 共享样式（计划）

- 语义配色（与 logo 一致，需过色盲检查）：纯决策模型 = 靛蓝 #2B2D6E；融合 F1／F2 = 青绿 #14A3A3（F2 用浅色或斜线区分）；GNN = 中灰；廉价基线 = 浅灰；公开榜单 = 黑色虚线。新增决策模型在靛蓝色系内取不同明度，跨图固定。
- 字体：Helvetica/Arial，7–8 pt（APS 印刷尺寸）；面板标签小写粗体 a, b, c。
- 不确定度：n = 3 种子时画全部点，不把种子标准差画成置信区间；区间用按材料／组成分组的配对 bootstrap。

## 当前总结

- 已有草稿：F1 r1、F2 r1（待作者看稿）。
- 可立即动手：S1（数据审计已存在）。
- 待决：
  1. F2 保留为主图，还是在 F3/F4 完成后降为 SI 或并入 F4？
  2. H2（小模型降成本）单独成图，还是作为 F3 的成本面板？
  3. F4 的性质几何依赖排序与依据（需在看结果前预登记）。
  4. F1 示例材料：保留示意 NaCl，还是换成数据集中带 mp-id 的记录。
- Blocked：F6a/b 与 S2 需要服务器上的阶段一逐样本预测和逐折 CSV（`phase1_result_anchor.json` 中记录的 `summary.json`、`per_fold_seed.csv` 及其 SHA-256）。
- 主图／SI 重复：F2 与 F4a 都含 `mp_is_metal` 配对差值，最终只保留一处主图。
- 全序列审读、版面实测：尚未开始。
- 证据限制：所有阶段二图依赖尚未运行的实验；本大纲不代表任何结果。
