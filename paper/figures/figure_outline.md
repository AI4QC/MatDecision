# 主图大纲

更新：2026-11-10。与 [../outline.md](../outline.md) v7 对应。绘图脚本放在 `python/`，共用样式 `python/figure_style.py`（APS 双栏尺寸）。主指标为 AUROC；误差线为**组级**配对 bootstrap 的 95% 置信区间（以划分的结构/组成组为单位重采样），三个种子共用同一组重采样；单个种子的值用小点叠加。每张图只论证一个结论，标题即结论句。

**数据状态**：
- **已有**：仓库 CSV 中已有数据，可以直接作图；
- **待算**：原始预测在原始数据副本中，需要先运行 `scripts/analysis/paired_bootstrap.py` 或其他分析脚本；
- **待补**：需要新的实验。

---

## 图 1. A nested information ladder and counterfactual graphs isolate composition, lattice and geometry

对应正文 II.A。类型：示意图为主的组合图，a 为主面板。现有草稿 `F1/F1_information.pdf`（2026-10-31）只含 C0–C2，需要更新。

| 面板 | 内容 | 数据来源 | 状态 |
|---|---|---|---|
| a | 各输入所含信息的矩阵：C0、C1、C2、C3、C1 加随机坐标；真实图、同组成错配图、保留组成去除几何的图。每格标注“包含 / 可推导 / 不含” | 输入模板定义 | 草稿需加 C3、长度匹配对照和两种反事实图 |
| b | 模型与输入的对应：D0、Qwen 分类头、Qwen 标签生成读取文本；CGTNet、AtomNet、ALIGNN 读取图；融合模型由冻结的两者经拼接头组合 | 模型配置 | 草稿已有，需补 AtomNet、ALIGNN |
| c | 输入审计：各模型在 C2 下实际接收到坐标的原子比例，按任务分列 | token 审计 | 待补（CPU） |

## 图 2. Language models use composition and lattice information but not atomic coordinates written as text

对应正文 II.B。类型：定量网格，a 为主面板。各级输入的 AUROC 绝对值与 a 中的差值重复，放进 SI（图 S1a）。

| 面板 | 内容 | 数据来源 | 状态 |
|---|---|---|---|
| a（主面板） | 配对差值森林图：C1−C0、C2−C1、C2 −（C1 加随机坐标）、C3−C1，三类文本模型 × 两个任务。灰带为事先登记的等效界限 | 组级配对 bootstrap；新增两级输入 | 前两列待算；后两列待补 |
| b | 合成任务的 α 曲线：D0 C0、三类文本模型（C2）、CGTNet、融合模型的 AUROC 随 α 变化。标注“阳性对照” | `synthetic_summary.csv`（α = 0、0.5、1）；完整曲线 | 三个点已有；完整曲线待补 |

图注须写明：合成任务改编自 Alampara 等人；其标签由原子间距离定义，图网络以距离为输入，因此只用作阳性对照。

## 图 3. Graph neural networks add material-specific geometry to the language model

对应正文 II.C。类型：定量网格，b 为主面板。

| 面板 | 内容 | 数据来源 | 状态 |
|---|---|---|---|
| a | 融合增益：三种 GNN × 两个任务，融合相对 D0 单独、融合相对 GNN 单独的 ΔAUROC | `main_model_summary.csv`；配对 bootstrap | 均值已有；区间待算 |
| b（主面板） | 反事实对照（主例 D0 + ALIGNN）：真实图、同组成错配图、保留组成去除几何的图、以错配图重新训练、参数量匹配纯文本头、概率集成，各自相对 D0 的 ΔAUROC | 新实验 | 待补 |
| c | 阳性对照：合成任务中，真实图、错配图、置零时融合模型的准确率，三个 α | `mechanism_results.csv` | 准确率已有；AUROC 待由逐样本预测重算 |

同组成多晶型对的区分准确率放进 SI（图 S2d）；若效应清楚，可升为本图的面板 d。

推理时干预在 CGTNet 融合上的现有结果放进 SI（图 S2b），不进主图：它是推理时的扰动，组成也随之改变，只能作为探索性证据。

数据完整性：面板 b 只能在有同组成供体的材料上计算。b 中所有组别（包括真实图和 D0 单独）都在同一子集上评估，图注写明子集的材料数和组数及其占测试集的比例；不能把子集上的反事实结果与全测试集上的融合增益直接相减。

## 图 4. Language models and graph networks contribute different levels of structural information, and their shares depend on the property

对应正文 II.D 和 II.E。类型：定量网格，a 为主面板。

| 面板 | 内容 | 数据来源 | 状态 |
|---|---|---|---|
| a（主面板） | 信息分解：MBJ 与 spillage 上，组成（C0 的 AUROC）、晶格（C1−C0）、几何（融合 − D0）的分段条形图，各段带区间 | 同一划分、同一种子的配对运行；组级配对 bootstrap | 均值已有；区间待算；多划分待补 |
| b | 语言模型提供了什么：GNN 单独、GNN 加 Magpie 组成与晶格特征、GNN 加 D0（融合）的 AUROC | 新实验 | 待补 |

数据完整性：分解中的三段必须来自同一划分、同一种子的配对运行。第三阶段的匹配运行（`*-match-c2-bs1-*`）与主表运行（`*-c1-r3*`）不同，作图前统一选用一套，并在图注说明。

低数据与 AUROC–时延不属于本图的结论，分别放进 SI 的图 S3a 和图 S3d，正文 II.F 用一段文字引用。

## 草稿处理

- `F1/F1_information.*` 和 `python/fig1_information.py`：保留，按上面的图 1 修改。
- `F2/F2_phase1.*` 和 `python/f2_phase1.py`：第一阶段 `mp_is_metal` 的结果，移入 SI（图 S5c），由五个面板压缩为两个。

## 导出约定（APS）

- 尺寸：单栏宽 86 mm，双栏宽 178 mm（与 `figure_style.py` 一致）；图 1、3、4 用双栏，图 2 视面板数决定。以 APS 当期作者指南为准。
- 矢量 PDF，字体嵌入（TrueType / Type 42），文字可编辑；字号沿用 `python/figure_style.py`（正文 6.5 pt，最小 5.5 pt），在最终尺寸下检查可读性。
- 每个面板的源数据单独存为 CSV，文件名与面板编号对应。
- 图注写明：n（材料数与组数）、种子数、误差线定义（组级 bootstrap 95% 区间）、主指标与是否校准。
- 提交前运行 nature-figure 的 `validate_figure.py`，并在最终尺寸下目视检查。

## 作图约定

- 颜色固定：D0、Qwen 分类头、Qwen 标签生成、CGTNet、AtomNet、ALIGNN、融合模型各一种颜色，全文一致。
- 任务固定顺序：MBJ 在前，spillage 在后。
- 每张图的源数据单独保存为 CSV，放在 `figures/source_data/`，作图脚本只读这些 CSV。
- 二分类的单一温度缩放不改变置信度排序，所以 AUROC 一律用未校准概率计算，校准指标单独报告。
