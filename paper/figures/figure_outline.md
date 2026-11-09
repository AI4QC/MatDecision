# 主图大纲

更新：2026-11-10。与 [../outline.md](../outline.md) v6 对应。绘图脚本放在 `python/`，共用样式 `python/figure_style.py`（APS 双栏尺寸）。主指标为 AUROC；误差线为样本级配对 bootstrap 的 95% 置信区间，三个种子共用同一组重采样；单个种子的值用小点叠加。

**数据状态**：
- **已有**：仓库 CSV 中已有数据，可以直接作图；
- **待算**：原始预测在香港集群上，需要先运行 `scripts/analysis/paired_bootstrap.py` 或其他分析脚本；
- **待补**：需要新的实验。

---

## 图 1. A nested information ladder and counterfactual graphs isolate composition, lattice and geometry

对应正文 II.A。现有草稿 `F1/F1_information.pdf`（2026-10-31）只含 C0–C2，需要更新。

| 面板 | 内容 | 数据来源 | 状态 |
|---|---|---|---|
| a | 各输入所含信息的矩阵：C0、C1、C2、C3、C1 加随机坐标；真实图、同组成错配图、保留组成去除几何的图。每格标注“包含 / 可推导 / 不含” | 输入模板定义 | 草稿需加 C3、长度匹配对照和两种反事实图 |
| b | 模型与输入的对应：D0、Qwen 分类头、Qwen 标签生成读取文本；CGTNet、AtomNet、ALIGNN 读取图；融合模型由冻结的两者经拼接头组合 | 模型配置 | 草稿已有，需补 AtomNet、ALIGNN |
| c | 输入审计：各模型在 C2 下实际接收到坐标的原子比例，按任务分列 | token 审计 | 待补（CPU） |

## 图 2. Language models use composition and lattice information but not atomic coordinates written as text

对应正文 II.B。

| 面板 | 内容 | 数据来源 | 状态 |
|---|---|---|---|
| a | 信息阶梯：三类文本模型在两个任务上 C0、C1、C2 的 AUROC，同一模型的点用线相连 | `information_paired_seeds.csv` 中的运行，及 `model_runs.csv` | 均值已有；区间待算 |
| b | 配对差值森林图：C1−C0、C2−C1；C2 −（C1 加随机坐标）；C3−C1。灰带为事先确定的等效界限 | 配对 bootstrap；新增两级输入 | 前两列待算；后两列待补 |
| c | 合成任务的 α 曲线：文本模型（C2）、CGTNet、融合模型的准确率随 α 变化。标注“阳性对照” | `synthetic_summary.csv`（α = 0、0.5、1）；完整曲线 | 三个点已有；完整曲线待补 |

图注须写明：合成任务改编自 Alampara 等人；其标签由原子间距离定义，图网络以距离为输入，因此只用作阳性对照。

## 图 3. Graph neural networks add material-specific geometry to the language model

对应正文 II.C 和 II.D。

| 面板 | 内容 | 数据来源 | 状态 |
|---|---|---|---|
| a | 融合增益：三种 GNN × 两个任务，融合相对 D0 单独、融合相对 GNN 单独的 ΔAUROC | `main_model_summary.csv`；配对 bootstrap | 均值已有；区间待算 |
| b | 反事实对照（主例 D0 + ALIGNN）：真实图、同组成错配图、保留组成去除几何的图、以错配图重新训练、参数量匹配纯文本头、概率集成，各自相对 D0 的 ΔAUROC | 新实验 | 待补 |
| c | 阳性对照：合成任务中，真实图、错配图、置零时融合模型的准确率，三个 α | `mechanism_results.csv` | 已有 |
| d | 语言模型的贡献：GNN 单独、GNN 加 Magpie 组成与晶格特征、GNN 加 D0（融合）的 AUROC | 新实验 | 待补 |

推理时干预在 CGTNet 融合上的现有结果放进 SI（图 S5），不进主图：它是推理时的扰动，组成也随之改变，只能作为探索性证据。

## 图 4. Property dependence of information contributions and practical trade-offs

对应正文 II.E 和 II.F。

| 面板 | 内容 | 数据来源 | 状态 |
|---|---|---|---|
| a | 信息分解：MBJ 与 spillage 上，组成（C0 的 AUROC）、晶格（C1−C0）、几何（融合 − D0）的堆叠条形图，带区间 | 配对运行；配对 bootstrap | 均值已有；区间待算；多划分待补 |
| b | 低数据：训练集占 1%、10%、100% 时，D0、Qwen 两种模型、CGTNet、融合模型的 AUROC；种子间标准差用误差线 | `lowdata_summary.csv`、`main_model_summary.csv` | 一个划分已有；多划分待补 |
| c | AUROC 与推理时延（p50，对数轴）：全部模型，两个任务 | `main_model_summary.csv` | 已有；同一设备重测待补 |

## 草稿处理

- `F1/F1_information.*` 和 `python/fig1_information.py`：保留，按上面的图 1 修改。
- `F2/F2_phase1.*` 和 `python/f2_phase1.py`：第一阶段 `mp_is_metal` 的结果，移入 SI（图 S15）。

## 作图约定

- 颜色固定：D0、Qwen 分类头、Qwen 标签生成、CGTNet、AtomNet、ALIGNN、融合模型各一种颜色，全文一致。
- 任务固定顺序：MBJ 在前，spillage 在后。
- 每张图的源数据单独保存为 CSV，放在 `figures/source_data/`，作图脚本只读这些 CSV。
- 二分类的单一温度缩放不改变置信度排序，所以 AUROC 一律用未校准概率计算，校准指标单独报告。
