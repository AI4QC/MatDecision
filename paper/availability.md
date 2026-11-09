# Data and code availability（草稿）

更新：2026-11-10。依据 nature-data 的工作流起草：先把每个数据集归入一种公开途径，再写声明。PRX Intelligence 要求提供数据可用性声明；投稿前请再次核对 APS 的作者指南。`AUTHOR_INPUT_NEEDED` 标出的字段不得猜测填写。

## 1. 数据清单与公开途径

| 数据 | 支撑的内容 | 现在的位置 | 公开途径 | 待办 |
|---|---|---|---|---|
| JARVIS-DFT 快照（2025-09-24）及由其导出的 MBJ、spillage 分类数据，含划分与哈希 | 全部真实任务结果 | 仓库 `data/`；GitHub release `data-v2026.10.26` | 复用的公开数据，加上我们处理后的数据集 | 处理后的数据集存入可分配 DOI 的公开仓库（如 Zenodo、Figshare）；引用 JARVIS 原始出处 |
| 合成几何任务（α = 0、0.5、1；完整曲线 †） | II.B、II.C 的阳性对照 | 香港集群 `raw-data/data/synthetic-v1/` | 公开仓库 | 连同生成脚本和随机种子一起存档 |
| 253 个运行的逐样本预测、指标与时延记录；30 项干预结果 | 全部图表与统计 | 香港集群 `/HOME/shared/matdicision/phase3/report-20261109/raw-data/`；汇总 CSV 在 `reports/phase3_20261109/` | 公开仓库 | 打包上传；文件 SHA-256 已记录在 `model_runs.csv` 和 `mechanism_results.csv` |
| 各图的源数据 | 图 1–4、SI 图 | 尚未生成（计划放在 `paper/figures/source_data/`） | 随论文的补充材料 | 作图时生成 |
| 训练好的权重（融合头；微调后的语言模型与 GNN） | 复现 | 香港集群 | 公开仓库，或在许可不允许时说明限制 | 先确认 THIS-THAT 与 Qwen3.5-2B 派生权重能否再分发：`AUTHOR_INPUT_NEEDED` |
| 第一、二阶段的结果（SI 图 S12–S15） | SI | `docs/research/evidence/` | 随论文的补充材料，或与上一行一并存档 | — |

## 2. Data availability（可直接粘贴，替换占位符后使用）

> The JARVIS-DFT data used in this study are publicly available from the JARVIS database [ref: AUTHOR_INPUT_NEEDED, JARVIS citation and snapshot identifier]. The processed MBJ band-gap and spillage classification datasets, including the structure-grouped splits and their SHA-256 hashes, the synthetic geometry datasets, the per-material test predictions of all reported runs and the counterfactual-control outputs are available at [repository: AUTHOR_INPUT_NEEDED] under accession [DOI: AUTHOR_INPUT_NEEDED]. Source data for Figs. 1–4 and the Supplementary Figures are provided with this paper.

## 3. Code availability（可直接粘贴，替换占位符后使用）

> The code used to prepare the datasets, train and evaluate the models, run the counterfactual graph controls and compute the paired bootstrap statistics is available at [URL: AUTHOR_INPUT_NEEDED] and archived at [DOI: AUTHOR_INPUT_NEEDED] under the MIT licence; it includes our CGTNet implementation. Third-party models were used under their respective licences: THIS-THAT [ref and revision], Qwen3.5-2B [ref and revision], AtomNet [ref] and ALIGNN [ref].

## 4. 投稿前必须处理的风险

1. **许可证已定为 MIT**（2026-11-10，仓库根目录 `LICENSE`，含 `vendor/cgtnet/`）。**仓库目前仍是私有的**，公开时间（投稿时，还是先以 Zenodo 存档供审稿）：`AUTHOR_INPUT_NEEDED`。
2. **GitHub release 不是长期存档。** 数据和代码都应各存一份到能分配 DOI 的仓库，可以用 Zenodo 与 GitHub 的集成。
3. **第三方权重的再分发**：THIS-THAT 与 Qwen3.5-2B 派生权重能否公开，取决于各自的许可证。不能公开时，要写明原因，并给出用公开基础模型复现的完整脚本。
4. **CGTNet 是团队自己的工作**，在本仓库按 MIT 发布。它的来源项目 `matdata` 根目录仍是 CC BY-NC 4.0；如果论文也引用 `matdata`，两处许可证最好统一：`AUTHOR_INPUT_NEEDED`。
5. **数值一致性**：存档的逐样本预测必须和论文图表用的是同一批文件。用 `paired_bootstrap.py` 的准确率门槛和 SHA-256 核对，把核对记录 `*_gate.json` 一并存档。
6. **AI 工具使用声明**：PRX Intelligence 要求披露实质性的 AI 使用，需要单独写一段：`AUTHOR_INPUT_NEEDED`。

## 中文核对

- 数据和代码存放在哪个仓库，DOI 是什么？
- 仓库何时公开？（许可证已定为 MIT）
- 微调后的 THIS-THAT 与 Qwen3.5-2B 权重能否再分发？
- JARVIS 应当引用哪篇文献、标注哪个快照？
- AI 工具使用声明怎么写？
