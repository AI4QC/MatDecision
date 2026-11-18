<p align="center">
  <img src="assets/logo/matdecision-logo.png" alt="MatDecision logo" width="560">
</p>

# MatDecision

面向自有材料数据，研究 GNN 与开源决策模型能否兼顾性质分类精度、推理效率和可靠不确定性。目标训练设备按 **单卡 48GB 显存**规划；此前 24GB 的假设已更正。实验顺序是先测试纯决策模型，再研究 GNN 特征拼接和图 token 融合。

**当前状态（2026-11-10）：Phase 2 跨模型、跨任务结果与 Phase 3 的 LLM/GNN/融合对照报告已发布；当前使用已有结果开展论文写作，重点是决策模型用于材料性质预测，以及精度、效率和不确定性三个维度的表现。** [最新写作计划](docs/plans/2026-11-10-evidence-based-paper-writing.zh-CN.md)（[PDF](docs/plans/2026-11-10-evidence-based-paper-writing.zh-CN.pdf) / [HTML](docs/plans/2026-11-10-evidence-based-paper-writing.zh-CN.html)）、[Phase 2 报告](reports/phase2_20261030/phase2_report.pdf)、[Phase 3 报告](reports/phase3_20261109/README.md)。本轮写作计划不增加数据或训练任务。

[Slurm GPU 验证报告](reports/slurm_validation_2026-10-02.md) 记录作业号、实测显存和适用边界。

代码运行与交接见 [模型实现说明](docs/IMPLEMENTATION.zh-CN.md)。先运行 `python -m pytest -q` 和 `python scripts/smoke_pipeline.py` 验证环境；测试结果不是材料基准成绩。

## 研究路线

面向用户自有数据的性质预测，本项目检验三个相互关联的问题：开源决策模型能否以较低适配成本处理材料分类；GNN 提供的几何表示能否进一步提高准确率；类别概率经过校准后能否支持可靠的风险筛选。

| 阶段 | 方案 | 主要验证内容 |
|---|---|---|
| A | 纯决策模型，先零样本、再微调 | 对比公开基准精度及传统分类器，记录自身时延和适配成本 |
| B | GNN 向量拼接，再尝试图 token 融合 | 在相同数据划分和资源预算下检验几何信息的增益 |
| C | 概率校准、分布外测试与性质扩展 | 检验概率可靠性、风险筛选及跨任务可迁移性 |

类别概率是研究不确定性的起点，其可靠性需要校准和验证；GNN 也可以输出概率和构建不确定性估计。本项目的目标是同时改善准确率、效率和可靠性，具体收益以实验结果为准。

## 研究计划

- **[决策模型用于材料性质预测：最新论文写作计划](docs/plans/2026-11-10-evidence-based-paper-writing.zh-CN.md)**：[PDF](docs/plans/2026-11-10-evidence-based-paper-writing.zh-CN.pdf) / [HTML](docs/plans/2026-11-10-evidence-based-paper-writing.zh-CN.html)。从 MatterChat 等 LLM 材料预测工作的背景出发，突出通用决策模型的材料域应用、纯模型与 GNN 融合，以及精度、效率和不确定性；附[三维性能证据](docs/research/evidence/2026-11-10/three-objective-summary.csv)和[新颖性检索记录](docs/research/evidence/2026-11-10/decision-model-novelty-check.md)。
- [坐标信息与 GNN 互补性：当前进度及下一步计划](docs/plans/2026-10-30-coordinate-information-and-gnn-complementarity.zh-CN.md)：[PDF](docs/plans/2026-10-30-coordinate-information-and-gnn-complementarity.zh-CN.pdf) / [HTML](docs/plans/2026-10-30-coordinate-information-and-gnn-complementarity.zh-CN.html)。包含 NCS 全文解读、无/有逐原子坐标的决策模型对照、匹配 LLM、GNN/F1 和 MatText 格式实验，按优先级及 48GB 预算安排。
- [MatText 接入与数据导出](docs/MATTEXT.zh-CN.md)：固定上游版本，支持五种表示，保留 ID/标签/划分并记录哈希；提供独立 CPU 环境、真实包集成测试和六条 JARVIS 样本的可复现转换记录。
- [最新决策模型调研](docs/research/2026-10-26-decision-model-landscape.zh-CN.md)：[PDF](docs/research/2026-10-26-decision-model-landscape.zh-CN.pdf) / [HTML](docs/research/2026-10-26-decision-model-landscape.zh-CN.html)，13 个家族、24 个权重仓库，按 48GB 显存评估。
- [下一阶段计划](docs/plans/2026-10-26-next-phase-material-decisions.zh-CN.md)：[PDF](docs/plans/2026-10-26-next-phase-material-decisions.zh-CN.pdf) / [HTML](docs/plans/2026-10-26-next-phase-material-decisions.zh-CN.html)，先比较纯决策模型，再做跨任务及 GNN 融合。
- [新数据包说明](data/PHASE2_DATA.zh-CN.md)：100 个数据／缓存文件的完整清单、官方协议、结构绑定与恢复方法；附件见 [data-v2026.10.26](https://github.com/AI4QC/matdicision/releases/tag/data-v2026.10.26)。

当前论文写作以 2026-11-10 计划为准；早期计划保留研究背景、文献记录和实验设计历史，硬件预算已统一更正为单卡 48GB。

- [计划 Markdown](docs/plans/2026-09-29-crystal-decision-models.zh-CN.md)
- [计划 PDF](docs/plans/2026-09-29-crystal-decision-models.zh-CN.pdf)
- [计划 HTML](docs/plans/2026-09-29-crystal-decision-models.zh-CN.html)
- [首期模型调研（包含已更正的硬件假设）](docs/research/2026-09-29-decision-models-crystal-feasibility.zh-CN.md)
- [MatterChat 全文阅读与研究定位](docs/research/2026-09-29-matterchat-reading-notes.zh-CN.md)

## GNN 对照与公开成绩

计划 4.2 节已列出具体对照模型，以及 **Matbench 全部 13 个任务的官方逐任务最佳成绩、JARVIS 官方分类记录和 10 个模型的文献 MAE 表**（2026-09-30 核对）。公开精度直接引用已有可靠记录，本地实验补充同机效率、概率校准与新增任务结果。

| 本地对照 | 用途 |
|---|---|
| CGCNN | Matbench 金属性官方领先分类器 |
| ALIGNN | JARVIS 分类基准及第二个融合骨干 |
| CGTNet-R | 与 F1/F2 共用骨干，检验融合本身的增益 |
| AtomNet（Simply） | 正式结果中的近期强 GNN 对照 |

先完成 Matbench 金属性、JARVIS OPT 和 MBJ 官方二分类，再扩展到自有大快照和 MBJ 四档任务。[完整计划与表格](docs/plans/2026-09-29-crystal-decision-models.zh-CN.md)、[成绩与来源快照](docs/research/evidence/2026-09-30/gnn_benchmark_records.json)、[Matbench 最佳记录 CSV](docs/research/evidence/2026-09-30/matbench_official_best.csv)。

## 获取项目与数据

```bash
git clone https://github.com/AI4QC/matdicision.git
cd matdicision
```

数据包包含 Matbench v0.1 全部 13 个任务、JARVIS DFT 快照、5 个 Matbench Discovery 数据文件，以及 9 个结构任务的已有图缓存和折划分。共 82 个数据与缓存文件，解包后约 1.87 GiB；来源、相对路径、大小和 SHA-256 见 [数据清单](data/manifest.json)。

完整数据以两个附件放在 [数据 Release](https://github.com/AI4QC/matdicision/releases/tag/data-v2026.09.29)，Git 保存清单与来源。以下命令在新克隆的仓库根目录运行；访问私有仓库需先使用有权限的 GitHub 账号登录 `gh`。

```bash
mkdir -p artifacts/downloads
gh release download data-v2026.09.29 --repo AI4QC/matdicision \
  --dir artifacts/downloads \
  --pattern 'matdecision-*-data-2026-09-29.tar.gz' --pattern SHA256SUMS
(cd artifacts/downloads && sha256sum -c SHA256SUMS)
tar --keep-old-files -xzf artifacts/downloads/matdecision-raw-data-2026-09-29.tar.gz
tar --keep-old-files -xzf artifacts/downloads/matdecision-prepared-data-2026-09-29.tar.gz
python scripts/manage_data.py verify --all
```

数据使用普通文件副本，不依赖项目外的目录、符号链接或硬链接。已有原始文件未改动。四个此前缺少的组成任务从官方 registry 指向的来源补齐，按官方 SHA-256 校验。若工作区已有数据，直接运行校验即可，无需重新解包。

也可以从上游恢复原始数据：

```bash
python scripts/manage_data.py fetch
# 也可仅恢复首轮需要的数据组：
python scripts/manage_data.py fetch --group matbench
python scripts/manage_data.py fetch --group jarvis
```

恢复命令依照固定 URL 和校验值下载，不覆盖不匹配的现有文件。图缓存是可选加速材料，通过上述 Release 附件交付；其来源参数和折信息已保留。现有折内验证集不能替代正式研究所需的独立校准集。详见 [数据说明](data/README.md)。

## 文档导出

使用 Python 3.11：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-docs.txt
python scripts/export_plan.py docs/plans/2026-09-29-crystal-decision-models.zh-CN.md
```

PDF 使用 WeasyPrint，运行环境需要其系统依赖与中文字体，例如 Noto Sans CJK SC。HTML 内嵌样式和流程图，可以离线阅读。PDF 文本与文件链接均使用可移植路径。

在同一文档环境重建 2026-10-30 坐标/MatText 计划：`python scripts/export_geometry_plan.py`。此入口的样式、目录和分页随仓库提供，不依赖外部临时文件。

## 目录

```text
configs/data/          数据入口配置
data/manifest.json     数据来源、大小和 SHA-256
data/metadata/         数据 registry 与检查记录
data/raw/              原始数据副本（不进入 Git）
data/prepared/         图缓存和现有折数据（不进入 Git）
docs/plans/            Markdown / PDF / HTML 计划
docs/research/         文献、调研及证据
scripts/               数据校验、下载与文档导出
vendor/cgtnet/         GNN 适配器开发所需的参考源码
```

`src/matdecision` 提供分类数据准备、训练、校准、预测及计时入口，`configs/experiments` 包含四条模型路径。`vendor/cgtnet` 来源快照通过只读适配器接入，训练依赖、MatText 预处理与文档导出环境分开处理。首期金属性训练与 F1/F2 融合已有完整结果；Phase 2 的跨任务结果和待完成项见 2026-10-30 进度核查。本仓库的代码（含 `vendor/cgtnet/`）按 [MIT 许可](LICENSE) 发布。第三方数据、论文和模型权重保留各自来源及许可。

模型、任务、数据和校准等扩展通过公共接口与注册表接入，详见 [接口与兼容性说明](docs/INTERFACES.zh-CN.md) 和 [独立扩展示例](examples/extension_demo.py)。旧配置与 v1 checkpoint 保留读取支持，新 checkpoint 写入 v2 并校验组件 API 版本。
