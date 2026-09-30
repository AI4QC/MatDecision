# MatDecision

面向自有材料数据，研究 GNN 与开源决策模型能否兼顾性质分类精度、推理效率和可靠不确定性。目标训练设备为 RTX 4090 24GB；实验顺序是先测试纯决策模型，再研究 GNN 特征拼接和图 token 融合。

**当前状态：研究计划、文献调研、数据副本与仓库工具已准备；材料模型的训练、融合实现和性能验证尚未开展。**

## 研究路线

面向用户自有数据的性质预测，本项目检验三个相互关联的问题：开源决策模型能否以较低适配成本处理材料分类；GNN 提供的几何表示能否进一步提高准确率；类别概率经过校准后能否支持可靠的风险筛选。

| 阶段 | 方案 | 主要验证内容 |
|---|---|---|
| A | 纯决策模型，先零样本、再微调 | 对比公开基准精度及传统分类器，记录自身时延和适配成本 |
| B | GNN 向量拼接，再尝试图 token 融合 | 在相同数据划分和资源预算下检验几何信息的增益 |
| C | 概率校准、分布外测试与性质扩展 | 检验概率可靠性、风险筛选及跨任务可迁移性 |

类别概率是研究不确定性的起点，其可靠性需要校准和验证；GNN 也可以输出概率和构建不确定性估计。本项目的目标是同时改善准确率、效率和可靠性，具体收益以实验结果为准。

## 研究计划

- [计划 Markdown](docs/plans/2026-09-29-crystal-decision-models.zh-CN.md)
- [计划 PDF](docs/plans/2026-09-29-crystal-decision-models.zh-CN.pdf)
- [计划 HTML](docs/plans/2026-09-29-crystal-decision-models.zh-CN.html)
- [模型与 24GB 显存可行性调研](docs/research/2026-09-29-decision-models-crystal-feasibility.zh-CN.md)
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

计划中的模型训练入口和实验配置多数仍是待实现接口。`vendor/cgtnet` 是来源代码快照，尚未与决策模型集成；其依赖环境与文档导出环境分开处理。第三方代码、论文、数据和模型保留各自来源及许可，本仓库未为它们重新授权。
