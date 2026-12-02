[English](README.md) | 中文

# 数据目录

**2026-10-26 下一阶段交付：** 100 个数据／缓存文件，包括完整 Matbench、三个 JARVIS 快照、五个官方分类协议，以及保留官方划分和移除跨分区重复 ID 的两套结构绑定数据。附件见 [data-v2026.10.26](https://github.com/AI4QC/matdicision/releases/tag/data-v2026.10.26)；详见[数据交付说明](PHASE2_DATA.zh-CN.md)和[完整清单](phase2_manifest.json)。以下为仍然有效的首期数据说明。

所有清单路径以仓库根目录为基准。[sources.yaml](../configs/data/sources.yaml) 定义数据入口，[manifest.json](manifest.json) 记录每个文件的来源 URL、大小和 SHA-256。

| 内容 | 原始／缓存文件数 | 仓库位置 | 使用阶段 |
|---|---:|---|---|
| Matbench v0.1 全部任务 | 13 | `data/raw/matbench/` | 首批金属性及后续多性质实验 |
| JARVIS DFT 2025-09-24 快照 | 1 | `data/raw/jarvis/` | 首批带隙及后续 JARVIS 性质 |
| Matbench Discovery／WBM／MP 快照 | 5 | `data/raw/matbench_discovery/` | 独立的后续发现基准 |
| 9 个结构任务的图、5 折表及报告 | 63 | `data/prepared/` | 可选缓存，复用前核查协议 |

9 个已有 Matbench 结构数据、JARVIS、Discovery 和图缓存从现有数据源复制，二进制副本逐文件校验。Matbench 的四个组成任务 `expt_gap`、`expt_is_metal`、`glass`、`steels` 从 [matminer 数据 registry](https://github.com/hackingmaterials/matminer/blob/main/matminer/datasets/dataset_metadata.json) 指向的官方文件补齐；13 个 Matbench 压缩文件均与 registry 中的 SHA-256 匹配。registry 快照见 [metadata/matminer_matbench_registry.json](metadata/matminer_matbench_registry.json)。数据遵循各自上游来源的许可和引用要求。

准备报告中的路径已转换为仓库相对路径；原始报告哈希记录在清单的 `source_sha256` 中，当前报告哈希记录在 `sha256` 中。NPZ 和 Parquet 文件保持原内容。图缓存并不构成已经完成的泄漏审计，正式实验仍按计划建立独立校准和跨任务隔离。

```bash
python scripts/manage_data.py verify           # 原始数据
python scripts/manage_data.py verify --all     # 包括图缓存
python scripts/manage_data.py status --group prepared
```

脚本相对于自身位置解析仓库根目录，不依赖调用者的当前工作目录。默认 `fetch` 从上游恢复原始数据；不会尝试下载模型权重或启动训练。

全部原始数据与图缓存另以两个附件保存在 [数据 Release](https://github.com/AI4QC/matdicision/releases/tag/data-v2026.09.29)。附件只含清单中的数据文件，路径分别位于 `data/raw/` 与 `data/prepared/`，在仓库根目录解包即可。下载、归档校验与解包命令见 [项目 README](../README.md)。每个归档的 SHA-256 随 Release 的 `SHA256SUMS` 发布，解包后再运行上述逐文件校验。
