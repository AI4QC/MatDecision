[English](PHASE2_DATA.md) | 中文

# 下一阶段数据交付：2026-10-26

交付版本：[`data-v2026.10.26`](https://github.com/AI4QC/matdicision/releases/tag/data-v2026.10.26)。数据通过 GitHub Release 附件交付，Git 保存清单、审计和恢复脚本。没有启动模型训练。

本次完整清单包括 **100 个数据与缓存文件，合计 2,200,207,983 字节（约 2.05GiB）**。原有 82 个文件保持原内容；新增 8 个原始协议／快照文件和 10 个 JARVIS 绑定数据文件。所有路径均相对于仓库根目录，不依赖外部目录或符号链接。

## 已准备的内容

| 内容 | 文件／任务 | 用途 |
|---|---|---|
| Matbench v0.1 | 全部 13 个原始任务；新增完整官方五折协议 | 包括本轮实验金属性、玻璃形成能力及后续连续性质任务 |
| JARVIS 原始快照 | 2021-08-18、2022-12-12、2025-09-24 | 保留历史版本；五个分类任务均已完成 ID、结构和标签核对 |
| JARVIS 官方分类 | MBJ、spillage、`magmom_oszicar`、SLME、OPT | 固定官方 train/val/test ID 与原生 0/1 标签 |
| JARVIS 绑定数据 | 每个任务各有 `official`、`id_disjoint`，共 10 个 JSONL.gz | 结构、组成、标签和分区直接对应；全部使用明确固定的 2022 结构快照 |
| 原有辅助数据 | 5 个 Discovery 文件；9 个结构任务的 63 个缓存文件 | 完整复用此前交付，旧图缓存不自动成为本轮正式划分 |

清单：[phase2_manifest.json](phase2_manifest.json)。JARVIS 审计：[phase2_data_audit.json](metadata/phase2_data_audit.json)。Matbench 五折检查：[phase2_matbench_split_audit.json](metadata/phase2_matbench_split_audit.json)。Release 附件与哈希：[发布清单](releases/data-v2026.10.26.json)。

## 官方协议与重复 ID

上游官方标签和划分完整保留。表中“官方记录数”是三个分区记录数之和，不一定等于唯一材料数。

| 任务 | 官方 train / val / test | 唯一材料 ID | `id_disjoint` train / val / test | 移除位置与原因 |
|---|---|---:|---|---|
| MBJ | 14,535 / 1,817 / 1,815 | 18,166 | 14,534 / 1,817 / 1,815 | train 中 `JVASP-96735` 同时属于 test |
| spillage | 9,101 / 1,137 / 1,137 | 11,375 | 与官方相同 | 无跨分区 ID 重叠 |
| 磁矩 | 41,766 / 5,222 / 5,222 | 52,209 | 41,765 / 5,222 / 5,222 | train 中 `JVASP-113961` 同时属于 val |
| SLME | 7,250 / 906 / 906 | 9,061 | 7,249 / 906 / 906 | train 中 `JVASP-96735` 同时属于 val |
| OPT | 44,569 / 5,572 / 5,572 | 55,711 | 44,567 / 5,572 / 5,572 | train 中 `JVASP-113961`、`JVASP-116461` 同时属于 test |

所有重叠 ID 的标签一致。`id_disjoint` 保留测试集，优先级为 test、val、train，从较早训练分区移除重复；不修改原始文件，不将该版本冒充官方原版，也不声称已实现组成或结构 OOD。

三个历史快照都覆盖上述五个任务的全部 ID；旧快照共有 ID 的 `atoms` 内容哈希一致。2021 快照本身存在 5 个重复 ID、额外 11 行，重复项的结构相同；2022 和 2025 快照均为唯一 ID。绑定采用 2022 快照，以明确、可恢复的版本固定输入。此核对不代表已经证明每个历史榜单模型所用的输入文件完全一致。

官方标签与[上游阈值记录](https://github.com/usnistgov/jarvis_leaderboard/blob/57afc55f94c8a6f4562f73a3173968cd4b2f83b1/jarvis_leaderboard/contributions/alignn_model/transform_from_figshare.py)逐项一致：MBJ／OPT 为 `>0.01`，spillage 为 `>0.1`，`magmom_oszicar` 为 `>0.05`，SLME 为 `>10` 时为类 1。这里只验证标签语义，绑定文件直接复制官方标签。磁矩字段及其单位不能与 `magmom_outcar` 混用；spillage 阈值标签不能直接等同于严格的拓扑分类。

## 数据格式与训练边界

JARVIS 绑定文件位于 `data/prepared/phase2/jarvis/<property>/<variant>.jsonl.gz`。每行包含 `id`、`task`、`split`、`protocol_variant`、`formula`、`atoms`、`target`。模型输入仅使用组成和晶格、坐标、元素、坐标类型；不携带其他计算性质作为输入特征。

Matbench 压缩源文件保留原始行顺序、标签和结构；官方五折文件位于 `data/raw/matbench/protocols/matbench_v0.1_validation.json`。13 个任务均通过每折数量、train/test 互斥及外层 test 恰好覆盖一次的检查。正式导入须遵守 Matbench 的行序到 ID 映射，不能按组成重新排序。

本次交付到原始数据、官方外层协议与明确的结构绑定。内层 train/val/cal、组成分组 OOD、任务间去重及模型专用特征缓存，在实验启动前按计划冻结；现有图缓存不替代这些工作。

## 校验与恢复

在仓库根目录运行完整校验：

```bash
python scripts/manage_data.py verify --manifest data/phase2_manifest.json --all
```

已有旧数据的合作者只需补充新增附件；新工作区需下载三个数据附件。新增包和涵盖全部三个包的 `SHA256SUMS` 位于 `data-v2026.10.26`；两个内容未变的旧包直接复用 `data-v2026.09.29`，已逐一核对 GitHub 返回的 SHA-256，避免重复存储。

```bash
mkdir -p artifacts/downloads/phase2
gh release download data-v2026.10.26 --repo AI4QC/matdicision \
  --dir artifacts/downloads/phase2 --pattern '*.tar.gz' --pattern SHA256SUMS
gh release download data-v2026.09.29 --repo AI4QC/matdicision \
  --dir artifacts/downloads/phase2 --pattern 'matdecision-*-data-2026-09-29.tar.gz'
(cd artifacts/downloads/phase2 && sha256sum -c SHA256SUMS)
# 新克隆的空数据目录：
tar --keep-old-files -xzf artifacts/downloads/phase2/matdecision-raw-data-2026-09-29.tar.gz
tar --keep-old-files -xzf artifacts/downloads/phase2/matdecision-prepared-data-2026-09-29.tar.gz
tar --keep-old-files -xzf artifacts/downloads/phase2/matdecision-phase2-data-2026-10-26.tar.gz
python scripts/manage_data.py verify --manifest data/phase2_manifest.json --all
```

已有旧包的工作区不必重新下载旧附件，只补充并解压第三个附件；若已有新增数据，先校验，避免重复解包。三个附件分别覆盖旧 raw、旧 prepared、新增 phase2 内容，数据成员之间不重叠。`--keep-old-files` 会拒绝覆盖已有文件。

也可从固定上游恢复必要原始数据，再生成 JARVIS 绑定文件：

```bash
python scripts/manage_data.py fetch --manifest data/phase2_manifest.json --group matbench
python scripts/manage_data.py fetch --manifest data/phase2_manifest.json --group jarvis
python scripts/prepare_phase2_data.py
python scripts/manage_data.py verify --manifest data/phase2_manifest.json
```

旧 Discovery 与图缓存是可选扩展，完整 `--all` 校验需要两个旧附件。绑定脚本采用固定 gzip 元数据，重复运行应得到相同字节；若已有绑定文件与重新生成的内容不同，脚本报错并保留原文件。

## 来源、版本与许可

- Matbench：已有 [registry 快照](metadata/matminer_matbench_registry.json)；官方协议固定到 commit `936176db18ca4cd7b38cbd957c017a5bac770c6b`。各数据任务保留原上游来源与引用要求。
- JARVIS 原始结构：[Figshare 数据集](https://doi.org/10.6084/m9.figshare.6815699.v11)，该记录标注 CC BY 4.0；文件 ID、MD5 和 SHA-256 见完整清单。
- JARVIS 分类协议：[固定 benchmark 目录](https://github.com/usnistgov/jarvis_leaderboard/tree/57afc55f94c8a6f4562f73a3173968cd4b2f83b1/jarvis_leaderboard/benchmarks/AI/SinglePropertyClass)。原始 ZIP 字节不变。

新数据文件和准备脚本不包含模型权重、认证信息或机器绝对路径。此前数据 Release 不改动；本次新 Release 提供新增附件、完整校验值和两个旧附件的获取入口。
