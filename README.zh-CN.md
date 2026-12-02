[English](README.md) | 中文

<p align="center">
  <img src="assets/logo/matdecision-logo.png" alt="MatDecision logo" width="560">
</p>

# MatDecision

**用决策微调语言模型和晶体图神经网络做材料性质分类。**

MatDecision 研究语言模型与图神经网络（GNN）联合预测晶体性质时，两者各自贡献了什么。决策微调语言模型读取材料的文本描述，直接给出各类别的概率；周期 GNN 读取晶体图。本项目控制文本中包含的结构信息，并以不同方式融合两个模型，从而区分**组成**、**晶格**和**原子几何**三个层次的贡献，同时报告精度、校准后的不确定性和推理开销。

## 方法

**文本输入的信息阶梯。** 同一晶体按三个详细程度写成文本：

| 层级 | 表示 | 文本包含的信息 |
|---|---|---|
| C0 | `composition` | 元素比例 |
| C1 | `compact` | C0 加晶格长度与夹角、每原子体积、密度 |
| C2 | `coordinates` | C1 加全部原子的分数坐标 |

材料 ID、标签和来源文字不进入模型输入。

**模型。**

| 模式 | 模型 | 说明 |
|---|---|---|
| `pure` | 决策模型 | [THIS-THAT](https://huggingface.co/flock-io/this-that-model-1.0)，零样本或 LoRA 微调。从候选答案 token 上做受限 softmax 得到类别概率，保留预训练的决策读出，不另接随机初始化的分类头。 |
| `gnn` | CGTNet-R | 周期晶体图网络，使用截断半径内的全部周期邻居。 |
| `f1` | 拼接融合 | 拼接决策模型与 GNN 的隐藏向量后分类。 |
| `f2` | 图 token 融合 | GNN 节点表示经注意力池化成 8 个图 token，投影到语言模型隐藏维度后置于文本之前。 |

**评测。** 每次运行报告：
- 准确率和 AUROC；
- 温度缩放后的概率（温度只在独立校准集上拟合），以及 ECE、NLL 和 Brier 分数；
- batch=1 的时延与吞吐，覆盖文本生成、分词、构图和前向计算。

数据按组成或结构匹配分组划分，使近重复样本不会同时出现在训练集和测试集中。

## 主要结果

第三阶段在两个 JARVIS-DFT 二分类任务上比较各模型：MBJ 带隙和自旋轨道 spillage。语言模型输入均为 C1 表示。数值为同一测试划分上三个训练种子的均值。NLL 在温度缩放后计算；吞吐在 MBJ 任务上以 batch=1 测得。

| 模型 | MBJ AUROC | MBJ NLL | Spillage AUROC | Spillage NLL | 材料数 / 秒 |
|---|---:|---:|---:|---:|---:|
| THIS-THAT | 0.962 | 0.252 | 0.830 | 0.446 | 10.4 |
| CGTNet | 0.937 | 0.314 | 0.814 | 0.460 | 113.5 |
| AtomNet | 0.959 | 0.259 | 0.797 | 0.476 | 111.5 |
| ALIGNN | 0.950 | 0.278 | 0.834 | 0.439 | 29.4 |
| THIS-THAT + CGTNet | 0.963 | 0.245 | 0.836 | 0.443 | 9.2 |
| THIS-THAT + AtomNet | 0.970 | 0.222 | 0.836 | 0.440 | 9.6 |
| THIS-THAT + ALIGNN | 0.969 | 0.225 | 0.855 | 0.416 | 7.7 |

- **晶格有用，文本坐标没用。** 在 MBJ 上，加入晶格信息（C0 → C1）使决策模型的 AUROC 提高 0.010；再以文本形式加入原子坐标（C1 → C2）没有进一步提高。
- **融合有效。** 两个任务上，每个融合模型的 AUROC 都高于、NLL 都低于它的两个组成模型。
- **融合降低速度。** 单独的 GNN 比决策模型快 3–11 倍；融合模型的速度与决策模型相当。

完整结果见 [`reports/phase3_20261109/`](reports/phase3_20261109/README.md)：
- 完整表格和逐种子结果；
- 低数据量与合成几何任务实验；
- 30 项机制干预，例如把材料的图替换为另一个同组成材料的图；
- 基于 Qwen 的语言模型对照。

种子间标准差只反映同一划分上的训练波动，不是置信区间。

## 安装

需要 Python 3.11 或更高版本。CUDA 12.4 环境：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install torch-scatter -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
python -m pip install -e '.[llm,test]'
```

固定版本的环境见 `requirements-tested-cuda124.txt` 和 `requirements-tested-cpu.txt`。检查安装：

```bash
python -m pytest -q
python scripts/smoke_pipeline.py --output artifacts/smoke
```

smoke 测试用人工晶体和极小的随机骨干，端到端运行 `pure`、`gnn`、`f1` 和 `f2`。它只检查代码能否跑通，其指标没有意义。

## 数据

Git 只保存数据清单（[`data/manifest.json`](data/manifest.json)），包括来源 URL、文件大小和 SHA-256。数据文件本身以 Release 附件发布：
- Matbench v0.1 全部 13 个任务；
- JARVIS-DFT 快照；
- Matbench Discovery 文件；
- 可选的图缓存。

恢复并校验数据：

```bash
python scripts/manage_data.py fetch            # 从上游来源下载原始数据
python scripts/manage_data.py verify --all     # 按清单逐个校验文件
```

`fetch --group matbench` 或 `fetch --group jarvis` 只恢复对应子集。下载使用固定 URL 和校验值，不会覆盖校验不通过的已有文件。完整清单与 Release 附件见 [`data/README.md`](data/README.md)。

## 使用

所有命令在仓库根目录执行。

**1. 准备任务。** 把源数据转换为 JSONL 数据行、任务定义和 train/val/cal/test 划分。

```bash
python -m matdecision.prepare \
  --format jarvis --source data/raw/jarvis/jdft_3d-9-24-2025.json.zip \
  --task configs/tasks/jv_mbj_gap_bins.json \
  --output artifacts/datasets/jv_mbj_gap_bins
```

Matbench 使用 `--format matbench`，并同时指定 `--official-splits`、`--fold` 和 `--group-mode structure-match`。这样保持官方外层测试折不变，验证集和校准集从官方训练集内部划出。任务模板在 [`configs/tasks/`](configs/tasks/)。

**2. 训练。** 先在同一划分上训练决策模型和 GNN，再训练加载这两个 checkpoint 的融合模型。

```bash
python -m matdecision.train --config configs/experiments/d1_pure_decision.yaml --output outputs/d1
python -m matdecision.train --config configs/experiments/b2_cgtnet.yaml       --output outputs/b2
python -m matdecision.train --config configs/experiments/f1_concat.yaml       --output outputs/f1
python -m matdecision.train --config configs/experiments/f2_graph_tokens.yaml --output outputs/f2
```

每次运行写出 `best.pt` 和 `run.json`。`run.json` 记录配置、代码版本、数据与划分哈希以及运行环境。每次运行需要新的输出目录，已有结果不会被覆盖。

**3. 评测、预测和计时。**

```bash
python -m matdecision.evaluate --checkpoint outputs/d1/best.pt --device cuda:0 --output outputs/d1-eval
python -m matdecision.predict  --checkpoint outputs/d1/best.pt \
  --calibration outputs/d1-eval/calibration.json \
  --input new_materials.jsonl --output outputs/predictions.jsonl --device cuda:0
python -m matdecision.benchmark --checkpoint outputs/d1/best.pt --device cuda:0 --samples 1000 \
  --output outputs/d1-latency.json
```

`evaluate` 只在校准集上拟合温度。预测结果同时包含原始概率和校准后的概率。

输入格式、划分规则和 checkpoint 内容见 [`docs/IMPLEMENTATION.zh-CN.md`](docs/IMPLEMENTATION.zh-CN.md)。

## 扩展

模型、图编码器、文本表示、融合策略、数据来源、划分器和校准器都通过 [`src/matdecision/core/`](src/matdecision/core/) 中的公共接口注册。
- [`examples/extension_demo.py`](examples/extension_demo.py)：不修改包即可添加新组件的示例。
- [`docs/INTERFACES.zh-CN.md`](docs/INTERFACES.zh-CN.md)：接口与 checkpoint 兼容性说明。
- [`docs/MATTEXT.zh-CN.md`](docs/MATTEXT.zh-CN.md)：MatText 文本表示的导出。

## 目录结构

```text
src/matdecision/   核心包：数据准备、模型、训练、校准、评测
configs/           实验、任务和数据来源配置
scripts/           数据管理、验证与分析脚本
tests/             单元测试与集成测试
vendor/cgtnet/     图适配器使用的 CGTNet 源码快照
data/              数据清单与审计记录（原始数据不进入 Git）
reports/           第二、三阶段结果表与报告
paper/             论文大纲与作图脚本
docs/              实现与接口说明；docs/research/evidence 存放基准记录
```

## 许可

本仓库代码（含 `vendor/cgtnet/`）按 [MIT 许可](LICENSE) 发布。数据集、论文和模型权重保留各自的许可。
