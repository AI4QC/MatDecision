# 模型实现与运行交接

已追加 [Slurm 真实权重／真实晶体 GPU 工程验证](../reports/slurm_validation_2026-10-02.md)：四条路径均成功，实际显卡为 48 GiB 级别 RTX 4090，非正式性能基准。

本次目标是首轮**分类**代码：纯 THIS/THAT 决策模型、独立 CGTNet-R、F1 隐藏向量拼接、F2 图 token 融合。服务器正式训练、五折三种子成绩和 4090 性能不是本地代码测试的产物。连续性质回归不在这一版接口内。

## 实现范围

- `pure`：组成／紧凑晶体描述／完整分数坐标 → THIS/THAT 最后答案位置隐藏状态 → 候选 A/B/… token 的输出权重 → restricted softmax。使用发布权重原有读出，不另用随机分类头冒充预训练决策模型。支持零样本（epochs=0）和 LoRA。
- `gnn`：原样复用 `vendor/cgtnet` 中 CGTNet-R 的 `encode`，平均池化后接独立分类头。参考回归 readout 不参与分类；参考源码未修改。
- `f1`：两侧表示各自 LayerNorm／投影后拼接，用新分类头训练；默认冻结已适配的纯模型和本折 GNN。当前逐批前向，没有宣称已实现离线 embedding 缓存加速。
- `f2`：QueryPool 对节点集合做注意力池化，得到 8 个图 token，投影至语言隐藏维度并前置到输入。同步调整 attention mask 和答案位置。默认冻结两侧模型训练连接器；设置 `freeze_decision: false` 可继续训练已配置的 LoRA。
- 训练按验证 NLL 选 checkpoint；独立 `evaluate` 命令只在 cal 拟合温度，再导出 cal/test 原始和校准概率。指标含 ACC、balanced accuracy、macro-F1、ROC-AUC、PR-AUC、NLL、Brier、ECE、混淆矩阵及按置信度并列组计算的 risk–coverage。缺少类别时 AUC 为 null。
- 单问题一行，标签不写入提示词；材料 ID 仅用于对齐。prompt 超长直接报错，没有静默截断。

## 环境

在完整仓库中做 editable 安装，GNN 适配器需要仓库内的 vendor 目录；当前不提供脱离仓库的独立 wheel。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# 目标服务器 CUDA 12.4 示例；按实际驱动选择 PyTorch 官方支持的组合。
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install torch-scatter -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
python -m pip install -e '.[llm,test]'
python -m pip check
```

本地验证用 PyTorch 2.6.0+cpu、torch-scatter 2.1.2+pt26cpu、Transformers 5.18.0、PEFT 0.21.2。CPU 用对应 `cpu` wheel 索引，不能在 GPU 服务器直接照搬 CPU lock。精确 CPU 包清单见 `requirements-tested-cpu.txt`。系统缺少 venv/ensurepip 时应先准备可用 Python 环境；不修改集群系统 Python。

模型固定到 `flock-io/this-that-model-1.0` revision `3d927195c4f9845efe66c5715883a7a0f42b1239`。加载器不允许浮动 revision，也不启用 remote code。首次真实运行会通过 Hugging Face 下载权重和 tokenizer；本地测试不下载完整权重。1.2 可另复制配置并使用仓库身份快照中的对应 revision，结果单列。

LoRA 目标覆盖普通 attention 和 linear attention 的实际线性模块，运行时验证模块存在。仅计算候选 logits，不生成全词表 logits。checkpoint 保存 LoRA、候选读出权重、完整 GNN 和连接器；冻结语言权重通过固定 revision 恢复。离线服务器需提前缓存该 revision。checkpoint 可重载预测／用于融合初始化；**这一版不支持恢复 optimizer/RNG 后无缝续训**，不要把重启训练当作精确 resume。

## 数据契约与准备

每个数据目录包含 `task.json`、`rows.jsonl`、`split.json`。一行一个材料：

```json
{"id":"sample-1","group":"audited-structure-group","label":0,"structure":{"@module":"pymatgen.core.structure","@class":"Structure","lattice":{},"sites":[]}}
```

上例仅说明字段；`structure` 必须是完整有效的 `Structure.as_dict()`。只有组成时改为 `"composition":"NaCl"`，删除 structure，使用 pure＋composition 表示；融合不会构造伪晶体图。id/group 都不进入模型输入。训练行必须有整数 label；缺失／非法标签拒绝。预测新材料时允许没有 label/group。

`task.json` 包含 id、target_kind=classification、question、按标签整数顺序排列的 classes。已有任务模板在 `configs/tasks/`。split 四个字段 train/val/cal/test 都是 ID 列表，必须非空、无交集、覆盖全部行；同一个 group 不允许跨集合。模型、数据行、划分、任务、表示版本均有身份记录，融合初始化检查三项数据身份一致。

从仓库 Release 或 `scripts/manage_data.py` 恢复数据后，首轮可先建立**自定义组成分组**开发划分：

```bash
python -m matdecision.prepare \
  --format matbench \
  --source data/raw/matbench/matbench_mp_is_metal.json.gz \
  --task configs/tasks/mb_mp_is_metal.json \
  --output artifacts/datasets/mb_mp_is_metal/fold0
```

注意：此默认划分是 custom_group_holdout，**不是 Matbench 官方五折**。正式比较需提供固定版本的官方 `matbench_v0.1_validation.json`，并加：

```text
--official-splits PATH_TO_OFFICIAL_VALIDATION_JSON
--fold 0
--expected-sha256 SOURCE_HASH_FROM_DATA_MANIFEST
--group-mode structure-match
```

程序读取官方 train/test ID，保持外部 test 不变，在官方 train 内按 group 划出 val/cal。材料 ID 按 Matbench 官方加载器的原始行序和补零规则生成。StructureMatcher 使用 ltol=0.2、stol=0.3、angle_tol=5，进行 primitive-cell reduction 和 scale matching，参数写入审计。若已识别的重复结构跨官方外折，程序报错；不得自行移动官方测试样本后继续称为官方结果。默认组成分组更加保守，可用于组成泛化实验，但不等同于官方协议。结构匹配成本应计入准备成本；匹配组也不是对所有可能结构等价关系的数学证明。

JARVIS 新快照支持 `jv_opt_gap_zero` 和 `jv_mbj_gap_bins`：

```bash
python -m matdecision.prepare \
  --format jarvis --source data/raw/jarvis/jdft_3d-9-24-2025.json.zip \
  --task configs/tasks/jv_mbj_gap_bins.json \
  --output artifacts/datasets/jv_mbj_gap_bins
```

缺失、非有限、负带隙列入 excluded；零带隙保留为独立类别，1/3 eV 边界不重叠。**历史 JARVIS 官方分类标签与对应结构版本的自动导入仍未实现**：当前 snapshot 导入器明确拒绝官方模式。只有完成历史结构／ID／标签核对后，才能提供符合相同 JSONL＋split 契约的官方数据集；不得用快照重新阈值化替代原官方标签。

图采用 cutoff 内全部周期邻居，包括非零周期自映像；不做依赖原子序号的邻居截断。超过单图／单批节点边预算时报错。已有 NPZ 图缓存尚未直接复用，避免混用未核对的邻居协议。

## 训练顺序与命令

所有命令在仓库根目录执行。配置中的路径相对于当前目录，迁移机器时先调整 `data_dir` 及 checkpoint 路径。output 必须是新目录，已有结果不会被覆盖。

```bash
# 阶段 A：纯决策模型（默认单卡 LoRA）
python -m matdecision.train --config configs/experiments/d1_pure_decision.yaml --output outputs/d1
# 同一划分的独立 GNN
python -m matdecision.train --config configs/experiments/b2_cgtnet.yaml --output outputs/b2
# 在前两者完成后运行融合
python -m matdecision.train --config configs/experiments/f1_concat.yaml --output outputs/f1
python -m matdecision.train --config configs/experiments/f2_graph_tokens.yaml --output outputs/f2
```

默认训练入口是单进程、单设备，绝不自动提交作业。初次接真实权重应复制配置，把 `train.max_steps` 设成例如 2/200，先检查完整 optimizer step 和显存；这些试跑输出不能冒充收敛结果。`epochs: 0` 保存零样本模型，不使用 train 标签优化。train.batch_size 是材料数；累积梯度按实际样本数归一化，包含不足整批的末尾。

F1/F2 指向 `outputs/b2/best.pt` 与 `outputs/d1/best.pt`。模型维度、GNN cutoff、任务及划分不匹配会报错。要做五折／多种子时，分别准备数据目录和配置，并把两个来源 checkpoint 指向对应运行；这一版不自动批量提交五折任务。

产物：best.pt、run.json、history.json、first_step_gradients.json、training_profile.json。run.json 记录配置、类别顺序、可训练参数名、代码 revision、dirty 状态、源码内容 hash、数据／split hash 和环境。训练 profile 记录训练＋验证＋保存耗时、optimizer step 数、实际 GPU allocated/reserved 峰值；不包括权重加载、最终校准和测试。

## 最终评测、新材料预测与速度

```bash
# 选定配置后执行；不要反复根据 test 选超参数
python -m matdecision.evaluate --checkpoint outputs/d1/best.pt --device cuda:0 --output outputs/d1-evaluation
# 其余模型同样运行，使用各自 checkpoint/输出目录
python -m matdecision.predict --checkpoint outputs/d1/best.pt \
  --calibration outputs/d1-evaluation/calibration.json \
  --input new_materials.jsonl --output outputs/new_predictions.jsonl --device cuda:0
python -m matdecision.benchmark --checkpoint outputs/d1/best.pt \
  --device cuda:0 --samples 1000 --output outputs/d1-latency.json
```

evaluate 的温度只拟合 cal，并绑定 checkpoint SHA-256。Brier 使用逐样本所有类别平方误差之和的均值，二分类数值是正类单列 Brier 的两倍。ECE 用 15 个等宽置信度区间。evaluate 与 predict 的逐样本输出字段含义一致：`probabilities` 为原始概率，`calibrated_probabilities` 为校准后概率，`prediction` 取校准后概率的最大类。输出的熵／1−max(p) 只是待验证的分类不确定性分数，不是回归误差条，也没有分解 epistemic/aleatoric uncertainty。

benchmark 测 batch=1，覆盖文本生成、分词、构图、模型前向和概率传回 CPU；预热后用不同测试样本计时，CUDA 同步，报告 p50/p95 与吞吐。要求至少指定数量的独立样本，不重复一条材料凑满 1000。当前没有缓存流程对照或专用 GNN ensemble／MatterChat 同机比较，因此不能声称比它们更快。

## 本地验证与尚未验证项

```bash
python -m pytest -q
python scripts/smoke_pipeline.py --output artifacts/smoke
```

smoke 使用人工晶体和 `tiny_test` 随机骨干，只验证程序；synthetic label 与 group 刻意为测试分配，不代表真实结构去重或科学数据划分。它会依次运行 pure/gnn/f1/f2、加载同划分 checkpoint、重载评测和独立校准。不能把这些随机模型的指标拿去汇总研究结果。

测试覆盖标签边界、已知组泄漏、官方 test 保持、输入白名单、周期自映像、padding、概率归一化、F2 梯度经过冻结骨干、旋转／周期平移／原子置换／等价超胞、保存重载、温度拟合及指标定义。另用 Transformers 的真实 Qwen3.5 混合注意力类和微型随机配置验证 LoRA、padding 和输入 embedding 梯度，不下载 1.88B 权重。

Slurm 补充测试已验证真实权重／tokenizer 加载、BF16 和参考 CUDA 计算路径，以及小型真实子集的完整训练步、保存恢复、校准和训练显存。仍需验证：与上游接口的逐数值对齐、优化内核、真实数据全量审计、24 GiB 卡、长输入／大图压力、收敛质量、五折／多种子、提示词／候选顺序敏感性、跨任务重叠、校准的外部分布有效性。本版没有 Laya/Kev、ALIGNN/CGCNN/AtomNet、LightGBM、保形预测或回归实现；它们仍是后续研究计划中的对照与扩展。

## 上游依据

- [THIS/THAT prompt，固定源码 revision](https://github.com/FLock-io/this-that-model/blob/6af11c63c8bb260aa4bed2b7717f33f25decd16e/thisthat/prompt.py)：单问题 state_first 格式；本实现改为长度超限显式报错。
- [THIS/THAT torch backend，同一 revision](https://github.com/FLock-io/this-that-model/blob/6af11c63c8bb260aa4bed2b7717f33f25decd16e/thisthat/backends/torch_backend.py)：答案位置隐藏状态乘候选输出权重；本实现保留 Tensor 梯度。
- [固定权重 config](https://huggingface.co/flock-io/this-that-model-1.0/blob/3d927195c4f9845efe66c5715883a7a0f42b1239/config.json)：Qwen3.5 混合骨干及配置身份。
- [Matbench data_ops](https://github.com/materialsproject/matbench/blob/main/matbench/data_ops.py)：官方 ID 的原始行序与格式。运行时官方 validation 文件另记录 SHA-256。

THIS/THAT 上游代码／权重使用其 MIT 许可；CGTNet 参考代码沿用 vendor 内来源许可与 manifest。未改写第三方授权范围。
