[English](INTERFACES.md) | 中文

# 接口、扩展与兼容性约定

本轮把模型和任务相关判断移到组件实现中。训练、评测、预测、计时通过公共接口调用组件；新增实现使用注册表接入，不需要在主循环中添加模型名称分支。当前公共接口 API 为 1，配置 schema 为 2，checkpoint 写入格式为 2。

## 扩展边界

公共基类和协议位于 `src/matdecision/core/interfaces.py`，注册表位于 `core/registry.py`。内置实现只在 `builtins.py` 集中装配。注册同名实现会报错，不会静默覆盖。

| 扩展点 | 契约 / 注册表 | 实现责任 |
|---|---|---|
| 完整模型 | `Predictor` / `MODELS` | forward、输入处理器、可选组件绑定及优化器参数组 |
| 决策骨干 | `DecisionEncoder` / `DECISION_ENCODERS` | tokenize、hidden、score、hidden_size，不要求暴露 tokenizer/backbone 属性 |
| 图骨干 | `GraphEncoder` / `GRAPH_ENCODERS` | 返回节点特征 `[N,D]` 和图特征 `[B,D]` |
| 融合 | `FusionStrategy` / `FUSIONS` | 初始化融合模块、forward、图输入与上下文长度声明 |
| 文本表示 | `Representation` / `REPRESENTATIONS` | 单样本转字符串、表示版本 |
| 图构建 | `GraphBuilder` / `GRAPH_BUILDERS` | 样本列表转图对象、构建器版本 |
| 输入批处理 | `InputProcessor` | 模型声明字段到处理器的映射，不得覆盖 ids/labels |
| 学习任务 | `TaskAdapter` / `TASKS` | 标签、输出维度、目标编码、损失、后处理、指标、预测记录 |
| 数据集 | `DatasetProvider` / `DATASETS` | 提供 train/val/cal/test、任务、内容与划分指纹 |
| 原始数据导入 | `SourceImporter` / `SOURCES` | 原始记录转统一行，声明是否支持官方划分 |
| 分组 / 划分 | `GROUPERS` / `SPLITTERS` | 防泄漏分组、生成划分；公共校验仍会执行 |
| 校准 | `Calibrator` / `CALIBRATORS` | fit、transform、状态保存和恢复 |
| 优化器 / 学习率计划 | `OPTIMIZERS` / `SCHEDULES` | 参数组与配置生成优化器；计划提供 step(index) |
| checkpoint 存储 | `CheckpointStore` / `CHECKPOINT_STORES` | read/write；默认 PyTorch 后端原子替换文件 |

工厂签名以 `builtins.py` 为准：模型 `(config, task_adapter)`；决策编码器 `(config, classes)`；图编码器、图构建器、表示、校准器 `(config)`；任务 `(task_spec)`；数据集、导入器和存储 `()`；优化器 `(parameter_groups, train_settings)`；学习率计划 `(optimizer, total_steps, train_settings)`。分组器修改 rows；划分器接受 rows 和 seed（官方划分另传 specification）。

## 数值与数据契约

- 模型返回有限的 `Tensor[B, task.output_dim]`。分类输出为 logits，其他语义由任务适配器定义。
- `targets(rows)` 负责标签编码。`infer()` 返回已编码的标签列表；验证损失不会再次编码。
- `loss(..., reduction="sum")` 必须返回样本损失之和；默认 mean 必须对应每样本均值。多输出任务应先在单样本内部聚合，保证梯度累积按样本数归一化正确。
- 所有数据提供器必须提供四个非空、互斥且完整的划分，以及 group、行内容哈希、split_hash、task_hash。公共流程校验划分与标签；自定义提供器负责内容指纹真实性及自身输入字段校验。
- 默认 JSONL 提供器继续检查材料 composition/structure。自定义数值或其他模态可以提供自己的 DatasetProvider。
- 图编码器负责满足其声明的不变性。内置 F2 还要求图对象暴露节点到样本的 `batch` 索引。自定义图对象应实现 `.to(device)`；一般容器可由递归设备迁移处理。
- 优化器参数组必须恰好覆盖所有可训练参数，不能重复或遗漏。模型负责划分参数组，优化器工厂负责算法。

## 本地插件

插件声明 `MATDECISION_API_VERSION = 1` 并注册实现。训练配置通过 `plugins: [your_package.extension]` 显式加载；评测、预测、计时通过 `--plugin your_package.extension` 显式加载。插件必须是用户信任的、已安装或位于 Python 搜索路径中的模块，导入会执行 Python 代码。

完整示例见 `examples/extension_demo.py`：独立 NumericPredictor、NumericRegression、NumericDataset 接入同一训练与评测流程。`tests/test_interfaces.py` 构造样本并实际训练、保存、加载、评测；另有独立决策编码器、非 PyG 图对象、SGD、自定义校准器与存储实现的接入测试。数值回归示例只验证扩展机制，不代表已完成材料性质回归模型或正式研究评测。

示例配置的关键字段：

```yaml
schema_version: 2
plugins: [examples.extension_demo]
mode: example_numeric
dataset:
  provider: example_numeric_jsonl
data_dir: /path/to/numeric_dataset
feature_dim: 2
device: cpu
train:
  epochs: 2
  batch_size: 4
  lr: 0.01
```

对应 task.json 使用 `{"id":"numeric","target_kind":"example_regression"}`；rows.jsonl 每行包括字符串 id、group、两个数值的 features 和连续 label；split.json 仍使用 train/val/cal/test。从仓库根目录运行：

```bash
python -m matdecision.train --config extension.yaml --output outputs/extension
python -m matdecision.evaluate --checkpoint outputs/extension/best.pt --plugin examples.extension_demo --output outputs/extension-eval
```

## 兼容性边界

- 旧配置（无 schema_version 或 schema 1）自动补充默认选择器并规范化为 schema 2；旧模式 pure/gnn/f1/f2 和 CLI 参数继续可用。
- 保留 runtime 的 checkpoint 辅助函数导出、MaterialDecision 构造入口、原有权重参数路径、freeze_decision 和原有分类预测字段。
- 可读取旧 checkpoint v1；新写入 v2，记录实际使用组件的注册名称与 API 版本。未识别的未来版本或不一致组件版本明确报错。
- 新校准文件存储校准器名称、版本、状态；旧 temperature 标量文件仍可读取，默认分类报告继续保留 temperature 字段。
- checkpoint 中的 plugins 字段不会触发模块导入，必须由调用方显式加载。对于自定义存储，读取时显式指定 `--checkpoint-store`。
- `ComponentBinding` 声明 warm-start 来源、是否必需、组件配置与表示匹配规则；组件自行声明 portable_keys。缺失必要参数或数据划分不匹配会报错。外部冻结预训练权重仍从固定 revision 恢复，不重复写入 checkpoint。
- 此处兼容性是已测试接口与格式的承诺，不保证任意未来第三方库升级后数值完全一致。破坏契约的实现应提升注册 API 版本并提供迁移；不要复用旧版本号隐藏变化。

真实权重兼容性检查入口为 `scripts/validate_checkpoint_compatibility.py`，Slurm 包装为 `scripts/slurm/checkpoint_compatibility.sbatch`。每个模型单独占用 1 GPU，对比旧预测，再执行 v1 → v2 保存/加载对比；不覆盖旧输出。

## 确定性数值策略（2026-10-03）

统一入口现在默认启用 `numerics.deterministic: true`，旧配置和旧 checkpoint 缺少此字段时也采用该默认值。策略在训练初始化及 build_model（包括 checkpoint 恢复）时应用，使用 PyTorch 确定性算法，禁止 warn-only 回退，关闭 TF32/cuDNN benchmark，并要求 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 或 `:16:8`。Slurm 包装在进程启动前设置该环境变量；不支持的确定性算子会明确报错。训练 run.json 记录实际数值设置。

这属于**进程级**执行策略，不是模型参数；同一进程内调用者切换它会影响后续 PyTorch 运算。显式设置 false 可解除确定性算法要求，但不会自动还原已应用的其他后端设置，也不保证多次结果一致。新插件也必须遵守此约定；如需不同数值策略，应使用独立进程。跨硬件、PyTorch/CUDA 版本的逐位一致性不在承诺范围内。确定性内核可能影响速度，需重新测量性能。

原因：原版 CGTNet 的 CUDA scatter-add 存在归约顺序波动；FP32 微小差异通过 F2 连接器投影并转换成 BF16 后，可使最终 logits 显著变化。相同旧代码、旧 checkpoint 连续推理也能复现，因此一次历史随机输出不能作为逐位稳定的参考。没有改动 vendor 源码、数据、权重、标签、表示、图边或容差。

兼容性检查的两种模式：

```bash
# 严格对比已有历史预测；不匹配仍然失败。
python scripts/validate_checkpoint_compatibility.py --source outputs/old-run --output outputs/check-history

# 独立运行与 checkpoint 训练源码哈希一致的旧源码，再做公平的确定性对照。
python scripts/validate_checkpoint_compatibility.py --source outputs/old-run --output outputs/check-source --legacy-root /path/to/archived-repository
```

第二种模式不会修改旧源码或历史预测；它在独立进程中读取原版模型代码，只应用相同数值策略。验证包括原版/新版实际输入批次（token、图边、标签等）的哈希相等、双方重复推理精确一致、原版/新版 logits 的严格误差检查、v1→v2 重载，以及运行前后输入文件 SHA-256 相等。容差仍为 rtol=1e-4、atol=1e-5。历史预测偏差单独保存在 `historical_predictions`，原先失败不被改写为通过；`passed` 仅针对报告中声明的 oracle 和检查范围。
