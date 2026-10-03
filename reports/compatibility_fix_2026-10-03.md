# F2 数值稳定性修复与兼容性验证（2026-10-03）

当前状态：**四条 GPU 确定性原版对照验收全部通过**，Slurm 9683–9686 均为 COMPLETED / 0:0。48 项本地测试也已通过。历史非确定性 F2 预测仍不满足旧数值容差，未将这项历史失败改写为通过。

## 根因及原版证据

历史 F2 作业 9655 的预测比较失败（最大 logits 误差 0.1875）。在相同数据、相同旧 checkpoint 上，直接运行重构前原版源码三次，也无法重复该历史输出：作业 9676 的原版 cal 三次最大历史偏差分别为 0.125、0.1875、0.1875，当前实现也出现类似波动。

原版源码 SHA-256 为 `c3081d03a18b7e31d243689e3a401ad1abeb9de66d463a11fdb8b1d8d23983df`，与旧 checkpoint 训练记录一致。原版代码和 vendor 文件未修改。

中间层诊断发现：原版与当前实现的 GNN 节点最大差异为 2.384e-7，连接器输出最大差异为 4.768e-7，但前两个样本的 graph-token 张量已有 5 个元素在转成 BF16 后不同。CUDA scatter-add 的非确定性归约顺序造成微小差异，在 F2 中经过低精度转换和解码器传播被放大。

作业 9677 对未修改的原版模型代码与当前模型代码应用相同确定性执行设置：各重复三次，cal 的 ID、标签、logits 均完全相同；GNN 节点/池化输出和连接器输出也逐元素相同。此诊断只覆盖 cal；随后 9683–9686 已完成全部四条路径的 cal/test、转存与反向检查。

## 修复与验收规则

- 新增进程级数值策略：默认启用 PyTorch 确定性算法，配置 cuBLAS workspace，关闭 TF32/cuDNN benchmark，禁止 warn-only 回退。旧配置自动获得该默认值。
- 不改动模型架构、输入编码、图边、标签、权重、vendor 或比较容差；训练记录实际数值策略。
- 保留默认的历史预测严格比较模式；历史不匹配仍失败。
- 新增 `--legacy-root` 原版独立进程对照：先校验原版完整源码哈希与旧训练记录一致，再在相同确定性设置下比较原版和当前实现。
- 对照包括实际输入批次（token、图、标签）哈希一致、双方重复推理精确一致、旧 checkpoint 加载、v1→v2 重载、有限非零梯度，以及输入文件前后 SHA-256 相等。
- logits 比较容差保持 **rtol=1e-4、atol=1e-5**；重复推理要求精确一致。
- 原版在随机归约下的一次历史输出不具备逐位可复现性。历史差异单独保留在 `historical_predictions`；确定性原版对照通过不代表历史随机输出变为通过。旧失败日志、旧预测和旧 checkpoint 不被覆盖。

## 已完成检查

| 检查 | 结果 |
|---|---|
| 完整 pytest | 48 passed，13.20 秒 |
| 四条 CPU 新训练→保存→重载→校准→评测 | pure/gnn/f1/f2 全部通过 |
| 四条旧 CPU checkpoint 预测、重复推理、v2 重载 | 全部通过，最大误差 0 |
| 原真实 GNN checkpoint 的 CPU 原版对照 | cal/test 输入完全一致，预测和重载误差 0；73 个参数张量梯度有限，检查前后权重不变 |
| F2 原版/新版 GPU 确定性诊断（9677） | cal 13 条样本及中间输出完全一致，各重复三次 |
| 数据与旧实验文件完整性 | 51 个文件、237045232 字节，SHA-256 全部未变 |
| vendor 原版完整性 | 19 个文件与来源 manifest 完全一致 |
| Ruff F / git diff --check | 通过 |

## 完整 GPU 验收结果

各模型验证 13 条 cal、26 条 test，输入 token/图/标签批次哈希均与原版完全相同。双方重复推理、原版/新版输出、v1→v2 保存重载的最大误差均为 0。独立作业各使用 1 GPU，未显式申请 CPU/内存参数。

| 模型 | 作业 | 最终状态 / 退出码 | 耗时 | 原版对照误差 | 重复 / 重载误差 | 有限梯度张量 |
|---|---:|---|---|---:|---:|---:|
| pure | 9683 | COMPLETED / 0:0 | 60 秒 | 0 | 0 / 0 | 228 |
| gnn | 9684 | COMPLETED / 0:0 | 20 秒 | 0 | 0 / 0 | 73 |
| f1 | 9685 | COMPLETED / 0:0 | 55 秒 | 0 | 0 / 0 | 10 |
| f2 | 9686 | COMPLETED / 0:0 | 56 秒 | 0 | 0 / 0 | 9 |

反向传播检查要求所有已产生梯度均有限，且至少一个梯度非零；不要求每个张量都非零。该检查不执行 optimizer.step，检查前后权重完全一致，因此不是重新训练或收敛性能评测。

四项报告的源码指纹均与当前工作区一致：`ede8c772f319b015a56ce1f41aecd72a7dc7f0b9f04b21cf605b2564e4139750`。作业完成后再次验证 51 个受保护文件和 19 个 vendor 文件，全部未变。结果位于 `outputs/compatibility-fixed-20261003/{mode}/compatibility.json`；仓库内汇总及前后数据哈希见 [机器可读证据](compatibility_fix_2026-10-03.json)。

历史输出对比仍单独保留：pure 最大误差 0、GNN 2.757e-7、F1 8.941e-8，均在原容差内；F2 的 cal/test 最大误差均为 0.125，超出原容差。通过的是同一确定性数值策略下的原版兼容性检查，不是对旧随机输出的逐位复现。

## 证据位置

- 不稳定诊断：`artifacts/compatibility-fix-20261003/{old,current}/`，Slurm 9676。
- 确定性对照：`artifacts/compatibility-fix-20261003/{old-deterministic,current-deterministic}/`，Slurm 9677。
- CPU 旧模型：`artifacts/compatibility-fix-20261003/cpu-compatibility/{mode}/compatibility.json`。
- CPU 四流程：`artifacts/compatibility-fix-20261003/cpu-smoke/`。
- 真实 GNN CPU 对照：`artifacts/compatibility-fix-20261003/real-gnn-cpu-with-backward/compatibility.json`。
- 原数据与旧结果指纹：`artifacts/compatibility-fix-20261003/input-manifest-{before,after}.json`。

兼容性针对保存的旧格式、参数结构、输入及同一硬件/软件下的原版确定性计算。不是任意未来版本、跨硬件逐位一致性或科学预测性能保证。确定性内核对速度的影响尚未基准测试。
