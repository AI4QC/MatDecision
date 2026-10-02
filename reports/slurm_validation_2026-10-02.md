# Slurm GPU 工程验证 — 2026-10-02

**结果：四条模型路径全部完成，Slurm 状态均为 COMPLETED，退出码均为 0:0。** 使用真实 THIS/THAT 1.0 权重和真实 Matbench 晶体，验证了有限训练步、checkpoint 保存／重载以及独立校准／测试推理。不是收敛后的材料预测基准。

## 作业与显存

实际节点：`1.compute.slurm.lan`，NVIDIA GeForce RTX 4090，驱动 590.48.01。`nvidia-smi` 报告 49,140 MiB 显存；PyTorch 报告可见总量 50,866,487,296 bytes。属于 **48 GiB 级别显卡，不是计划中的 24 GiB 卡**。PyTorch 2.6.0+cu124、CUDA runtime 12.4，支持 BF16。

每个 GPU 作业独立申请 `--gres=gpu:1`，未指定 CPU／内存。调度器实际自动分配每作业 16 CPUs、46.50 GiB 主机内存。F1/F2 依赖 pure 与 gnn 成功完成。

| 路径 | Job ID | optimizer steps | 峰值 allocated / GiB | 峰值 reserved / GiB | 状态 |
|---|---:|---:|---:|---:|---|
| THIS/THAT BF16 LoRA | 9646 | 4 | 3.816 | 3.863 | COMPLETED / 0:0 |
| CGTNet-R 独立分类 | 9647 | 12 | 0.088 | 0.096 | COMPLETED / 0:0 |
| F1 隐藏向量拼接 | 9648 | 4 | 5.641 | 5.678 | COMPLETED / 0:0 |
| F2 图 token，冻结两侧 | 9649 | 4 | 5.664 | 5.721 | COMPLETED / 0:0 |

显存统计来自各自 `training_profile.json`：覆盖模型驻留、训练／验证／checkpoint 写入阶段，不包含后来重新加载模型和最终校准／测试阶段的峰值。该子集每个结构至多 24 个原子，文本预算 512 tokens，纯模型／融合 microbatch=2、accumulation=2，GNN microbatch=8。不能把这些峰值外推到长坐标文本、大图、更大 batch 或全参数训练，也不能据此声称已完成真实 24 GiB 卡验证。

## 数据与模型身份

- THIS/THAT：`flock-io/this-that-model-1.0`，revision `3d927195c4f9845efe66c5715883a7a0f42b1239`，真实完整权重；GPU 作业设置离线模式，下载在提交之前完成。
- 原始数据：`matbench_mp_is_metal.json.gz`，106,113 条记录；文件 SHA-256 `9a028ed5750a4c76ca36e9f3c8d48fe0bf3fb21b76ec2289e58ae7048d527919`，与仓库 manifest 一致。
- 测试子集：固定 seed=17，随机遍历源行；各取 64 个正／负样本，仅保留至多 24 个原子的结构和不同 reduced composition。
- train/val/cal/test = **76/13/13/26**；组成分组不跨集合。四条路径共享完全相同的行、任务和 split hash。
- 此划分是 `engineering_smoke_real_subset_NOT_official_benchmark`。人为平衡类别和限制结构大小，因此不是官方 Matbench 五折，也不是总体数据分布的代表性抽样。

## 正确性证据

- Pure 的 228 个可训练 LoRA 参数张量均有有限梯度，首步 114 个非零。另一半为标准 LoRA 零初始化下首步零梯度；不要求每个 LoRA 张量首步都非零。
- GNN 的 73 个可训练参数张量、F1 的 10 个参数张量均得到有限非零梯度。
- **F2 的 9 个连接器参数张量全部得到有限非零梯度**；`projector.queries` 的首步梯度范数为 0.20358。这确认连接器梯度能经过真实冻结语言骨干传播。
- 所有模型成功保存并重新加载 checkpoint，再在独立 cal 集拟合温度；每个模型导出 13 条 cal、26 条 test 预测。
- 对四套预测另行检查：ID 唯一、logits 有限、原始／校准概率非负且和为 1；温度只使用 cal，绑定对应 checkpoint hash。
- 此次添加首步梯度记录后，训练相关本地回归测试 **7 passed**。

本测试只确认工程路径可运行，不比较四步训练后的准确率，不据此确定哪种模型更好。语言骨干日志显示 `causal_conv1d` 和 `flash-linear-attention` 未安装，使用正确但较慢的 PyTorch 参考实现；未进行优化内核或正式效率对比。

## 运行修复及产物

初次 CPU 数据准备作业 `9643` 因虚拟环境指向 `/usr/bin/python` 而失败（exit 127）；计算节点只有 `/usr/bin/python3.12`。诊断作业 `9644` 确认后，仅修正项目内两个虚拟环境的解释器链接，重试作业 `9645` 成功准备数据。没有修改系统 Python、SSH 配置或集群设置。

- 完整机器可读记录（包括四套配置、split/source hash、参数量、Slurm accounting）：[slurm_validation_2026-10-02.json](slurm_validation_2026-10-02.json)。
- CUDA 环境快照：[requirements-tested-cuda124.txt](../requirements-tested-cuda124.txt)。
- 提交模板：[gpu_validation.sbatch](../scripts/slurm/gpu_validation.sbatch)、[prepare_validation.sbatch](../scripts/slurm/prepare_validation.sbatch)。两者均通过站点 submission checker。
- 测试入口：[run_gpu_validation.py](../scripts/run_gpu_validation.py)、[prepare_slurm_smoke.py](../scripts/prepare_slurm_smoke.py)。
- 本工作区原始日志：`artifacts/slurm/`；数据：`artifacts/datasets/slurm-smoke-20261002/`；模型与概率：`outputs/slurm-validation-20261002/{pure,gnn,f1,f2}/`。大文件均被 Git 忽略。

每个模型输出含 `best.pt`、`run.json`、`first_step_gradients.json`、`training_profile.json`、`gpu_validation.json`、`evaluation/calibration.json`、`evaluation/metrics.json` 和逐样本预测。复跑应使用新输出目录，并同步更新融合配置中的来源 checkpoint 路径。

尚未完成：正式五折／三种子收敛训练、真实 24 GiB 卡实测、完整数据的结构审计、历史官方 JARVIS 数据导入、官方上游预测逐数值对齐、长输入／大图压力测试、优化内核性能和外部分布校准有效性。
