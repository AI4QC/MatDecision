# 接口重构验证（2026-10-02）

> 本文件保留当时的验证快照。后续核对确认作业 9652–9654 通过，9655（F2）因旧预测不稳定而失败；后续确定性原版对照作业 9683–9686 已全部通过，详见 [修复与最终验收报告](compatibility_fix_2026-10-03.md)。

分支：`feat/decision-gnn-training`。本轮基准为 `artifacts/interface-refactor-before/`；未提交、未推送。

## 已完成

- 完整 pytest：**43 passed in 16.65s**。包含原有 33 项与新增 10 个接口用例。
- 新增用例覆盖：注册错误、无 tokenizer/backbone 属性的替代决策编码器；独立模型/数据/任务的回归训练评测（含默认 loss 名称）；v1 读取与 v2 API/格式错误；不自动导入 checkpoint 内声明的插件；混合有标签/无标签批次拒绝；非 PyG 图对象、自定义编码器、SGD、校准器、存储；来源/分组/划分替换；缺失 warm-start 参数拒绝。
- 四份实验 YAML 经 load_config 成功加载为 schema 2。
- 变更 Python 文件执行 Ruff F 规则检查并格式化；git diff --check 通过。
- Slurm 提交脚本经过站点检查器：1 GPU，无显式 CPU/内存申请，PASS。

## 重构前真实保存文件的 CPU 兼容性

源：`artifacts/smoke-local/`；这些是重构前的合成数据 smoke 模型，不是 THIS/THAT 真实预训练权重。

| 模型 | 旧格式 → 新格式 | cal/test 数量 | 对比原预测最大绝对误差 | v2 转存加载误差 |
|---|---|---|---|---|
| pure | 1 → 2 | 4 / 4 | 0 | 0 |
| gnn | 1 → 2 | 4 / 4 | 0 | 0 |
| f1 | 1 → 2 | 4 / 4 | 0 | 0 |
| f2 | 1 → 2 | 4 / 4 | 0 | 0 |

证据：`artifacts/interface-cpu-compatibility-final/{pure,gnn,f1,f2}/compatibility.json`。比较样本 ID 与 logits，容差 rtol=1e-4、atol=1e-5；实际误差全部为零。初次运行检查脚本时 CPU 路径有遗留 CUDA 常量，已修正；初次失败目录保留在 `artifacts/interface-cpu-compatibility/`，以上最终结果来自修正后的完整运行。

## GPU 检查尚未执行

已提交四个独立 1 GPU / 10 分钟作业：9652 pure、9653 gnn、9654 f1、9655 f2。报告生成时全部 PENDING（Resources/Priority），当前 8 张 GPU 均被现有作业占用。

输入为上一轮真实 GPU 验证输出 `outputs/slurm-validation-20261002/{mode}/`；完成后的结果路径为 `outputs/interface-compatibility-20261002/{mode}/compatibility.json`，日志为 `artifacts/slurm/matdecision-api-{jobid}.{out,err}`。旧结果不被覆盖。

因此本轮不能声称真实 THIS/THAT / LoRA / F1 / F2 的 GPU 预测兼容性已经通过，也没有重新证明正式数据集上的准确率或速度优势。作业使用共享工作区脚本；排队期间如继续改动代码，运行结果须结合实际运行时版本解读。

## 建议审阅

1. `core/interfaces.py` 的输入/输出、损失归一化、组件状态责任是否满足后续模型需求。
2. `checkpoints.py` 对 warm-start 数据划分、参数完整性、外部冻结权重和版本不兼容的处理。
3. `models/fusion.py` 的三种策略及保留旧参数路径的装配方式。
4. `examples/extension_demo.py` 是否足以作为后续模型的接入模板。它是扩展机制验证，不是正式材料回归实现。
5. GPU 排队作业的最终 compatibility.json；未生成前不将该项写为通过。
