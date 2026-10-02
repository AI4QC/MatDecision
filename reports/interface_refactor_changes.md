# 本轮逐文件修改清单
基准：本轮开始时的 `artifacts/interface-refactor-before/`，不是 Git HEAD。此前未提交实现不计入本轮新增。
完整逐行内容见 `interface_refactor.patch`。补丁包含以下文件，补丁自身与本清单作为审阅产物单独列出，避免递归。
| 文件 | 类型 | + / − 行数 | 修改内容 |
|---|---|---|---|
| `README.md` | 修改 | +2 / −0 | 增加接口文档、插件示例及 v1/v2 兼容说明。 |
| `configs/experiments/b2_cgtnet.yaml` | 修改 | +9 / −0 | 显式指定 schema 2、JSONL、checkpoint 后端、CGTNet 图编码器/构图器、优化器和计划。 |
| `configs/experiments/d1_pure_decision.yaml` | 修改 | +9 / −0 | 显式指定公共组件选择器，保留纯决策模型参数。 |
| `configs/experiments/f1_concat.yaml` | 修改 | +9 / −0 | 显式指定公共组件选择器，保留 F1 warm-start 和冻结配置。 |
| `configs/experiments/f2_graph_tokens.yaml` | 修改 | +9 / −0 | 显式指定公共组件选择器，保留 F2 graph-token 配置。 |
| `docs/INTERFACES.zh-CN.md` | 新增 | +78 / −0 | 定义扩展点、工厂签名、数值契约、插件用法和兼容性边界。 |
| `examples/extension_demo.py` | 新增 | +124 / −0 | 新增独立回归任务、数值模型、数据提供器示例，用于验证多态。 |
| `reports/interface_refactor_validation.md` | 新增 | +40 / −0 | 记录本轮测试结果、旧 checkpoint 对比与尚未执行的 GPU 检查。 |
| `scripts/slurm/checkpoint_compatibility.sbatch` | 新增 | +14 / −0 | 新增单模型单 GPU 的旧权重兼容性检查作业。 |
| `scripts/validate_checkpoint_compatibility.py` | 新增 | +79 / −0 | 对比旧预测并执行 v1→v2 保存/加载，支持 CPU/CUDA 与独立预测目录。 |
| `src/matdecision/benchmark.py` | 修改 | +45 / −8 | 后处理委托任务适配器，增加插件及存储后端参数。 |
| `src/matdecision/builtins.py` | 新增 | +105 / −0 | 集中注册内置实现，按需导入图与原始数据依赖。 |
| `src/matdecision/calibrate.py` | 修改 | +74 / −2 | 抽象 identity/temperature 校准器，支持版本化状态与旧标量格式。 |
| `src/matdecision/checkpoints.py` | 新增 | +162 / −0 | 抽离存储、原子写入、portable state、组件 warm-start 和 API/格式校验。 |
| `src/matdecision/core/__init__.py` | 新增 | +43 / −0 | 导出公共扩展 API。 |
| `src/matdecision/core/config.py` | 新增 | +100 / −0 | 规范化配置、迁移旧 schema、显式加载插件、记录组件 API 清单。 |
| `src/matdecision/core/interfaces.py` | 新增 | +216 / −0 | 定义模型、骨干、融合、任务、数据、输入、校准及存储抽象契约。 |
| `src/matdecision/core/registry.py` | 新增 | +72 / −0 | 新增 15 类注册表，检查重复名称、未知实现和 API 版本。 |
| `src/matdecision/data/contracts.py` | 修改 | +16 / −12 | 任务及标签校验委托 TaskAdapter，保留划分和防泄漏约束。 |
| `src/matdecision/data/graphs.py` | 修改 | +26 / −2 | 新增 PeriodicGraphBuilder，封装批量构图及规模限制。 |
| `src/matdecision/data/processors.py` | 新增 | +29 / −0 | 封装文本输入和可替换图输入处理器。 |
| `src/matdecision/data/providers.py` | 新增 | +33 / −0 | 新增默认 JSONL 数据提供器，返回四划分及内容/任务/表示指纹。 |
| `src/matdecision/data/representations.py` | 修改 | +41 / −9 | 表示方法注册化，保留原 represent 调用入口。 |
| `src/matdecision/data/sources.py` | 新增 | +77 / −0 | 抽离 Matbench/JARVIS 导入器和 composition/structure 分组实现。 |
| `src/matdecision/evaluate.py` | 修改 | +67 / −21 | 任务定义指标与输出，校准器负责拟合及状态，增加插件/存储参数。 |
| `src/matdecision/models/decision_backbone.py` | 修改 | +113 / −34 | 实现 DecisionEncoder，封装 tokenize、portable_keys、身份匹配和骨干工厂。 |
| `src/matdecision/models/factories.py` | 新增 | +36 / −0 | 集中装配 pure/gnn/f1/f2，按任务能力检查模型可用性。 |
| `src/matdecision/models/fusion.py` | 修改 | +162 / −26 | 拆为三种融合策略，声明输入、组件与参数组，保留旧权重路径。 |
| `src/matdecision/models/gnn.py` | 修改 | +67 / −6 | 实现 GraphEncoder/Predictor，声明图输入、绑定及参数组，增加工厂入口。 |
| `src/matdecision/optimization.py` | 新增 | +58 / −0 | 优化器/计划注册化，校验参数组覆盖完整且无重复。 |
| `src/matdecision/predict.py` | 修改 | +16 / −7 | 预测记录与校准委托适配器，支持显式插件及存储后端。 |
| `src/matdecision/prepare.py` | 修改 | +79 / −62 | 导入、分组、划分注册化，扩充 CLI 并保留官方数据约束。 |
| `src/matdecision/runtime.py` | 修改 | +114 / −119 | 改为公共接口调度，批处理由模型声明，递归设备迁移，保留旧辅助入口。 |
| `src/matdecision/tasks.py` | 新增 | +90 / −0 | 抽离分类任务的标签、损失、概率、指标和输出记录实现。 |
| `src/matdecision/train.py` | 修改 | +130 / −35 | 移除模型/分类分支，使用任务损失、组件参数组、可替换优化器和计划。 |
| `tests/test_interfaces.py` | 新增 | +353 / −0 | 新增 10 个测试用例，覆盖独立扩展、格式兼容、错误版本、插件导入隔离及 warm-start 缺失。 |

另新增 `reports/interface_refactor.patch`（完整 diff）和 `reports/interface_refactor_changes.md`（本清单）。
