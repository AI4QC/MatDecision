# 最新决策模型调研：面向材料性质预测与 48GB 单卡训练

调研日期：2026-10-26。本文与按优先级排序的下一阶段计划一同交付；模型训练尚未启动。

**硬件基准已更正为单卡 48GB 显存。** 此前计划中的 24GB 假设作废；本报告所有容量判断均以 48GB 为前提。现有实验记录对应约 48GiB 的 RTX 4090D，正式测时仍须记录实际设备名称、可用显存及软件环境。

本报告核对了 **13 个模型家族、24 个官方权重仓库**，覆盖模型卡、配置、版本、训练接口和概率含义。完整 revision 与配置证据见[模型快照](evidence/2026-10-26/decision_model_snapshot.json)。本次没有下载权重或开展训练。配套[下一步计划](../plans/2026-10-26-next-phase-material-decisions.zh-CN.md)给出任务、实验矩阵和预算。

## 一、研究背景与本轮选型问题

材料性质预测需要把晶体结构、组成和任务定义转换为可用于筛选的判断。决策模型提供了一种统一接口：输入材料描述、性质问题和候选类别，输出各类别的概率。不同性质可以共享文本表示与预训练骨干；新增任务通过标签、问题和少量适配参数接入。这种统一性有利于服务研究者不断积累的自有数据。

本项目首批 `mp_is_metal` 实验已经提供了材料领域证据：纯 THIS/THAT 1.0 的准确率为 88.923%，CGTNet-R 为 87.550%，F1 为 89.219%。因此，继续研究的依据是实际观察到的预测增益，而非通用语言榜单上的领先。现有结果同时表明，纯决策及融合的在线推理成本显著高于当前 GNN。

下一步的选型目标是找到两类模型：一类在多种材料任务上稳定提高精度；另一类通过更小的骨干或更简单的读出方式，减少新数据适配和在线推理成本。48GB 使 4B、9B 模型具备进入实测的条件，但参数更多本身不能证明收益。

2026 年 10 月的 System1-Arena 将多种系统放在共同请求和概率评测框架下比较，说明这一方向已具备系统研究基础。其语言、决策和交互任务成绩不能直接替代材料测试，也不证明某一小模型在材料上必然更好。[1]

## 二、近期变化与判断依据

### 2.1 本次确认的更新

| 家族 | 已确认的近期状态 | 对本项目的意义 |
|---|---|---|
| THIS/THAT | 官方家族当前可查 1.0、1.1、1.2；1.2 仓库最近更新为 09-23 | 与现有 1.0 做最直接的版本对照，不能把它称作 10 月新发布 |
| Strands Decider | `2B-qwen3.5-v1-2610`，仓库更新 10-09 | 增加新的训练配方、适配器和读出头路线 |
| Mapika Decider | 2B **v12** 与 4B **v3**，模型卡明确标注 10-20 | 旧调研中的 v11／v2.1 已不是当前默认版本 |
| Vega-U | 10 月通用决策头方案；仓库更新 10-18 | 冻结语言骨干与小决策模块分离，适合研究低成本适配 |
| Nimble | 9B v3；另有 **Nimble-v4-max**，仓库更新 10-18 | 9B 是单卡候选；最新 max 为约 27B，另作容量边界参照 |
| Kev、Laya | 当前仓库分别更新到 10-01、10-03 | 核对当前接口和修订，不把文档更新当成新权重训练 |
| Sev | `Sev-2B-preview`，仓库更新 10-03 | 提供中间层提前退出的速度实验路线 |

“最近更新”来自 Hugging Face API 的 `lastModified`，并不等于发布日期，也不证明权重发生变化。实验必须固定权重 revision、基础模型 revision、代码版本、模板与读出设置。未将第三方 GGUF、MLX、ONNX 转换版重复计为新模型家族。

### 2.2 不能仅凭榜单选模型的三个原因

第一，各模型所报准确率常来自不同任务、数据量和标签来源，无法据此排出材料性能顺序。第二，一些模型默认返回经过温度或其他变换的概率，数值未必具有相同语义。第三，CUDA graphs、批处理、输入长度和缓存策略对速度影响很大，作者在 B300、H100 或笔记本上的时延不能代入本项目的 48GB 卡。

尤其需要注意：**Decider 2B v12／4B v3 的官方卡明确披露，默认 Noul 温度设为 0.05，以适应某榜单对二分类概率的判分规则；这会损害概率校准。** 本项目应提取原始 logits，在材料校准集上重新拟合温度，不能将默认输出直接称为可靠不确定性。[4,5]

## 三、模型地图与材料适用性

### 3.1 首轮优先候选

下表中的训练方式是本项目拟采用的路径；“可训练”不表示已完成材料适配。规模区分完整模型与基础模型加适配器。

| 模型及固定身份 | 结构／规模 | 可训练性与概率读出 | 材料研究定位 |
|---|---|---|---|
| THIS/THAT 1.0、1.2 [2] | Qwen 系决策骨干，约 1.882B；完整权重 | 已有项目 LoRA 路径；从候选读出概率；MIT | 1.0 保留历史对照，1.2 检验版本升级是否迁移到材料 |
| Laya Typed-Decisions [3] | ModernBERT-large，421.3M；双向编码器 | 官方训练入口；本项目优先监督微调，再独立校准；Apache-2.0 | 主要效率候选；F1 接入较直接，F2 要适配其标记和注意力逻辑 |
| Julia-1 [6] | mmBERT-small 加决策头，144.3M | 公开 PyTorch 模型；材料训练循环需接入项目；Apache-2.0 | 最小模型对照，检验材料标签能否补足领域能力 |
| Kev 0.8B、4B [7] | Qwen3.5 基础骨干＋LoRA＋选项读出头 | 官方支持从已有 checkpoint 继续领域训练；Apache-2.0 | 0.8B 测效率，4B 测 48GB 下的精度与适配成本 |
| Strands Decider 2B v1-2610 [8] | Qwen3.5-2B-Base＋LoRA＋小读出头 | 开源训练配方；原生多问题、选项概率；Apache-2.0 | 10 月新增的核心对照，与 THIS/THAT 比较训练配方和读出方式 |
| Decider 4B v3 [5] | 约 4.206B 文本权重，可选视觉部分 | 开源 LoRA 配方；候选字母 logits 读出；模型卡标 Apache-2.0 | 近期中等规模强候选；先用文本路径，重拟合概率校准 |
| JevEmbed-Qwen3-Embedding-0.6B [9] | 约 595.8M，输出 1,024 维嵌入 | 已发布决策任务微调权重和训练实现；相似度经变换得到类别概率；Apache-2.0 | 检验嵌入式决策与缓存选项表示的效率，适合 F1 |

**首轮共 9 个配置**：THIS/THAT 1.0、1.2；Laya；Julia；Kev 0.8B、4B；Strands 2B；Decider 4B v3；JevEmbed 0.6B。它们覆盖不同模型规模与读出方式，避免全部候选都只是同一骨干的不同版本。

### 3.2 第二轮及机制研究候选

| 模型 | 已核实的关键事实 | 纳入方式与主要限制 |
|---|---|---|
| Decider 2B v12 [4] | 约 1.882B；10-20 更新；与 4B 共享接口 | 4B 有收益后做规模对照；与 THIS/THAT 的模型谱系相关，不当成完全独立架构证据 |
| Kev 9B [7] | Qwen3.5-9B-Base＋适配器；独立温度 | 48GB 下优先尝试的 9B 规模对照；需改变原配方精度时先核验概率和梯度 |
| Nimble 9B v3 [10] | Qwen3.5-9B 的 LoRA 适配器；CC BY-NC 4.0 | 学术研究的较大模型参照；需完整基础权重与专用推理代码，不按适配器文件大小估显存 |
| Vega-U [11] | **14.3M 是决策模块**；还需冻结的 0.8B／4B 等语言 reader 和投影 port | 最值得探索的低成本适配路线之一；“接任意 reader”尚不能推导成“直接接任意 GNN” |
| Tev1 0.8B、4B experimental [12] | 实际发布总参数约 0.873B／4.660B；保留标准语言模型输出头 | 可作为单答案 token 分类对照；权重许可在模型卡中仍标为待确定，暂不进入默认发布方案 |
| NanoJev 0.6B [13] | Qwen3-0.6B＋动态候选决策头；训练流水线公开，代码 MIT | 适合多类别、动态选项研究；须固定具体 checkpoint 子目录及其用途 |
| KaLM-Jev [14] | 基于 KaLM-Reranker R2 的决策封装；Nano／Small／Large 权重约 0.786B／2.116B／7.509B | 区分“检索排序权重＋接口”与独立决策预训练；新材料概率需重新训练和校准 |
| Sev-2B-preview [15] | 约 1.882B，Tree Forcing 训练；提供层 16 提前退出；CC BY-NC 4.0 | 可测试早退是否保留材料精度；原任务上的分歧控制不能直接迁移 |
| Laya multilingual；JevEmbed 4B [3,9] | 前者约 321.9M；后者约 4.022B | 中文材料描述、多语言模板或嵌入模型容量扩展时再纳入 |

### 3.3 超出本轮常规范围的模型

**Nimble-v4-max** 是约 27.357B 的完整模型，官方要求约 55GB BF16 模型内存并建议 80GB 及以上 GPU。它比 9B v3 更新，但 48GB 仍装不下完整 BF16 权重和运行开销。本轮记录其进展，不把它列入常规单卡训练。[10]

Kev 27B 也不按“适配器很小”判断容量：当前仓库含约 25.625B 参数，仅 BF16 权重就约 47.73GiB，几乎耗尽整卡。量化或 CPU 卸载可以单列工程探索，但会改变速度与概率的比较条件。Jev 的[官方 API](https://typesafe.ai/)可作为外部接口参照；本地骨干训练和内部图表示融合还需要可训练权重与中间表示访问，不能仅依靠服务接口完成。

## 四、哪些技术路线最值得试

### 4.1 编码器式决策：Laya 与 Julia

它们将文本与问题编码后进行选项打分，无需生成解释文本。较小的参数规模使全参数微调和多任务测试更可控。对本项目，最关键的问题是：晶体描述中显式提供的组成、晶格和局域环境是否足以弥补小模型有限的先验知识。

不能照搬原模型卡中领域外的温度、默认 confidence 字段或任务专用提示。先在相同材料文本和类别定义下比较，再测领域微调。Laya 和 Julia 的输入长度、候选组织不同，应同时报告语义内容一致的原生模板结果，以及固定 token 上限的资源受控结果。

### 4.2 语言骨干加决策读出：THIS/THAT、Kev、Strands、Decider

这是与已有工程最接近的一组。Kev、Strands 提供适配器和选项读出头；Decider、THIS/THAT 使用各自的候选组织与读出实现。接入时须保留原方法，不能给所有模型重新装上相同的随机分类头后，仍声称比较了原生决策能力。

其中 Kev 4B 适合作为 48GB 的主要容量扩展；Strands 2B 提供与已有约 2B 骨干相近规模的近期训练配方对照；Decider 4B v3 则检验新版本的迁移表现。文本材料任务首轮不使用它们的视觉模块。

### 4.3 嵌入与排序式决策：JevEmbed、KaLM-Jev

这类路线特别适合检验“决策能力是否一定需要完整语言模型前向＋复杂读出”。JevEmbed 已有专门的决策微调，KaLM-Jev 主要复用排序模型。两者不能作为同一种训练方法合并统计。

静态选项的编码可以缓存，但每个新材料仍需要材料编码。必须分别记录新材料端到端推理、重复查询缓存命中和离线特征分类；缓存实验不能替代首次筛选材料的成本。相似度的 softmax 仅提供一个概率参数化，仍须材料监督与独立校准。

### 4.4 低成本适配与早退：Vega-U、Sev

Vega-U 的价值是将冻结 reader 与共享小决策模块分开。将 GNN 向量接入共享空间，是本项目可以探索的研究假设；需要图／文本表示对齐、同骨干对照和防泄漏训练，不能因模块都是向量就认为能够直接替换。

Sev 提供另一种思路：在较浅层退出，减少每次决策的运算。材料任务应在验证集选择退出层，并在独立数据上评估与完整模型的分歧率、准确率和校准变化。退出层与温度都不能根据最终测试结果调整。

## 五、48GB 显存的可行性与实测方案

### 5.1 容量估算

下表是**理论权重体积**，不是训练实测。以 BF16 每参数 2 字节、1GiB=2³⁰ 字节计算；完整训练还需梯度、优化器、激活和临时工作区。对发布为 FP32 的 Julia／JevEmbed，转 BF16 也需要做数值核对。

| 规模 | BF16 权重约占用 | 48GB 下的优先训练方式 |
|---|---:|---|
| 144M | 0.27GiB | 编码器监督微调，必要时冻结部分层 |
| 421M | 0.78GiB | 全参数微调或部分解冻，实测吞吐 |
| 0.8B | 1.49GiB | LoRA／决策头；全参数作为受控补充 |
| 1.882B | 3.51GiB | BF16 LoRA，与现有路线衔接 |
| 4.206B | 7.83GiB | BF16 LoRA，优先级高 |
| 9B | 16.76GiB | BF16 LoRA＋激活检查点，小 micro-batch |
| 12B | 22.35GiB | 有条件的容量探索；不能仅凭权重大小保证训练可行 |
| 27.357B | 50.96GiB | 完整 BF16 超出 48GB，本轮不采用 |

按包含 BF16 权重／梯度、FP32 主权重和 Adam 两份状态的约 16 字节／参数估算，4.2B 全参数训练的静态状态就约 62.6GiB。**48GB 足以把 4B／9B LoRA 纳入实测，不等于可以全参数训练所有 4B／9B 模型。** 若上游使用 FP32 冻结骨干配合 BF16 autocast，还要按实际驻留精度重新估算。

### 5.2 统一的显存与速度预检

1. 对每个候选使用实际材料，覆盖短、中、长文本和不同原子数；先做前向、反向及优化器更新，不以“成功加载”代替训练可行。
2. 总输入预算首先定为 512 token，包含问题、选项和图 token；再单列 256／1,024 的长度消融。保留字段截断率，不为了凑长度丢掉某模型独有的关键材料字段。
3. 有效 batch 初始为 32。≤1B、约2B、约4B、约9B 的起始 micro-batch 可分别用 16、8、4、1，梯度累积对应 2、4、8、32；随后按测量调整。
4. 同时记录 CUDA peak allocated、peak reserved、设备进程显存与真实可用显存。初始以 reserved 不超过约 42GiB 为工程余量目标，并保留最大样本压力测试。
5. 先完成 FP32/BF16 必要路径的概率一致性、训练梯度和存取核验，再比较 eager、原生优化内核、编译和 CUDA graphs。优化路径独立记录数值设置。
6. 低比特量化单列实验，记录准确率、NLL、Brier、ECE 与时延变化；不将某一家模型的量化结论套用到整个模型家族。

## 六、概率与 GNN 融合的共同接口

所有候选至少输出按固定类别顺序排列的 logits 或可追溯的打分，以及原始概率。需同时标明原生温度、材料温度及各自的拟合数据。若只能得到已处理概率，可在严格正值范围内采用 log-probability 表示做后校准，但必须记录裁剪、归一化以及无法恢复原始 logits 的限制。

| 接入层次 | 要求 | 本项目处理 |
|---|---|---|
| 原生纯模型 | 原生模板、选项读出与类别映射 | 对照官方调用结果；材料校准另做 |
| F1 特征拼接 | 稳定的材料或问题条件隐藏向量 | 先支持所有入围模型；每折缓存冻结特征，保留端到端时延 |
| F2 图 token | 可微的输入嵌入接入、位置与注意力处理 | 只对通过接口检验的模型研究；不强行给每个模型移植 |
| Vega-U 图接入 | GNN 与 reader 表示的对齐条件 | 单列新方法，不能标成已经支持的 F2 |

非自回归、一次前向、原生概率都不能单独保证材料上的准确性或不确定性质量。材料实验的比较对象应包括原始／校准 GNN、决策模型和融合模型；选择性预测、域外识别及覆盖率分别验证。

## 七、建议的选型顺序与交付

**P0，首轮核心按顺序执行：** THIS/THAT 1.0 → Laya 421M → Strands 2B → THIS/THAT 1.2 → Kev 0.8B → Decider 4B v3。先建立共同基准，优先检验效率及接近原规模的新配方，再加入一个 4B 精度候选。

**P1，首轮补充：** JevEmbed 0.6B → Julia-1 144M → Kev 4B。分别补充嵌入式决策、最小模型和同家族容量对照。P0 的 18 个短训练配置与 P1 的 9 个配置，共享计划中的 54 GPU·h 短训练额度；连同预检和评估，首轮建议总额仍为 80 GPU·h。

**P2，第二轮：** Decider 2B v12 → Kev 9B → Nimble 9B v3，按对应家族的首轮收益决定是否启动。**P3，专项探索：** Vega-U 的低成本模块与图表示对齐，以及 NanoJev、KaLM-Jev、Sev、Tev1 的机制实验。具体进入条件见[计划第 3.2 节](../plans/2026-10-26-next-phase-material-decisions.zh-CN.md)。

上述顺序是研究投入优先级，不代表材料准确率排名。先做无 GNN 的纯模型比较，再对入围者开展完整任务和 F1；F2 保留为受限机制对照。最新模型不是都要全量训练，调研覆盖面和计算投入分别管理。

每次实验报告同时保存：模型身份、原始和校准结果、任务版本、划分、训练预算、提前停止原因、实际设备、输入长度、可训练参数、父模型成本。论文中的总体结论应围绕材料任务实测建立；模型卡成绩只用于解释选型依据。

## 八、参考文献与一手资源

以下资源访问／核对日期均为 2026-10-26。开源项目和模型卡不是材料性能的独立复现证据。

1. Chen, T.; Liu, X.; An, R.; Wang, Z.; Zhou, M. **System1-Arena: Which Decisions Can Be Left to System 1?** arXiv:2610.21244v1, 2026，预印本。[论文](https://arxiv.org/abs/2610.21244v1)、[作者代码](https://github.com/TianyuCodings/S1-Arena)。
2. FLock. **THIS/THAT Model.** [官方代码](https://github.com/FLock-io/this-that-model)、[1.0 权重](https://huggingface.co/flock-io/this-that-model-1.0)、[1.2 权重](https://huggingface.co/flock-io/this-that-model-1.2)。
3. Convai Innovations. **Laya.** [官方代码](https://github.com/NandhaKishorM/laya)、[Typed-Decisions](https://huggingface.co/convaiinnovations/laya-typed-decisions)、[Multilingual](https://huggingface.co/convaiinnovations/laya-multilingual)。
4. Mapika. **Decider-2B v12.** [模型卡及默认温度说明](https://huggingface.co/Mapika/decider-2b/blob/7614a6c7ea5a047aa7d7bcfb1a0015469381c3e3/README.md)、[官方代码](https://github.com/Mapika/decider)。
5. Mapika. **Decider-4B v3.** [模型卡](https://huggingface.co/Mapika/decider-4b/blob/585473dec4fa93f0325c2bf02dda7273b61f44c1/README.md)。
6. Supersonic Labs. **Julia-1.** [模型、实现与评测](https://huggingface.co/SupersonicLabs/Julia-1)。
7. Palmer, J. **Kev 1.0.** [官方代码](https://github.com/jaredpalmer/kev)、[0.8B](https://huggingface.co/jaredpalmer/kev-0.8b)、[4B](https://huggingface.co/jaredpalmer/kev-4b)、[9B](https://huggingface.co/jaredpalmer/kev-9b)、[27B](https://huggingface.co/jaredpalmer/kev-27b)。
8. Strands Labs. **Strands Decider 2B Qwen3.5 v1-2610.** [模型卡](https://huggingface.co/StrandsAgents/strands-decider-2B-qwen3.5-v1-2610)、[训练与推理代码](https://github.com/strands-labs/strands-decider)。
9. HIT-TMG. **JevEmbed.** [0.6B 模型与训练说明](https://huggingface.co/HIT-TMG/JevEmbed-Qwen3-Embedding-0.6B)、[4B](https://huggingface.co/HIT-TMG/JevEmbed-Qwen3-Embedding-4B)、[官方训练实现](https://github.com/HITsz-TMG/JevEmbed)。
10. Bespoke Labs. **Nimble.** [9B v3](https://huggingface.co/bespokelabs/Bespoke-Nimble-9B-v3)、[v4-max 官方卡](https://huggingface.co/bespokelabs/Nimble-v4-max/blob/655aa7051c2ab39660193ebb70c8926d3d2cb7aa/README.md)。
11. Nandakishor M. **Vega-U.** [模型卡与 reader 配置](https://huggingface.co/nandakishorm/vega-U)。
12. Together AI. **Tev1 experimental.** [官方训练代码](https://github.com/togethercomputer/tev1)、[0.8B](https://huggingface.co/togethercomputer/Tev1-0.8B-experimental)、[4B](https://huggingface.co/togethercomputer/Tev1-4B-experimental)。
13. Tianyu Chen et al. **NanoJev.** [官方代码](https://github.com/TianyuCodings/NanoJev)、[权重与训练配方](https://huggingface.co/C-Tianyu/NanoJev)。
14. KaLM-Embedding. **KaLM-Jev / KaLM-Reranker-V1-R2.** [决策接口](https://github.com/KaLM-Embedding/KaLM-Jev)、[Nano 权重](https://huggingface.co/KaLM-Embedding/KaLM-Reranker-V1-Nano-R2)、[Small](https://huggingface.co/KaLM-Embedding/KaLM-Reranker-V1-Small-R2)、[Large](https://huggingface.co/KaLM-Embedding/KaLM-Reranker-V1-Large-R2)。
15. Yang, H. **Sev-2B-preview: a one-pass decision model trained with Tree Forcing.** [模型卡、实现与详细说明](https://huggingface.co/sora42y/Sev-2B-preview)。
