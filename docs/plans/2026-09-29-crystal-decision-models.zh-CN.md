# 面向自有材料数据的 GNN＋决策模型：高效性质分类与可靠不确定性研究计划

**研究目标：** 面向用户自己的材料数据，研究能在 RTX 4090 24GB 上低成本适配的 GNN＋决策模型，争取同时实现准确分类、快速推理和可靠的不确定性输出。先测纯决策模型以建立独立基线，再验证几何融合的增量价值，并扩展至 Matbench 和 JARVIS 多性质任务。

**技术路线：** 第一阶段仅将组成／结构描述、性质问题和候选类别输入决策模型，完成零样本、监督微调及概率评测，不接入 GNN。形成独立结果后，再建立 GNN 基准，依次研究隐藏向量拼接和图 token 融合；中间层交叉注意力由前阶段证据决定。各阶段共享数据契约、划分与校准流程。

**实施工具：** Python、PyTorch、与固定模型 revision 兼容的 Transformers／PEFT、pymatgen、Matbench、JARVIS 数据解析、scikit-learn／LightGBM；GNN 对照固定为 CGCNN、ALIGNN、CGTNet-R 和 AtomNet，后续性质对照另见 4.2 节。

初稿：2026-09-29；更新：2026-09-30。状态：**仓库、文档与数据已准备，尚未实施训练**。本次补充明确的 GNN 对照、Matbench 官方逐任务 SOTA 表与 JARVIS 公开成绩表。数据清单、校验／恢复脚本、文档导出工具和 GNN 参考源码已纳入仓库；下文模型训练、融合和正式评测入口仍是待实现接口。本文所有文件路径均相对于仓库根目录，不依赖项目外的数据目录。

配套材料：[模型与硬件调研](../research/2026-09-29-decision-models-crystal-feasibility.zh-CN.md)、[MatterChat 全文阅读与本项目论述](../research/2026-09-29-matterchat-reading-notes.zh-CN.md)、[本地数据审计](../research/evidence/2026-09-29/local_data_audit.json)、[模型身份快照](../research/evidence/2026-09-29/model_revisions.json)。

## 一、背景：从结构—性质学习走向结构与任务语义协同的材料预测

材料性质预测连接原子结构与材料功能，是计算筛选和材料发现的重要环节。CGCNN、ALIGNN 等图神经网络通过原子连接及局部几何学习结构—性质关系；Matbench 和 JARVIS 则提供了电子、力学、光学等多类性质的数据基础。这些进展使材料预测从单一任务的模型开发，逐步走向覆盖多种性质、支持不同研究需求的建模体系。有关方法和数据来源见文末 [1–4]。

语言模型为这一发展提供了新的途径。它能够处理问题描述和科学语境，并利用语言预训练形成的知识与表征，为材料模型增加面向研究任务的交互入口。MatterChat 的论述由此展开：将原子结构表示接入 LLM，使模型既接收材料结构，也接收研究者的问题；性质预测、材料描述及更开放的科学问答因而可以放在同一框架中讨论。[MatterChat，Introduction 与 Discussion](https://www.nature.com/articles/s42256-026-01214-y)

这一思路的基础是两类表示的互补。图编码器描述“材料的结构是什么”，语言分支描述“当前要回答什么问题”。CrysMMNet、Hybrid-LLM-GNN 与 MatterChat 分别研究了图文联合表示、特征拼接和桥接结构表示等方式，说明材料结构可以与语言表示共同参与性质预测。[CrysMMNet](https://proceedings.mlr.press/v216/das23a.html)、[Hybrid-LLM-GNN](https://pubs.rsc.org/en/content/articlepdf/2025/dd/d4dd00199k)、[MatterChat，Fig. 1](https://www.nature.com/articles/s42256-026-01214-y)

MatterChat 还提供了值得借鉴的研究组织方式：复用预训练材料编码器与语言骨干，通过可训练桥接层建立联系，在统一模型中处理多项分类与数值预测任务，并保留组件替换的灵活性。对本项目的启发是，可以围绕共享材料表示和任务条件接口积累能力，使新性质的接入成为已有模型的适配与扩展。[MatterChat，Overview、Discussion](https://www.nature.com/articles/s42256-026-01214-y)

我们据此将 **GNN＋决策模型** 定位为结构与任务语义协同建模的一条研究路线。GNN 提供几何表示；问题描述明确目标性质、计算方法和候选类别；决策模型据此输出类别分布。对于具有语义预训练骨干的模型，进一步检验其语言表示是否有助于不同性质之间的共享学习和新数据适配。这样的任务接口也便于将预测接入研究者实际使用的材料筛选流程。

Jev 及 THIS/THAT、Laya、Kev 等决策模型提供了可用于检验这一设想的概率接口：将材料状态、性质问题和候选类别映射为类别分布。[THIS/THAT 论文](https://arxiv.org/abs/2609.23886) 本项目希望在上述多模态建模基础上，进一步实现**预测准确、推理快速、不确定性可靠，并可用单卡适配用户自有材料数据**的性质分类方案。其价值将在预测质量、概率可靠性与实际筛选收益上共同体现。

## 二、当前问题：如何将多模态预测优势转化为可负担、可信的材料决策

**第一，用户自有数据上的适配成本仍需降低。** MatterChat 本身已采用冻结材料编码器和 Mistral 7B、训练桥接层的策略；应继承其复用预训练组件的思想。论文报告的完整训练使用 8 个节点、每节点 4 张 A100，约 48 小时完成，说明单卡适配仍是值得研究的方向。这是作者运行配置，不是最低硬件要求，也不能直接等同于用户新增数据的微调成本。[MatterChat，Methods，p. 597](https://www.nature.com/articles/s42256-026-01214-y.pdf)

本项目面向的实际情形是：用户已有结构和标签，需要针对新性质或新计算方法训练模型，然后反复筛选候选材料。因此要比较在有限标签下达到目标质量所需的显存、训练 GPU 小时及校准成本。参数冻结节省了梯度和优化器状态，但桥接训练仍需经过语言骨干反传；模型规模、输入长度和训练步骤共同决定实际负担。

**第二，生成式读出的时间开销需要与批量分类需求匹配。** MatterChat 的 Methods 报告基准推理约 1.65 秒／样本；这是论文设置下的记录，不能直接当作 4090 时延。[MatterChat，Methods，p. 598](https://www.nature.com/articles/s42256-026-01214-y.pdf) 对有限类别任务，自回归生成答案的解码可以改为直接读取候选概率；我们需要测量由此节省多少端到端时间，以及是否同时保持预测质量。训练中的 teacher forcing 可并行处理目标 token，不能用推理的逐步解码机制直接解释训练成本。

效率比较也必须包括专用 GNN、GNN 集成和 LightGBM。小型 GNN 即使多次前向，也可能比约 2B 决策骨干便宜；与生成式方案相比节省时间，并不自动构成相对于所有材料预测器的优势。

**第三，预测结果需要可验证的可靠性依据。** 输出合法类别可以减少答案解析问题，但预测仍可能错误。类别概率需要通过校准、错误识别和分布外评测才能用于拒判或筛选。普通 GNN 分类头也能输出概率，并已有集成、证据学习和保形预测等方法；2026 年 MatUQ 也专门比较了材料 GNN 的不确定性方法。[MatUQ](https://www.nature.com/articles/s41524-026-02272-x) 本项目要检验的是决策模型能否以合理成本提供更可靠的概率与筛选依据。单次类别分布不能独立分解数据噪声与认知不确定性。[概率校准研究](https://arxiv.org/abs/1706.04599)、[Prior Networks](https://arxiv.org/abs/1802.10501)

**第四，继承多模态建模思路，需要分清各部分的实际贡献。** 几何表示、语言预训练、任务条件、多任务监督及新增参数都可能带来增益。元素组成不足以区分多晶型，结构文本也不自动满足几何不变性；GNN 的连续向量则需要学习对齐。与此同时，概率分类头并不自动保留开放式解释和合成建议能力。我们应通过纯决策模型、独立 GNN、同骨干普通分类头及任务语义消融，判断改善究竟来自哪里；“读懂了问题”是否改善性质分类本身也需要证据。

**第五，跨性质结果需要独立而严格的评测。** 数据库之间可能存在重复结构，金属性与带隙等标签也高度相关；预训练数据重叠、计算方法差异及不当划分都会影响结论。Matbench 多数任务属于回归，派生分类还需明确物理定义。只有固定数据协议并报告全部对照，才能判断新方案是否既准确又具有实际使用价值。

由此，本项目的核心问题是：**能否保留结构与任务语义协同、多性质共享及组件复用的优点，通过 GNN＋决策模型，在用户自有数据上同时改善预测质量、推理效率与不确定性可靠性？** 下一部分采用先纯模型、再几何融合的顺序，分别检验各部分贡献，并以同一配置的联合表现评价这一路线。

## 三、我们打算试的方案：先纯决策，再几何融合，最后检验筛选价值

方案沿用结构编码、任务条件和可训练连接器的分工，将有限类别性质任务的最终读出设为概率分布。预期贡献包括更好的材料预测、更低的适配与推理成本，以及经过检验的不确定性与拒判能力；这些都作为实验目标，而非已取得的结果。

核心科学对象是条件分布 `P(y | G, q, C)`：`G` 表示材料结构，`q` 表示性质及方法条件，`C` 表示候选类别。我们研究几何信息与任务语义的协同是否改善学习效率、跨任务适配和概率可靠性，并进一步检验这些改善能否转化为材料筛选收益。单卡训练与直接概率读出为这一研究提供可实施的技术途径。

### 3.1 两阶段架构

**阶段 A：纯决策模型，不结合 GNN。** 由结构确定性地生成组成或紧凑结构描述，连同问题与候选类别输入 THIS/THAT 等模型，直接读取概率。先测零样本，再进行材料标签监督训练／BF16 LoRA；同时建立普通文本分类器和 LightGBM 对照。这里“纯”指不使用 GNN 的权重、特征或预测；从晶体结构计算描述符仍属于输入表示。

```mermaid
flowchart LR
    A[晶体结构] --> T[组成或紧凑结构描述]
    T --> D[纯决策模型]
    Q[性质问题与候选类别] --> D
    D --> P[类别概率与独立评测]
    P --> M[形成纯模型精度和成本结论]
    M --> F[后续研究 GNN 向量拼接或图 token 融合]
    F --> K[与纯模型及独立 GNN 比较]
    K --> S[校准和筛选收益评估]
```

阶段 A 必须独立交付精度、原始／校准概率、训练 GPU 小时、推理延迟和峰值显存表。无论结果好坏都保留该结论，避免只有融合后才知道基础决策模型是否有效。

**阶段 B：在纯模型基线完成后研究 GNN 融合。** 先建立独立 GNN，再做 **图／文本隐藏向量拼接 F1**，随后做 **图 token 融合 F2**，使决策模型直接读取结构表示。中间层交叉注意力 F3 作为有证据后再开展的扩展。

决策主线选 THIS/THAT 约 1.88B，Laya／Kev 小模型作效率对照。阶段 A 使用纯模型监督微调；阶段 B 建立 CGCNN、ALIGNN、CGTNet-R 基准，正式结果补充 AtomNet 强对照。融合先使用 CGTNet-R，再以 ALIGNN 检验能否迁移到另一种图编码器，采用“本折 GNN→连接器对齐→BF16 LoRA”的训练顺序。两阶段均按 24GB 显存预算开展。

### 3.2 将概率作为核心研究对象

分类输出为 `p_k=P(y=k|structure, task)`，并可计算 `1−max(p)` 与预测熵 `−Σ p_k log p_k`，作为需要验证的不确定性分数。我们将分别报告：

- **原始概率质量**：模型自身是否比 GNN 更接近正确频率；
- **校准后的概率质量**：同样允许温度缩放后是否仍有优势；
- **错误识别与拒判效果**：不确定性高的样本是否更常出错；
- **分布外可靠性**：新组成／结构家族上是否出现高置信错误；
- **实际筛选价值**：在相同召回率或漏筛风险下，是否减少需要进一步计算的样本。

这可以发展成“面向材料筛选的概率决策模型”，但在取得证据前不称为已经解决不确定性。若目标是连续带隙或形成能，应另外建立条件分布／回归区间；分档 softmax 的熵不能直接解释成以 eV 为单位的误差条。

### 3.3 预设假说与对照

| 假说 | 核心对照 | 支持它所需的证据 |
|---|---|---|
| 纯决策模型具备材料域迁移价值 | 零样本 vs 监督微调，并与 B0/B1/B3 比较 | 在相同输入与标签预算下，得到有竞争力的精度、校准和成本 |
| GNN 几何信息能改善决策模型 | 纯文本 vs F1/F2 | 相同标签与划分上的精度／校准改善 |
| 决策训练提供额外收益 | 同骨干普通分类头、GNN＋普通材料文本编码器 vs 融合决策模型 | 排除新增参数和结构描述信息后的剩余增益 |
| 任务语义及共享学习有实际作用 | 有物理含义的问题描述 vs 不透明任务 ID；共享多任务 vs 同预算单任务 | 在固定标签预算下改善小样本适配或任务迁移，排除仅靠任务标识记忆的解释 |
| 单模型可提供有竞争力的不确定性 | GNN softmax＋温度、3 成员 GNN 集成、证据分类头 | 错误识别、风险覆盖和分布外概率质量改善 |
| 该路线有筛选价值 | 同风险预算的 GNN 与 LightGBM 筛选流程 | 召回／覆盖不降且总成本或高精度计算调用量下降 |
| 有限类别读出能减少生成开销 | 尽量匹配骨干和输入的短标签生成 vs 概率读出 | 同卡完整决策延迟及吞吐改善，且预测质量满足预设要求 |

集成对照单独记录全部训练与推理成本；“融合单次前向”和“小 GNN 多次前向”没有预设胜负。

### 3.4 面向用户自有数据的适配方式

用户提供结构、目标标签、单位及计算／实验方法后，复用固定输入接口，建立独立训练、验证和校准划分。纯决策阶段先训练 LoRA 或小模型；融合阶段优先冻结图编码器，只训练桥接层／融合头及必要的 LoRA。只有标签和验证证据充足时才解冻更多参数。新增性质先复用骨干并建立任务头、类别映射与校准器，不默认重新预训练整套模型。

用公开数据的独立任务和训练子集测量这一适配成本；小样本设置采用 `{1%,10%,100%}`，比较达到同等精度／概率质量所需的标签数、GPU 小时和显存。所有可复用预训练模型需通过数据重叠审计，图编码器训练、描述符生成和校准成本也计入。公开数据实验提供可复核结论，用户未来的新数据仍需重新验证分布与标签定义。

成本报告区分三项：一次性准备成本、新任务适配成本、每批材料推理成本。给出不同筛选规模下的 `总耗时 = 准备与适配耗时 + 材料数 × 平均预测耗时`，同时报告批量变化；避免只展示缓存后的快速前向，却忽略用户首次训练的实际负担。

### 3.5 推进顺序与预期成果

模型顺序固定为 **纯决策模型 → 独立 GNN 与 F1 → F2 → 有条件的 F3**。性质顺序则从金属性与带隙分档开始，再扩展到力学、光学、剥离能及其他有足够标签的性质。纯模型和融合模型在同一冻结划分上比较。多种电子标签属于相关任务，不把它们都当独立物理领域的成功；若要提出广泛材料泛化结论，必须在后续至少一个非电子性质上确认。

预期交付是可复现的模型、数据划分、逐样本概率、风险覆盖曲线和计算成本表。研究是否成立取决于结果，而非连接模块的复杂程度。下面给出具体任务、训练、评测与实施步骤。

### 3.6 研究贡献如何形成完整证据

从 MatterChat 的论文组织可以借鉴一种证据安排：先说明结构与语言协同为何有研究价值，再通过模型行为和多种实验说明这种协同确实发生。对本项目，相应的证据顺序应是 **任务语义与几何互补 → 多性质预测及迁移 → 概率可靠性 → 实际筛选收益与成本**。这一安排既支持材料应用，也让读者能够判断模型为什么值得采用。

首先，用纯模型、独立 GNN、F1/F2、普通分类头和任务语义消融定位增益来源。结构重排、等价问题改写、同组成不同结构等受控检查，应说明模型是否同时使用了结构与问题信息；表征可视化作为辅助，不能仅凭聚类或注意力图认定模型掌握了物理规律。

其次，在多个非重复性质及分布迁移条件下验证结果。第一批电子性质实验建立方法可行性，后续至少一个非电子性质用于检验适用范围。若主张任务语义改善迁移，还需在训练结构与测试结构隔离的前提下，将目标性质留出于源任务训练，并用限定数量的目标标签适配；此实验单列，不能把同一任务的提示词改写称为新性质泛化。

最后，在同一模型配置上联合报告精度、校准、错误识别、拒判覆盖、训练成本和推理成本，并回答一个材料研究者关心的问题：给定筛选预算和漏筛容忍度，是否能保留更多有价值的候选，或减少后续验证需求？若只有部分指标改善，应据实给出适用条件。若上述证据共同成立，研究贡献将是一个经验证的材料概率决策方法，而不仅是一组独立的性能数字。

## 四、实验与实施细节

### 4.1 数据与任务分期

#### 第一批：三个可直接对标公开记录的结构分类任务

| 任务 ID | 目标 | 规模／划分 | 协议 |
|---|---|---|---|
| `mb_mp_is_metal` | Matbench 原始 `is_metal` | 106,113；正类 46,151，负类 59,962 | 官方固定五折，主指标 ROC-AUC |
| `jv_opt_gap_official` | JARVIS OPT 官方金属／非金属二分类 | 55,713；train/val/test=44,569/5,572/5,572 | 官方 ID、标签与划分，主指标 ACC |
| `jv_mbj_gap_official` | JARVIS MBJ 官方金属／非金属二分类 | 18,167；train/val/test=14,535/1,817/1,815 | 官方 ID、标签与划分，主指标 ACC |

JARVIS 数量与划分已逐项读取官方 benchmark JSON，版本和哈希见 [公开成绩快照](../research/evidence/2026-09-30/gnn_benchmark_records.json)。实施时导入官方标签与结构版本，保留官方测试 ID；不能用 2025 大快照重新计算的标签替换历史基准。这样第一批结果可以直接与 4.2 节中的官方分类记录比较。

#### 紧随其后的自有数据扩展

| 任务 ID | 目标 | 本地规模／分布 | 协议 |
|---|---|---|---|
| `jv_opt_gap_zero` | optB88-vdW 零带隙／非零带隙 | 93,902；零带隙 67,062，非零 26,840 | 本地快照上的自定义分类，结构分组划分 |
| `jv_mbj_gap_bins` | MBJ 带隙 4 档 | 21,559；0、(0,1)、[1,3)、[3,∞) eV 分别 12,234／1,641／3,571／4,113 | 自定义有序分类，缺失标签屏蔽 |

`jv_opt_gap_zero` 的主定义沿用快照精度下的 `E_g==0`，名称明确为 DFT 零带隙，不等同于实验金属性。另预注册 0.05 与 0.10 eV 的阈值敏感性分析；不能看测试集表现再挑定义。MBJ 分档是研究中的筛选条件，不是通用材料分类标准。

仓库内的数据入口：

```text
data/raw/matbench/matbench_mp_is_metal.json.gz
data/prepared/matbench_mp_is_metal/graphs.npz
data/raw/jarvis/jdft_3d-9-24-2025.json.zip
configs/data/sources.yaml
data/manifest.json
```

所需数据已作为普通文件副本放入项目，来源、大小和 SHA-256 统一记录在 `data/manifest.json`；原数据源未改动。图缓存只在元素编码、PBC、cutoff、邻居截断及结构 ID 通过核对后复用，其已有折内 train/val 划分不能替代独立校准集。Git 跟踪清单和恢复入口，完整数据通过仓库的 [数据 Release](https://github.com/AI4QC/matdicision/releases/tag/data-v2026.09.29) 交付；克隆后按 README 下载并解包，或运行 `python scripts/manage_data.py fetch` 从上游恢复原始数据。

#### 后续覆盖 Matbench 全部 13 个性质任务

官方 v0.1 是 **3 个分类＋10 个回归**。扩展时保留原始回归指标，并单列派生分类，不能将派生分类成绩提交或描述为官方回归榜单成绩。

| 官方任务 | 样本数 | 类型／输入 | 后续扩展方式 |
|---|---:|---|---|
| `mp_is_metal` | 106,113 | 分类／结构 | 第一批 |
| `expt_is_metal` | 4,921 | 分类／组成 | 第二批；低数据量与实验标签迁移 |
| `glass` | 5,680 | 分类／组成 | 第二批；玻璃形成能力，不声称晶体结构任务 |
| `mp_gap` | 106,113 | 回归／结构 | 带隙分档；同时保留 MAE，禁止向同一结构的金属测试任务泄漏辅助标签 |
| `expt_gap` | 4,604 | 回归／组成 | 实验带隙分档，计算带隙与实验带隙分开建任务 |
| `log_kvrh` | 10,987 | 回归／结构 | 恢复 `K=10^y` 后定义工程分档；保留原 log 空间 MAE |
| `log_gvrh` | 10,987 | 回归／结构 | 恢复 `G=10^y` 后定义工程分档；负／无效值另审计 |
| `dielectric` | 4,764 | 回归／结构 | 官方目标是折射率 `n`；可研究高折射率筛选，不误写成静态介电常数 |
| `jdft2d` | 636 | 回归／结构 | 剥离能阈值筛选；阈值和单位预注册，小数据量置信区间单列 |
| `phonons` | 1,265 | 回归／结构 | 最高声子 DOS 峰频率分档；不能据此判定有无虚频或动力学稳定性 |
| `mp_e_form` | 132,752 | 回归／结构 | 形成能等级及辅助回归；不将负形成能标成稳定 |
| `perovskites` | 18,928 | 回归／结构 | 形成能等级；单位为 eV/unit cell，与 eV/atom 区分 |
| `steels` | 312 | 回归／组成 | 屈服强度等级探索，小样本阶段最后开展 |

规模、输入与目标定义来源：[官方元数据](https://github.com/materialsproject/matbench/blob/main/matbench/matbench_v0.1_dataset_metadata.json)。`data/raw/matbench/` 已包含全部 13 个任务：九个结构任务来自原始文件副本，四个组成任务从官方来源补齐，全部通过 registry 的 SHA-256 校验。九个结构任务的已有图与折数据一并保存在 `data/prepared/`。文件齐全不等于标签质量审查、几何有效性和正式研究划分已经完成。

分档优先使用明确的物理／应用阈值并保存文献或工程需求依据。缺乏依据时，仅使用训练集估计的分位数定义探索性任务，并保存每折边界；不能把测试数据用于确定分位数或声称跨折类别完全同义。

组成任务没有可靠晶体结构时使用组成编码分支，或退化为文本／组成分类器，不构造虚假的晶体图。多模态模型需训练 modality mask；未经训练的零图向量不是合格的缺失模态方案。

#### JARVIS 后续扩展

依次考虑低凸包距离筛选、弹性分档、SLME 筛选、净磁矩阈值，再考虑有足够标签的其他性质。每个任务先审查单位、计算方法、异常值、样本数及类别比例。不能从总磁矩推断完整磁序，不能把空值当作负类。

Matbench Discovery/WBM 单列第三阶段，可用于稳定性发现；采用其独立基准约定，不与 Matbench v0.1 混用。所需的五个 WBM／MP 快照已保存在 `data/raw/matbench_discovery/`，具体版本与哈希见数据清单。

### 4.2 模型与融合矩阵

#### 明确要比较的 GNN

**公开精度直接采用 Matbench 官方榜单与 JARVIS 文献记录，作为已有可靠基准。** 本地实验集中回答新增分类任务、单卡成本、概率校准和融合增益，不以重跑全部历史模型作为研究启动条件。对照模型及其用途固定如下。

| 模型 | 为什么选择它 | 本项目的对照安排 |
|---|---|---|
| **CGCNN v2019** | Matbench `mp_is_metal` 官方榜首；经典晶体图模型 | B2a：第一批三个分类任务，实测精度、概率和 4090 成本 |
| **ALIGNN** | 显式键角／线图；JARVIS 官方分类记录；已有图文融合先例 | B2b：同一批任务；第二个融合骨干；温度缩放与集成的主对照 |
| **CGTNet-R** | 仓库已有参考实现，便于提取节点／图表示 | B2c：独立分类器与 F1/F2 共用同一编码器，定位融合增益；公开 SOTA 表不为它预填成绩 |
| **AtomNet（Simply）** | 2026 年强 GNN 文献基准；作者报告使用 RTX 4090 24GB 训练 | B2d：阶段 B 正式结果的强对照，使用同一分类头接口与数据划分；其回归文献成绩见下表 |
| **coGN／coNGN、MEGNet** | Matbench 多个结构回归任务的官方领先模型 | 后续性质精度采用榜单记录；扩展到带隙／形成能时优先本地运行 coGN，弹性与声子分别对照 coNGN、MEGNet |
| **Matformer、PotNet、i/eComFormer** | 周期图 Transformer、长程势信息与几何完整表示等代表路线 | JARVIS 文献精度横向对照；需要新增分类／效率指标时再运行相应实现 |
| **MGT** | 2026 年多视角几何 Transformer，带自监督预训练 | 文献强参照；单列预训练设置，比较时同时记录预训练与适配成本 |

首轮先运行 B2a–c；正式融合结论包含 B2d，避免只与较早的 GNN 比较。每个融合模型都与**相同图骨干的独立分类器**比较；CGTNet-R 的改进不能用另一个较弱图骨干来代替对照。AtomNet 的 4090 训练记录来自其原论文，具体显存、训练时间和分类性能仍由本项目测量。[28]

#### Matbench 官方 SOTA：逐任务榜单快照

下表采用 **2026-09-30 读取的官方 Individual Task Leaderboard**，覆盖已收录的通用与专用算法，固定到官方仓库 commit `936176db18ca4cd7b38cbd957c017a5bac770c6b`。分类为 ROC-AUC（越高越好），回归为 MAE（越低越好）；数值为官方五折均值。任务名省略 `matbench_`。来源：[官方逐任务榜目录](https://github.com/materialsproject/matbench/tree/936176db18ca4cd7b38cbd957c017a5bac770c6b/docs_src/Leaderboards%20Per-Task)、[逐条来源与标准差](../research/evidence/2026-09-30/matbench_official_best.csv)。[25]

| 任务 | 官方已收录最佳模型 | 模型类型 | 指标／单位 | 最佳记录 |
|---|---|---|---|---:|
| `mp_is_metal` | CGCNN v2019 | GNN | ROC-AUC ↑ | **0.9520** |
| `expt_is_metal` | Darwin | 语言模型 | ROC-AUC ↑ | **0.9598** |
| `glass` | MODNet v0.1.12 | 描述符神经网络 | ROC-AUC ↑ | **0.9603** |
| `mp_gap` | coGN | GNN | MAE／eV ↓ | **0.1559** |
| `expt_gap` | Darwin | 语言模型 | MAE／eV ↓ | **0.2865** |
| `log_kvrh` | coNGN | GNN | MAE／log₁₀(GPa) ↓ | **0.0491** |
| `log_gvrh` | coNGN | GNN | MAE／log₁₀(GPa) ↓ | **0.0670** |
| `dielectric` | MODNet v0.1.12 | 描述符神经网络 | 折射率 MAE／无量纲 ↓ | **0.2711** |
| `jdft2d` | MODNet v0.1.12 | 描述符神经网络 | MAE／meV/atom ↓ | **33.1918** |
| `phonons` | MEGNet（kgcnn v2.1.0） | GNN | MAE／cm⁻¹ ↓ | **28.7606** |
| `perovskites` | coGN | GNN | MAE／eV/unit cell ↓ | **0.0269** |
| `mp_e_form` | coGN | GNN | MAE／eV/atom ↓ | **0.0170** |
| `steels` | TPOT-Mat | 自动机器学习 | MAE／MPa ↓ | **79.9468** |

主页的通用算法汇总表与逐任务榜覆盖范围不同：后者在 `expt_is_metal`、`expt_gap`、`steels` 上分别收录 Darwin、Darwin、TPOT-Mat 的更优记录。这里按逐任务榜填写，保留非 GNN 领先模型作为总体性能目标。`mp_is_metal` 的主要 GNN 官方记录另为：CGCNN **0.9520 ± 0.0074**、ALIGNN **0.9128 ± 0.0015**、coGN **0.9124 ± 0.0023**；± 表示折间标准差。引用的是官方已收录记录，不将未提交该榜单的论文统称为落后于它。

官方分类分数按原提交与记分接口引用；本项目另保存连续概率与离散类别，分别报告连续概率 ROC-AUC 和与历史提交一致的记分口径。回归任务在扩展阶段保留对应的数值读出与 MAE，分档分类结果另列。

#### JARVIS 官方分类记录：第一批的直接目标

两列均为 **ACC（越高越好）**，直接来自 NIST JARVIS-Leaderboard。OPT 与 MBJ 是两个不同计算方法下的任务；表中总样本数和固定划分已在 4.1 节列出。[OPT 官方页面](https://pages.nist.gov/jarvis_leaderboard/AI/SinglePropertyClass/dft_3d_optb88vdw_bandgap/)、[MBJ 官方页面](https://pages.nist.gov/jarvis_leaderboard/AI/SinglePropertyClass/dft_3d_mbj_bandgap/)。[26]

| 模型 | 类型 | OPT 二分类 ACC | MBJ 二分类 ACC |
|---|---|---:|---:|
| ALIGNN（`alignn_model`） | GNN | **0.9327** | **0.9229** |
| matminer RF | 描述符＋随机森林 | 0.9318 | 0.9328 |
| matminer XGBoost | 描述符＋梯度提升树 | **0.9361** | **0.9399** |

保留树模型成绩是为了明确实际竞争目标：融合模型既要与 GNN 比，也要与这些成本较低且已有可靠成绩的分类器比较。2025 大快照上的零带隙分类和 MBJ 四档任务使用独立结果表。

#### JARVIS 文献记录：后续数值性质与强 GNN 对照

以下均为 **MAE（越低越好）**。形成能与总能单位为 eV/atom；OPT、MBJ 带隙单位为 eV；凸包距离列沿用原表的 eV 标注。A 指 AtomNet 原论文 Table 1，M 指 MGT Supplementary Table 2；按各行来源保留作者报告的数值，不把不同论文的统计方式合并成一次统一复现。[A：原表](https://www.nature.com/articles/s41524-026-02131-9/tables/1)、[M：补充材料，第 5 页](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41467-026-73627-7/MediaObjects/41467_2026_73627_MOESM1_ESM.pdf)。[28,29]

| 模型 | 形成能 | 总能 | OPT 带隙 | MBJ 带隙 | 凸包距离 | 来源 |
|---|---:|---:|---:|---:|---:|---|
| CGCNN | 0.0630 | 0.078 | 0.200 | 0.41 | 0.17 | M |
| ALIGNN | 0.0331 | 0.037 | 0.142 | 0.31 | 0.076 | M |
| Matformer | 0.0325 | 0.035 | 0.137 | 0.30 | 0.064 | A、M |
| PotNet | 0.0294 | 0.032 | 0.127 | 0.27 | 0.055 | A、M |
| eComFormer | 0.0284 | 0.032 | 0.124 | 0.28 | 0.044 | A |
| iComFormer | 0.0272 | 0.0288 | 0.122 | 0.26 | 0.047 | A |
| Crystalformer | 0.0263 | 0.0279 | 0.117 | 0.242 | 0.0444 | A |
| CartNet | 0.0271 | 0.0266 | 0.115 | 0.253 | 0.0439 | A |
| AtomNet（Simply） | **0.0250** | **0.0258** | **0.107** | 0.235 | **0.0350** | A |
| MGT（含自监督预训练） | 0.0261 | 0.0273 | 0.114 | **0.19** | 0.038 | M |

粗体仅表示这张文献记录表的列最小值。AtomNet 的自身结果为十个种子去掉最大／最小值后的均值；MGT 表 S2 为 seed 123 的记录，其表 S10 另报十种子 MBJ MAE **0.20 ± 0.02 eV**、OPT MAE **0.115 ± 0.005 eV**。这些统计信息随引用一并保留。A 的形成能／OPT／总能 train/val/test 为 44,579/5,572/5,572，MBJ 为 14,538/1,817/1,817；M 表 S6 的训练数分别为 44,578 与 14,537，验证／测试数相同。回归文献划分与上面的官方分类划分各自沿用，按目标任务选择对应记录。

实施时在公开精度表后增加本项目的 D1、D2、B2a–d、F1、F2 行；单卡耗时、显存、NLL、Brier、ECE 和风险覆盖率另用同机实测表呈现。由此分别回答“准确率是否达到已有水平”和“用户新数据适配是否更快、更可靠”。

#### 必须建立的对照

| ID | 输入／模型 | 要隔离的问题 |
|---|---|---|
| B0 | 多数类、分层随机预测 | 类别不均衡造成的虚高成绩 |
| B1 | 组成／结构数值描述符＋LightGBM | 廉价特征分类器是否已经足够 |
| B2a–d | CGCNN、ALIGNN、CGTNet-R、AtomNet＋普通分类头 | 公开领先分类器、融合骨干与近期强 GNN 的独立预测能力 |
| B3 | 小型文本编码器或对应基础骨干＋普通分类头 | 决策训练是否比普通文本分类有效 |
| D1 | THIS/THAT 1.0／1.2，紧凑结构文本 | 用户指定路线的直接可行性 |
| D2 | Laya-typed-decisions 或 Kev-0.8B，同输入 | 模型规模和可训练实现的效率对照 |
| F1 | GNN 图向量＋决策骨干隐藏向量拼接 | 低成本融合能否获益 |
| F2 | GNN 节点→查询池化／投影→决策模型图 token | 推荐的几何条件决策路线 |
| F3 | 少量中间层交叉注意力 | F2 之后的条件扩展 |

执行顺序为先完成 **B0/B1/B3＋D1/D2**，形成不含 GNN 的独立结果；随后才开展 **B2＋F1/F2**。另设有限规模的生成式读出效率对照：输出限制为最短合法类别，并记录输出 token 数和解析失败率，避免用冗长解释人为放大速度差。MatterChat 原始训练配置用于说明研究背景，不以完整复现其多节点训练作为本项目起点；若可用权重、数据重叠审计和 24GB 推理适配通过，可追加其直接推理结果。使用不同骨干的比较只能说明整套系统成本，不能单独归因于决策头。

候选模型范围较大，初筛只跑单种子与固定开发子集；正式实验以 1 个约 2B 决策模型、1 个小决策模型、B0–B3、F1、F2 为核心。NanoJev 与 Kev-4B 留作后续补充，不一次性展开全部组合。Matbench 正式比较的候选家族预先固定；版本、超参数与校准在各外折的内层独立选择，不能因 fold-0 的开发结果接触了其他外折测试标签，就把该选型当作全五折无泄漏的最终选择。

#### F1 详细约定

`g ∈ R^d_g` 为图级不变量，`h ∈ R^d_l` 为材料描述与问题对应的隐藏向量；两侧分别归一化和投影，拼接后预测。第一轮冻结两个编码器并缓存，随后对最优配置微调。

新增参数数量要与加宽的 GNN MLP 对齐比较；另加 GNN＋结构全局数值特征、GNN＋MatBERT 的对照，以排除“只是补空间群／容量”的解释。F1 中新头承担分类，明确它与原生 typed head 的区别。

#### F2 详细约定

```text
structure → GNN.encode → H_nodes [N, d_g]
H_nodes → QueryPool(m=8) → [B, 8, d_g]
→ projector → graph_tokens [B, 8, 2048]
graph_tokens + question/option embeddings → THIS/THAT backbone
→ decision-slot hidden states → candidate logits → probability
```

每条材料先只问一个问题，验证后再拓展多问题。来源、物理量、单位、计算方法和类别含义写入问题；未知性质值不进入输入。图 token 位置、attention mask、padding、decision-slot 索引与标签映射均通过专门检查。

结构通道优先使用 CGTNet-R/E 的标量节点表示。CGTNet-X 的 `encode_conditioned` 随 task_id 改变，不能假定一次编码可服务所有问题；如使用该分支，缓存键包含任务且报告重编码成本。实际接入点来自当前本地 `cgtnet_next/models.py` 的 `encode`、`pool_nodes`，不直接假设集群 XG 权重兼容。

训练分三步：

1. **GNN 预训练／监督训练**：只使用当前评测允许的训练结构与标签；得到每折独立 checkpoint。
2. **连接器训练**：冻结 GNN 和决策骨干，只训练 QueryPool／projector／必要的小决策增量头；骨干保留对输入的梯度传播。
3. **领域联合微调**：加入决策骨干 LoRA；若验证结果支持，再解冻 GNN 最后一块。首轮不同时全量训练两个骨干。

若已存在外部预训练 GNN，分为“外部预训练迁移”独立实验，并审计其训练集包含哪些评测结构／标签。严格无重叠结果只使用可证明合规的模型，不能将旧形成能 checkpoint 默认当作无泄漏基线。

对等变模型的矢量／高阶张量先做不变量读出；不能直接展平旋转相关分量。QueryPool 不引入依赖输入原子序号的位置编码。

#### F3 和进一步扩展

只在 F2 的验证表现超过简单融合或存在明确结构信息瓶颈后，添加 1–2 个带门控的 cross-attention 模块。图 token 数比较 `{1,8,16}`；跨层融合位置只做预注册的小规模搜索，避免任意网格耗尽单卡预算。

相关先例见 [Hybrid-LLM-GNN](https://pubs.rsc.org/en/content/articlepdf/2025/dd/d4dd00199k)、[MatterChat](https://www.nature.com/articles/s42256-026-01214-y) 和调研第 7 节。这些工作支持接法可行，是否适合材料决策分类需要本项目验证。

### 4.3 训练目标、不确定性评测与数据划分

#### 监督目标

第一轮直接使用交叉熵／二元交叉熵，不为已有可靠标签的静态分类任务额外构造 RL 环境。有序分档可比较普通 CE 与累计有序分类损失；前者是默认基线。

多任务缺失标签采用 `m_it` 掩码，并按任务归一化，防止 10 万条标签的任务淹没小任务：

`L = Σ_t w_t · [Σ_i m_it CE(logits_it, y_it) / Σ_i m_it]`。

批内没有标签的任务不计算该项，分母不能为零。第一轮 `w_t=1/T`；采样和类别权重仅由训练集确定。Brier 作为评测指标；额外 Brier 损失和 RLCD 只在 CE 基线后单独比较，不默认能改善分布外校准。

连续标签可保留辅助回归头，采用每任务训练集尺度归一化的 Huber／MAE；所有模型给予相同辅助标签预算，并专门报告“仅分类”与“分类＋回归”消融。

#### 不确定性实验：输出概率之后还要验证什么

本项目默认不确定性输出是完整类别分布和由其派生的分数。单模型的高熵可能来自类别重叠、标签噪声、能力不足或分布迁移，无法仅凭这一分布将原因区分。正确性概率也不是单条材料性质的物理测量误差。

| 对照 | 输出与成本 | 用途 |
|---|---|---|
| GNN 普通分类头 | 一次前向，softmax／sigmoid | 最基础的原生概率对照 |
| GNN＋温度缩放 | 一次前向，加一个标量缩放 | 排除校准后处理本身造成的优势 |
| 3 成员 GNN 集成 | 平均概率、成员分歧；三套训练／前向成本 | 认知不确定性的实用参照，不能假定比 2B 单模型更贵 |
| GNN＋Dirichlet 证据头 | 一次前向，分布参数及证据强度 | 与另一种单次前向不确定性方法比较，仍需检查分布外失效 |
| 决策模型／F1／F2 | 原始及校准概率、熵和最大类概率 | 判断原生读出与融合是否改善概率可靠性 |
| 保形预测后处理 | 从概率构造候选标签集合 | 比较相同覆盖目标下集合大小与拒判比例 |

方法依据：[Deep Ensembles](https://arxiv.org/abs/1612.01474)、[Evidential Deep Learning](https://arxiv.org/abs/1806.01768)、[Conformal Prediction](https://arxiv.org/abs/2107.07511)。证据方法和集成只是对照，并非默认可信的真值。

具体协议：

1. 对每个模型同时保存 raw logits、raw probability、calibrated probability，避免只报告校准后最好的一行。温度缩放与不确定性方法获得相同开发预算。
2. 以 NLL／Brier 为主要概率指标，ECE 和可靠性图为辅助；另报告高置信错误率，例如 `p_max≥0.9` 但预测错误的比例及该置信区间的覆盖数。
3. 以错误识别 AUROC/AUPRC、风险—覆盖曲线及曲线下面积评估拒判。标签分布变化时报告随机拒判、恒定概率参照。
4. 做组成／结构家族留出，必要时增加元素留出和 MP→JARVIS 迁移；同时报告精度退化和校准退化。高熵不被预先认定为 OOD 检测器。
5. 保形实验将原 cal 再分成温度拟合集与独立 conformal calibration 集，或者使用严格的交叉拟合。预设 90%/95% 的标签集合覆盖率，报告实际覆盖与平均集合大小。有限样本保证依赖可交换性，普通方法不保证未知分布迁移后的覆盖；多任务边际覆盖也不等于所有性质同时覆盖。
6. 筛选实验固定高性能材料的召回目标，在校准集确定保留／排除／拒判策略，再在 test 上核对漏筛率和追加计算数量。第一阶段用既有标签作离线评估，不宣称已经减少真实 DFT 运行成本；真实计算闭环单列后续研究。
7. 对连续性质另比较均值／方差或分位数回归头及保形区间，报告区间覆盖和宽度；不能以离散类别概率直接替代连续不确定性。

优先验证“单模型概率是否在同等成本下具有竞争力”，并区分这个问题与“是否具有严格的不确定性保证”。

#### 四种评测协议

1. **官方 Matbench 单任务协议**：每个外折 test ID 完全保留；在官方 train 内划分训练／调参／校准，建议比例 85/10/5。官方 test 不参与特征选择、阈值设定、校准和早停，最后按官方接口产生预测与分数。
2. **JARVIS 官方分类协议**：使用官方 benchmark JSON 中的 train/val/test ID 与二分类标签；val 用于模型选择，cal 仅从官方 train 内划出，所有本地模型共享这次划分并报告实际训练数量。官方 test 保持不变，主指标为 ACC，同时记录完整概率指标。公开记录用于直接精度比较，本地新增划分与校准成本单列。
3. **JARVIS 自有数据分组协议**：用于大快照零带隙分类、MBJ 四档和分布迁移实验。按近重复结构与化学组成关系建立组，目标比例 train/val/cal/test=70/10/10/10，兼顾分层；保存实际组数与各类数。切分先于文本扩写、描述符拟合和表示学习。结构分组可能导致比例偏离，明确报告。
4. **跨性质／跨库协议**：同一结构跨任务的所有记录必须被联合审计。评估某个 Matbench 外折时，将该折测试结构从所有辅助训练数据中剔除；验证／校准结构也不能以另一性质的监督标签进入训练。联合多任务实验另设全局 group split，不能声称一套混合划分同时等于所有官方五折。

`mp_gap` 与 `mp_is_metal` 高度关联，特别防止同一结构的带隙标签泄漏。缺失源 ID 时使用结构匹配；先用组成／粗结构 hash 缩小候选，再用固定容差结构匹配，报告冲突与未匹配条目。

严禁输入：目标性质、它的阈值转换、同义文字、未来计算输出、带标签的数据库介绍，以及可作为检索捷径的原始材料 ID。缓存文件按 source hash、split hash、encoder checkpoint、representation version、task_id（需要时）命名。

### 4.4 RTX 4090 起始配置与资源门槛

目标：**RTX 4090 24GB；初期单进程、单卡**。理论显存预算不是实测，所有配置先跑完整 forward/backward/optimizer step，再决定规模。

```yaml
hardware:
  gpu: RTX_4090_24GB
  device: cuda:0
  world_size: 1
model:
  family: this_that
  candidate_releases: ["1.0", "1.2"]
  dtype: bfloat16
  quantization: none
  use_cache_during_training: false
  decision_logits_only: true
graph:
  enabled: false
fusion:
  mode: none
train:
  max_text_tokens: 512
  microbatch_materials: 2
  questions_per_material: 1
  gradient_accumulation: 16
  effective_batch_materials: 32
  gradient_checkpointing: true
  lora_rank: 16
  lora_alpha: 32
  lora_dropout: 0.05
  lora_lr: 0.00002
  weight_decay: 0.01
  warmup_ratio: 0.05
  gradient_clip_norm: 1.0
  max_epochs_initial: 5
  early_stopping_patience: 2
  seed: 17
```

此为阶段 A 的纯决策模型拟定配置，不加载 GNN。LoRA target modules 由模型模块枚举后填写，不能默认普通 Qwen 层名覆盖 DeltaNet。学习率在训练内验证集最多比较 `{2e-5, 1e-4}`。实际有效批量为 `microbatch × accumulation × world_size`，多问题展开数另报，不能把问题数当作独立材料数。

阶段 B 进入 F2 时，才在独立实验配置中启用以下覆盖项，并重新测量显存：

```yaml
graph:
  enabled: true
  encoder: cgtnet_scalar_adapter
  pretrained_source: fold_training_only
  frozen: true
  max_nodes_per_batch: profile_before_setting
  max_edges_per_batch: profile_before_setting
fusion:
  mode: graph_tokens
  graph_tokens: 8
  projector_hidden: 512
train:
  projector_lr: 0.0005
```

显存扫描先覆盖纯模型：长度 `{256,512,1024}`、材料微批量 `{1,2,4}`，先单问题，再验证三问题成本；进入融合阶段后再增加节点和边数分桶。记录 `max_memory_allocated`、`max_memory_reserved`、step time、tokens/s、materials/s、questions/s、实际 dtype 和 trainable params。完成若干步并包括首个优化器状态分配、评估及保存路径；不能用一次纯前向估算训练显存。

初始预期：纯 1.88B BF16 LoRA 约 8–18 GiB；冻结 GNN 的 F2 约 12–20 GiB。**峰值 reserved ≤20 GiB、无 NaN、关键参数梯度有效**后才扩展。超出时先降微批量／token 长度／图大小预算；梯度累积维持总批量。QLoRA 是独立比较，不作为默认，因为需验证概率与核兼容性。

F1 可分阶段提取两侧特征，单独训练融合头；缓存必须逐折生成。冻结图编码器能省 GNN 激活，但冻结语言骨干仍需要反传到图 token，不能忽略这部分激活。

不承诺未测量的“几小时训完”。初筛预算暂定最多 12 GPU 小时，得到 200 个稳定训练步后按 `训练步数×实测步时＋验证耗时` 给出完整预算；正式五折和三随机种子只对入选配置安排。若初筛到预算仍未形成结论，保存 checkpoint 与报告，不将未收敛成绩作为最终性能。

### 4.5 实施任务与交付检查

#### Task 1：冻结数据和模型身份

**已具备：** `configs/data/sources.yaml`、`data/manifest.json`、数据副本及 `scripts/manage_data.py`。**待实现：** `configs/tasks/phase1.yaml`、`src/matdecision/data/audit.py`、`reports/data_inventory.json`。

1. 从已核实路径建立只读数据清单，记录内容 hash、许可证来源、版本和结构 ID。
2. 完整检查结构有效性、缺失、边界值、重复、类别计数；拒绝把 `na` 转成 0。为新增 JARVIS 官方任务导入已核实的 benchmark JSON，恢复其对应版本结构并核对 ID；缺失项从对应上游版本补齐。
3. 固定模型代码 commit、权重 revision、tokenizer、许可及基础模型来源；NanoJev 另记录 checkpoint 子路径。
4. 将所有后续任务登记为 `input_modality`、`target_kind`、`units`、`method`、`label_transform`、`metric`；组成与结构任务分支明确。

**验收：** Matbench 与本地大快照数量能重现已有审计；JARVIS 官方分类数量与 4.1 节固定划分一致；未通过结构检查的条目有逐 ID 原因。有限数值数量不等于最终可训练数量。

#### Task 2：建立划分与标签契约

**Create:** `src/matdecision/data/splits.py`、`src/matdecision/data/labels.py`、`tests/test_split_leakage.py`、`tests/test_labels.py`、`artifacts/splits/`。

1. 导入官方 Matbench 五折 ID，生成折内调参与校准划分。
2. 导入 JARVIS 官方分类划分与标签，并在 train 内划出校准集；自有数据扩展另建分组划分，冻结标签边界和顺序。
3. 写跨任务重叠审计；验证 MP 金属性测试结构不能通过 MP 带隙等辅助标签进入训练。
4. 对缺失值、分档边界、原子数单位转换和 label mask 写有意义的检查。

**拟定检查：** `python -m pytest tests/test_split_leakage.py tests/test_labels.py -q`。期望：无 train/test、train/cal、train/val 结构泄漏，分档在 0/1/3 eV 的边界唯一确定。

#### Task 3：实现纯决策模型的材料表示

**Create:** `src/matdecision/data/representations.py`、`tests/test_crystal_invariance.py`、`reports/representation_audit.json`。

1. 实现组成、紧凑结构描述和完整坐标三种表示，记录 token 分布与溢出比例。
2. 固定字段、单位、精度、对称性容差；排除目标性质、材料 ID 和后验信息。
3. 检查刚体旋转、周期平移、原子重排及等价晶胞变化对描述与预测的影响；不假定文本模型天然满足几何不变性。
4. 只生成确定性描述符／文本；本任务不依赖图编码器或图特征缓存。

**验收：** 无静默截断原子、无性质泄漏，表示来源和信息损失可追溯。

#### Task 4：建立纯决策模型与普通分类基线

**Create:** `src/matdecision/models/tabular.py`、`src/matdecision/models/text_classifier.py`、`src/matdecision/models/decision_backbone.py`、`src/matdecision/train.py`、`configs/models/`、`configs/experiments/d1_pure_decision.yaml`。

1. 运行 B0/B1/B3；D1/D2 不加载 GNN，保存逐样本预测。
2. 在同一开发集上比较 THIS/THAT 1.0 与 1.2、Laya 与 Kev-0.8B 的零样本及短程微调表现。
3. 对照同骨干普通分类头；不能只比较零样本 Laya 与已经微调 THIS/THAT。
4. THIS/THAT 绕过只支持推理的 NumPy/no_grad 路径，保留 decision-slot tensor；冻结大词表 embedding，输出只计算候选得分。

**验收：** trainable 参数、梯度、标签顺序、损失下降及保存恢复后的预测一致性均有记录。

#### Task 5：先完成纯模型硬件实测与独立评测

**Create:** `scripts/profile_training.py`、`configs/hardware/rtx4090_24gb.yaml`、`src/matdecision/evaluate.py`、`src/matdecision/calibrate.py`、`src/matdecision/benchmark.py`、`reports/pure_decision_results.md`、`reports/gpu_profile_pure.json`。

1. 验证环境和混合注意力核，对 Task 4 的纯模型执行完整训练步显存扫描。
2. 在 Matbench fold-0 官方训练部分抽取固定 10,000 条训练、2,000 条开发样本；JARVIS 从其 train 抽 10,000 条，开发样本只来自 val。工程初筛不打开正式 test，独立 cal 也不用于调参。
3. 同一表示与候选配置使用相同样本子集和搜索预算；运行 200 个稳定步测速度，再完成短程训练。Matbench pilot 只验证工程可行性，不能把 fold-0 的人工精度选型直接推广到其他外折；正式五折按预设候选家族各自进行内层选择。
4. 按冻结协议完成入选纯模型的第一批正式分类评测及独立校准，复用 Task 9 的指标定义。报告零样本与微调结果、原始／校准概率、训练 GPU 小时、端到端延迟、吞吐和峰值显存；此时的结论限定于纯模型及已有非 GNN 对照。
5. 形成阶段 A 独立报告并锁定配置、划分和预测文件。融合阶段不得依据已公布的测试分数调整结构、超参数或阈值；只使用预设开发流程。

**拟定命令：**

```bash
python scripts/profile_training.py --config configs/experiments/d1_pure_decision.yaml --lengths 256 512 1024 --microbatches 1 2 4
python -m matdecision.train --config configs/experiments/d1_pure_decision.yaml --stage pilot --seed 17
```

**验收：** 不依赖 GNN 即可复现纯模型结果，并能回答“是否值得微调、概率是否可靠、4090 是否装得下、实际需要多少时间”。

#### Task 6：建立独立 GNN 基准并完成特征拼接 F1

**Create:** `src/matdecision/encoders/cgtnet_adapter.py`、`src/matdecision/encoders/cgcnn_adapter.py`、`src/matdecision/encoders/alignn_adapter.py`、`src/matdecision/encoders/atomnet_adapter.py`、`src/matdecision/models/gnn_classifier.py`、`src/matdecision/models/late_fusion.py`、`configs/experiments/f1_concat.yaml`、`reports/f1_validation.md`。

**Read-only reference:** `vendor/cgtnet/cgtnet_next/models.py`；通过独立适配器接入。来源和文件哈希保存在 `vendor/cgtnet/source_manifest.json`，参考源码尚未与决策模型集成。

1. 实现标量节点／图向量适配器，核对 checkpoint、类名与任务条件行为；按相同划分训练 B2a（CGCNN）、B2b（ALIGNN）、B2c（CGTNet-R），正式结果补充 B2d（AtomNet Simply）。公开精度沿用 4.2 节表格，本地训练输出额外的概率、成本和新任务成绩；审计预训练数据重叠。
2. 验证旋转、周期平移、原子重排与等价超胞下的标量预测／图表示；不使用未经处理的方向相关分量。
3. 每折分别提取冻结图与纯决策模型 embedding，按材料 ID 对齐；训练归一化／投影／融合头，对照相同容量的 GNN 头。
4. 加入全局数值描述符融合、MatBERT 融合、移除／错配文本的消融。
5. 分别报告 GNN 训练、两侧特征提取和融合头训练成本，与 Task 5 的纯模型结果直接比较。

**验收：** 在匹配数据和算力条件下判断是否存在融合增益；不从测试集选层、选池化或选模型。

#### Task 7：实施图 token 融合 F2

**Create:** `src/matdecision/models/graph_projector.py`、`src/matdecision/models/graph_decider.py`、`tests/test_fusion_gradients.py`、`tests/test_question_isolation.py`、`configs/experiments/f2_graph_tokens.yaml`。

1. QueryPool 以节点集合为输入，输出 8 个固定查询表示，投影至骨干隐藏维度。
2. 建立 `inputs_embeds` 路径，正确更新决策位置和 padding；每条材料单问题起步。
3. 冻结两侧骨干训练 connector；确认 connector 的梯度经过冻结语言骨干传播。
4. 接入 LoRA，测完整训练步显存；保存 connector、adapter、label mapping、tokenizer 和配置。
5. 验证问题顺序／候选顺序变化后按语义映射的概率；若多问题互相影响，独立问题行作为默认实现，不能以错误 mask 换速度。

**验收：** 梯度有效、无多问题标签泄漏、候选概率归一化、重载一致、几何不变性与峰值显存达标。

#### Task 8：重新核算融合显存与增量成本

**Create:** `reports/gpu_profile_fusion.json`、`reports/fusion_cost_comparison.md`；复用 Task 5 的 profiling 与训练入口。

1. 对 Task 6/7 的 F1/F2 重新扫描完整训练步显存，计入图节点／边数和连接器反传激活。
2. 使用与纯模型相同的开发样本、硬件和停止规则；分别记录表示变化与融合方式带来的增益。
3. 对照纯模型、独立 GNN、F1/F2 的累计训练 GPU 小时及推理成本；同时列增量适配成本和包含 GNN 训练／特征提取的总成本。
4. 只有显存和验证结果支持时才扩大训练；不能以纯 LoRA 的峰值代替融合峰值。

**拟定命令：**

```bash
python scripts/profile_training.py --config configs/experiments/f2_graph_tokens.yaml --lengths 256 512 1024 --microbatches 1 2 4
python -m matdecision.train --config configs/experiments/f2_graph_tokens.yaml --stage pilot --seed 17
```

**验收：** 4090 上纯模型和融合模型的成本可直接比较，增加 GNN 的收益与代价均可追溯。

#### Task 9：统一正式评测、概率校准与筛选收益

**Create:** `src/matdecision/evaluate.py`、`src/matdecision/calibrate.py`、`src/matdecision/uncertainty.py`、`src/matdecision/conformal.py`、`src/matdecision/benchmark.py`、`reports/phase1_results.md`、`artifacts/predictions/`。

1. 补齐 B2/F1/F2 的 Matbench 五折，与 Task 5 已保存的纯模型结果比较；JARVIS 官方分类沿用官方 ID，自有数据扩展使用共同冻结的分组划分。主配置用种子 `{17,42,2026}`，五折与种子分别统计，不把同一材料的重复预测当独立样本。纯模型已通过的实验直接复用，不为汇总而重复训练。
2. 每任务在独立 cal 集拟合温度，保存原始／校准概率；阈值也只在 cal 集上选择。
3. 输出 ACC、ROC-AUC、macro-F1、balanced accuracy、PR-AUC、混淆矩阵、NLL、Brier、ECE；Matbench 分类以官方 ROC-AUC 为主，JARVIS 官方分类以 ACC 为主。多分类与二分类 Brier 的定义写入报告，避免不同归一化混比。
4. 输出 risk–coverage 曲线、不同可接受错误率下的覆盖率；二分类阈值同时报告 0.5 和预先校准阈值。
5. 同一卡、同材料批次测冷流程和缓存流程 p50/p95、吞吐、峰值显存；CUDA 同步、预热，至少 1,000 条固定样本，图预处理和分词计入端到端成本。
6. 做低数据量 `{1%,10%,100%}` 与组成／家族分组泛化。通过逐材料／结构组配对 bootstrap 估计置信区间，并报告所有折，不用单折宣传总体结论。
7. 同样的三种子 GNN 组成集成对照，增加温度缩放和证据分类头；完成上文不确定性协议及离线筛选，并报告全部计算成本。
8. 有限规模比较短标签生成和直接概率读出：固定输入、批量、输出长度上限及停止条件，记录有效类别答案完成时间、解析失败率和预测质量。若追加 MatterChat，披露骨干、训练数据与任务差异，不能将不同卡上的论文时长折算为本项目的加速比。
9. 单列“用户新数据适配”结果：低数据量学习曲线、达到目标质量的 GPU 小时、可训练参数与峰值显存，以及包含首次准备的筛选总成本。若无法完成 MatterChat 的同条件微调比较，只报告文献训练资源和本项目实测成本，不宣称已证明自有数据训练快多少倍。
10. 在入选配置上增加有限任务语义消融：等价问题改写、不透明任务 ID、共享多任务与单任务。控制标签总量和优化预算；多任务增益只按实际测试报告，不由统一问答接口直接推断。

**验收：** 精度、校准和效率每个数字都能追到预测文件、代码 revision、split hash 与硬件记录。

#### Task 10：跨性质扩展与 F3 决策

**Create:** `configs/tasks/matbench_all.yaml`、`configs/tasks/jarvis_extended.yaml`、`reports/extension_decision.md`；仅在需要时创建 `src/matdecision/models/cross_attention_fusion.py`。

1. 依次加入组成分类、带隙分档、弹性与光学任务；少量标签任务最后加入。
2. 统一标签缺失 mask、任务平衡、来源／方法 token 和阈值登记；保留原回归目标。
3. 重新生成跨任务重叠过滤，避免新增任务污染已有测试集。
4. 仅在 F2 的验证结果支持时测试 F3，重新测显存与吞吐；也评估把融合教师蒸馏到小 GNN／分类头的部署路线。
5. 对任务语义收益明显的配置开展留出性质适配：目标性质不参与源任务监督；目标测试结构及其关联标签不得出现在源任务训练中。比较相同目标标签数量下的语义问题与任务 ID 条件，报告适配前后差异；不预设零样本新性质预测已经可行。

**验收：** 每个新增任务有清楚的物理定义、官方／派生身份、适用输入与独立结果；不把高度相关的重复标签当作多项独立成功。

### 4.6 继续与停止条件

以下是拟定研究门槛，不是已达到的结果：

- **正确性门槛：** 标签、划分、梯度、保存恢复、几何不变性检查通过，4090 峰值 reserved 显存留有余量。
- **纯模型里程碑：** 先完成不含 GNN 的精度、概率质量与成本报告。优先扩大明显超过多数类、接近或超过匹配输入 LightGBM／普通文本分类器的配置；若不满足，保留负结果，诊断表示或优化问题，再决定是否开展有限规模几何融合。
- **融合初筛门槛：** 在相同开发协议下，相对纯模型有明确收益，并评估能否接近或超过独立 GNN；仅超过二者中较弱的一方不足以支持扩大训练。最终优势必须与纯模型和 GNN 中更强的对照比较。
- **正式科学门槛：** 至少两个非重复核心任务体现可重复收益，例如 ROC-AUC 约 +0.005、macro-F1 约 +0.01 且配对区间支持改善；或者精度预注册非劣界限内，筛选成本／覆盖率有明确改善。不得在多个指标中事后挑唯一有利的一个。
- **成本门槛：** 与 GNN／LightGBM 比较后若只有精度提升而成本大幅增加，报告为精度折衷；只有在实测支持时称为更高效。
- **项目成功标准：** 在同一配置上共同检验准确率、概率可靠性、训练适配成本和推理成本；相对生成式方案争取降低适配／解码负担，相对专用 GNN 则要求精度或可信筛选收益足以解释新增成本。不能把不同模型各自最好的指标拼成“既准又快且可信”的结论。
- **无增益时：** 保留负结果和诊断；先判断是否缺少几何表示、对齐失败、语言分支被忽略或标签噪声，避免无依据换更大模型。可以转向融合教师蒸馏，不把更复杂本身当作进展。

### 4.7 阶段交付顺序

| 阶段 | 主要产物 | 进入下一阶段的依据 |
|---|---|---|
| 数据与环境 | 数据身份、标签、划分、可用模型清单 | 数据检查与兼容性通过 |
| 纯决策模型，阶段 A | 零样本／微调、B0/B1/B3 对照、概率与 4090 成本表 | 先交付独立结论，再决定融合规模 |
| 独立 GNN 与 F1，阶段 B | B2、图／文本拼接及相对纯模型的增量表 | 明确有无几何融合收益 |
| F2 小试 | graph-token 训练、显存与速度报告 | 梯度／显存通过，验证收益支持 |
| 第一批正式实验 | 五折、种子、置信区间、校准、成本表 | 能回答核心科学问题 |
| 多性质扩展 | Matbench 全任务注册和 JARVIS 增量 | 每个新增任务通过定义与泄漏审计 |
| 条件扩展 | F3、规模比较或蒸馏 | 由前阶段证据决定 |

本轮交付至具体计划。下一步实施先完成数据划分和纯决策模型训练接口检查，再开展不含 GNN 的单卡实验；计划中的预算、显存范围与性能门槛均须通过实测更新。

## 五、参考文献与官方资源

论文、预印本和软件资源分别标注。原调研资源访问日期为 2026-09-29，本次新增 GNN 榜单与文献核对日期为 2026-09-30。公开材料基准按其原始记录直接引用；通用决策软件的作者自报成绩与本项目材料任务结果分别标注。

1. Xie, T.; Grossman, J. C. **Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties.** *Physical Review Letters*, 2018. [论文](https://arxiv.org/abs/1710.10324)。用途：晶体图预测基线。
2. Choudhary, K.; DeCost, B. **Atomistic Line Graph Neural Network for Improved Materials Property Predictions.** *npj Computational Materials*, 2021. DOI: 10.1038/s41524-021-00650-1. [NIST 论文页面](https://www.nist.gov/publications/atomistic-line-graph-neural-network-improved-materials-property-predictions)。用途：ALIGNN 结构编码与对照。
3. Dunn, A.; Wang, Q.; Ganose, A.; Dopp, D.; Jain, A. **Benchmarking Materials Property Prediction Methods: The Matbench Test Set and Automatminer Reference Algorithm.** *npj Computational Materials* **6**, 138, 2020. [论文](https://arxiv.org/abs/2005.00707)。用途：Matbench 任务与基准背景。
4. Choudhary, K. et al. **The Joint Automated Repository for Various Integrated Simulations (JARVIS) for Data-Driven Materials Design.** *npj Computational Materials*, 2020. DOI: 10.1038/s41524-020-00440-1. [论文](https://www.nature.com/articles/s41524-020-00440-1)、[官方工具文档](https://pages.nist.gov/jarvis/)。用途：JARVIS 数据与计算来源。
5. Das, K.; Goyal, P.; Lee, S.-C.; Bhattacharjee, S.; Ganguly, N. **CrysMMNet: Multimodal Representation for Crystal Property Prediction.** *UAI / PMLR* **216**, 507–517, 2023. [论文](https://proceedings.mlr.press/v216/das23a.html)、[作者代码](https://github.com/kdmsit/crysmmnet)。用途：图／材料文本联合表示。
6. Li, Y. et al. **Hybrid-LLM-GNN: Integrating Large Language Models and Graph Neural Networks for Enhanced Materials Property Prediction.** *Digital Discovery* **4**, 376–383, 2025. DOI: 10.1039/D4DD00199K. [论文](https://pubs.rsc.org/en/content/articlepdf/2025/dd/d4dd00199k)。用途：ALIGNN 与 BERT／MatBERT 向量拼接。
7. Tang, Y. et al. **A Multimodal Large Language Model for Materials Science.** *Nature Machine Intelligence* **8**, 588–601, 2026. DOI: 10.1038/s42256-026-01214-y. [论文](https://www.nature.com/articles/s42256-026-01214-y)、[出版版本 PDF](https://www.nature.com/articles/s42256-026-01214-y.pdf)。用途：结构与语言互补、多任务与模块复用的研究依据，以及作者报告的训练资源和推理时间；本轮已阅读正文、Methods 与 Extended Data Tables。
8. Edamadaka, S.; Ramesh, K.; Li, J.; Gómez-Bombarelli, R. **Atomistic Language Models Understand and Generate Materials.** arXiv:2606.21395, 2026，预印本。 [本文调研版本](https://arxiv.org/html/2606.21395v1)。用途：连续原子表示与语言模型对齐；本轮未核实可复现权重发布。
9. TypeSafe AI. **Jev / System One 官方介绍与 API 文档.** 软件与产品资料，2026. [官方介绍](https://typesafe.ai/)、[文档](https://docs.typesafe.ai/)。用途：闭源 Jev 的公开接口与概念边界。
10. Cheng, Z.; Dai, W.; Sun, J. **this-that-model-1.0: A Typed Decision Model That Decides in 30 ms, for a Millionth of a Cent.** arXiv:2609.23886, 2026，预印本。 [论文](https://arxiv.org/abs/2609.23886)。用途：THIS/THAT 的决策读出与已公布评测。
11. FLock.io. **this-that-model：代码、版本说明与模型卡.** 软件资源，2026. [仓库](https://github.com/FLock-io/this-that-model)、[1.0 权重](https://huggingface.co/flock-io/this-that-model-1.0)、[1.2 权重](https://huggingface.co/flock-io/this-that-model-1.2)。用途：模型版本、训练接口缺口、量化与后端限制。
12. NandhaKishorM / Convai Innovations. **Laya.** 软件与模型资源，2026. [仓库](https://github.com/NandhaKishorM/laya)、[typed-decisions 权重](https://huggingface.co/convaiinnovations/laya-typed-decisions)。用途：紧凑编码器决策模型、微调与校准实现。
13. TianyuCodings. **NanoJev.** 软件与模型资源，2026. [仓库](https://github.com/TianyuCodings/NanoJev)、[权重](https://huggingface.co/C-Tianyu/NanoJev)。用途：候选概率、完整问题微批量及训练流程。
14. Palmer, J. **Kev.** 软件与模型资源，2026. [仓库](https://github.com/jaredpalmer/kev)、[Kev-0.8B](https://huggingface.co/jaredpalmer/kev-0.8b)。用途：LoRA＋pointer head、本地训练和混合骨干问题隔离。
15. Guo, C.; Pleiss, G.; Sun, Y.; Weinberger, K. Q. **On Calibration of Modern Neural Networks.** *ICML / PMLR* **70**, 2017. [论文](https://arxiv.org/abs/1706.04599)。用途：区分类别概率与校准、温度缩放。
16. Lakshminarayanan, B.; Pritzel, A.; Blundell, C. **Simple and Scalable Predictive Uncertainty Estimation Using Deep Ensembles.** *NeurIPS*, 2017. [论文](https://arxiv.org/abs/1612.01474)。用途：GNN 集成不确定性对照。
17. Sensoy, M.; Kaplan, L.; Kandemir, M. **Evidential Deep Learning to Quantify Classification Uncertainty.** *NeurIPS*, 2018. [论文](https://arxiv.org/abs/1806.01768)。用途：Dirichlet 证据分类头对照。
18. Malinin, A.; Gales, M. **Predictive Uncertainty Estimation via Prior Networks.** *NeurIPS*, 2018. [论文](https://arxiv.org/abs/1802.10501)。用途：预测、数据与分布不确定性的概念区分。
19. Angelopoulos, A. N.; Bates, S. **A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification.** arXiv:2107.07511, 2021. [论文](https://arxiv.org/abs/2107.07511)。用途：标签集合／区间及覆盖保证的条件。
20. Tan, L.; Wang, X.; Zou, Y.; Chen, P.; Zou, Q. **MatUQ: A Benchmark for Uncertainty-Aware Out-of-Distribution Materials Property Prediction with Graph Neural Networks.** *npj Computational Materials*, 2026. DOI: 10.1038/s41524-026-02272-x. [论文](https://www.nature.com/articles/s41524-026-02272-x)。用途：材料 GNN 已有不确定性研究与结构分布外评测。
21. Hu, E. J. et al. **LoRA: Low-Rank Adaptation of Large Language Models.** arXiv:2106.09685, 2021；*ICLR*, 2022. [论文](https://arxiv.org/abs/2106.09685)。用途：单卡参数高效微调。
22. Dettmers, T. et al. **QLoRA: Efficient Finetuning of Quantized LLMs.** *NeurIPS*, 2023. [论文](https://arxiv.org/abs/2305.14314)。用途：量化微调备选，不替代本项目概率验证。
23. Materials Project. **Matbench v0.1 Dataset Metadata and Benchmark Implementation.** 官方软件与数据元信息。 [元数据](https://github.com/materialsproject/matbench/blob/main/matbench/matbench_v0.1_dataset_metadata.json)、[代码](https://github.com/materialsproject/matbench)。用途：13 个任务的规模、输入类型、目标与官方协议。
24. Hugging Face. **Model Training Anatomy / PEFT Quantization.** 官方技术文档。 [显存构成](https://huggingface.co/docs/transformers/v4.57.1/model_memory_anatomy)、[量化训练](https://huggingface.co/docs/peft/developer_guides/quantization)。用途：显存预算组成与 QLoRA 工程边界。
25. Materials Project. **Matbench v0.1 Individual Task Leaderboards.** 官方逐任务榜单，2026-09-30 快照，commit `936176db18ca4cd7b38cbd957c017a5bac770c6b`。[榜单源文件](https://github.com/materialsproject/matbench/tree/936176db18ca4cd7b38cbd957c017a5bac770c6b/docs_src/Leaderboards%20Per-Task)。用途：13 个任务的官方已收录最佳成绩、模型名与折间标准差。
26. NIST / Choudhary, K. et al. **JARVIS-Leaderboard.** 官方分类榜与 benchmark JSON，2026-09-30 核对。[OPT 分类榜](https://pages.nist.gov/jarvis_leaderboard/AI/SinglePropertyClass/dft_3d_optb88vdw_bandgap/)、[MBJ 分类榜](https://pages.nist.gov/jarvis_leaderboard/AI/SinglePropertyClass/dft_3d_mbj_bandgap/)、[固定版本基准数据](https://github.com/usnistgov/jarvis_leaderboard/tree/57afc55f94c8a6f4562f73a3173968cd4b2f83b1/jarvis_leaderboard/benchmarks/AI/SinglePropertyClass)。用途：分类 ACC、官方标签、样本数与划分。
27. Ruff, R.; Reiser, P.; Stühmer, J.; Friederich, P. **Connectivity Optimized Nested Graph Networks for Crystal Structures.** arXiv:2302.14102v2, 2023，预印本。[论文](https://arxiv.org/abs/2302.14102v2)。用途：coGN／coNGN 的图连接优化与嵌套图架构。
28. Cao, J. et al. **Physics-informed Graph Neural Network Representation Learning for Crystal Property Prediction.** *npj Computational Materials* **12**, 314, 2026. DOI: 10.1038/s41524-026-02131-9。[论文](https://www.nature.com/articles/s41524-026-02131-9)、[Table 1](https://www.nature.com/articles/s41524-026-02131-9/tables/1)。用途：AtomNet 及近期 GNN／图 Transformer 的 JARVIS MAE、统计方式与 RTX 4090 训练记录。
29. Zhang, L. et al. **Improving Crystal Material Property Prediction with Multi-view Geometric Graph Transformer.** *Nature Communications* **17**, 7148, 2026. DOI: 10.1038/s41467-026-73627-7。[论文](https://www.nature.com/articles/s41467-026-73627-7)、[补充材料](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41467-026-73627-7/MediaObjects/41467_2026_73627_MOESM1_ESM.pdf)。用途：Table S2 的 JARVIS 对照成绩、Table S6 的划分及 Table S10 的多种子统计。
