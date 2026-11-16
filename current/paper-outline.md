# Decision models for materials property classification

## Abstract

- 系统评估通用语义决策模型在材料性质分类中的表现，并比较纯决策模型、普通语言模型、晶体图神经网络及决策模型与图神经网络融合的精度、效率和预测概率质量。
- 在实验金属性分类中，Decider 4B v3 的平均 AUROC 为 0.9614；不同任务的相对表现存在差异，玻璃形成能力任务中传统基线更强。
- 在两个 JARVIS 任务与三种图骨干构成的六组配置中，融合的平均 AUROC 及校准后 NLL、Brier 均优于对应两个单模态模型；MBJ＋AtomNet 的 AUROC 为 0.9698。
- JevEmbed 0.6B 在两个组成任务中的记录推理 p50 比 THIS-THAT 低约 38%，同时存在精度代价；MBJ＋AtomNet 相对文本模型的记录 p50 增加约 8.6%，校准后 NLL 和 Brier 分别降低约 12.0% 和 13.0%。
- 决策模型与图融合提供不同的预测质量与计算开销组合；类别概率的可靠性需通过概率评分、校准及风险—覆盖评价分别检验。

## 1. Introduction

材料性质预测是连接材料组成、原子结构与目标功能的重要手段，可为候选筛选及实验设计提供依据。随着计算和实验数据不断积累，研究者需要将已有数据转化为能够反复调用的预测器。模型的价值不仅取决于测试精度，也取决于适配和推理所需的资源，以及输出的置信度是否具有参考意义。对于金属性、玻璃形成能力和性质阈值等有限类别任务，精度、效率与预测概率质量共同影响模型的实际使用。因此，在统一任务内比较这些维度，有助于研究者根据数据条件和使用需求选择方法。

图神经网络通过建模原子及其相互关系，为晶体性质预测提供了结构学习路径；例如，ALIGNN 利用原子图和线图同时表征原子连接与键角信息。[1] 语言模型则提供了从材料描述和任务语义进行预测的另一条路径。Jablonka 等将 GPT-3 微调用于化学与材料预测，展示了语言预训练模型向科学任务迁移的可能性。[2] LLM-Prop 采用 T5 编码器处理晶体文本，并通过预测头直接输出性质。[3] MatterChat 进一步连接预训练通用原子势与语言模型，使结构表示参与材料预测与交互。[4] 这些进展表明，文本与原子结构可以构成不同的材料建模接口，也为评价其他通用模型的材料域适用性提供了背景。

通用语义决策模型是其中值得研究的一类模型。它们围绕输入信息、问题和候选选项进行判断，与材料分类所需的输出形式相容。THIS-THAT 将这一思路实现为 typed decision model，直接从模型表示计算选项概率，无需生成答案文本。[5] 这使材料描述可以作为输入、目标性质作为问题、类别作为候选选项。与生成答案后再映射类别相比，直接选项判断提供了不同的读出方式；但直接预测头在材料建模中已有先例，其本身并非新的研究贡献。需要检验的是，经过通用语义决策训练的模型能否迁移到材料任务，以及这种迁移在不同性质与模型规模下表现如何。

将决策模型与结构编码器结合，还可以检验图表示能否带来额外收益。结构与语言信息的结合已有材料建模研究基础，[4] 本文关注的是通用决策模型及其融合系统的实测表现。融合需要同时与纯决策模型和独立 GNN 比较，并将性能增量与额外计算开销联系起来。与此同时，能够输出类别概率并不意味着这些概率天然可靠；校准评价关心置信度能否反映预测的实际正确率。[6] 本研究分别用 NLL 与 Brier 评价总体概率质量，以校准指标评价置信度一致性，并通过风险—覆盖关系考察置信排序的筛选作用。区分这些问题，才能判断模型除了给出类别外，是否提供了可评价的预测置信度。

本研究在两个组成分类任务和两个结构分类任务中，系统评价 THIS-THAT、Decider 与 JevEmbed，并在结构任务中比较普通语言模型的分类头与标签生成读出、三种独立 GNN 及相应融合系统。我们围绕精度、适配与推理开销、预测概率质量组织结果。现有结果显示，纯决策模型的竞争力依赖任务；在两个结构任务的六组任务—骨干配置中，融合的平均 AUROC 及校准后 NLL、Brier 均优于对应单模态。轻量模型降低了记录的计算开销，同时伴随精度代价。这些结果为材料分类提供了新的模型选择，也说明评价其价值需要同时考虑预测收益、资源条件与置信度表现。

## 2. Results

### 2.1 Decision models for materials property classification

- 组成任务中，Decider 4B v3 在实验金属性上的平均 AUROC 为 0.9614，高于本表 Roost 的 0.9566 和 LightGBM 的 0.9581；Glass 上三者分别为 0.8865、0.9012 和 0.9306，表明决策模型的相对优势依赖任务。
- 结构任务中，THIS-THAT C1 的 MBJ AUROC 为 0.96150，与 Qwen 标签生成的 0.96157 接近，Qwen 分类头为 0.94264；Spillage 上三者分别为 0.82965、0.81368 和 0.82501。分类头与标签生成分别作为普通语言模型对照。

### 2.2 Graph integration and predictive accuracy

- 两个结构任务、三种图骨干的六组配置中，融合平均 AUROC 均高于对应两个单模态；MBJ＋AtomNet 达到 0.96977、准确率 91.32%，Spillage＋ALIGNN 达到 0.85508、准确率 78.50%。
- 相对纯文本，MBJ＋AtomNet 的 ΔAUROC 为 0.00827，探索性 95% 区间为 [0.00597, 0.01063]；Spillage＋ALIGNN 为 0.02543 [0.01650, 0.03477]。Spillage＋CGTNet 的区间跨零，均值增益不代表所有比较均有同等统计支持。

### 2.3 Adaptation and inference efficiency

- 相对 THIS-THAT，JevEmbed 0.6B 在金属性和 Glass 任务中的记录 p50 分别降低 37.8% 和 37.6%，平均单次训练 GPU·h 分别降低 27.4% 和 38.0%；AUROC 同时降低 0.00984 和 0.02676。
- MBJ＋AtomNet 的记录 p50 为 99.93 ms，纯文本为 91.99 ms，独立 AtomNet 为 8.94 ms。融合提供精度收益，但独立 GNN 可有明显更低的推理开销。
- 效率按任务与阶段分别报告；CGTNet 主表混有 RTX 4090 与 RTX 4090 D 记录，不构成严格同硬件速度榜，记录 p50 也不直接代表完整部署开销。

### 2.4 Predictive uncertainty and confidence-based screening

- 六组融合的校准后平均 NLL 和 Brier 均低于对应两个单模态；MBJ＋AtomNet 相对文本分别降低 11.99% 和 12.98%。这些分数衡量总体概率质量，不等同于校准误差。
- Spillage＋CGTNet 的校准 ECE 为 0.02213，高于文本的 0.02112 和独立 GNN 的 0.02003；＋AtomNet 也存在这一反例，不能将 NLL/Brier 改善概括为所有校准指标均改善。
- 原始与校准概率的可靠性、风险—覆盖曲线及 AURC 分别刻画概率一致性与置信筛选表现；单一评分或直接概率接口不能提供风险保证。

## 3. Discussion

- 通用决策模型在已评测材料分类任务中提供了可测的预测能力；传统基线在部分任务中更强，应用价值依赖具体性质和数据条件。
- 图融合在六组结构任务配置中提高平均 AUROC 和总体概率评分，但增量幅度、统计支持及额外开销因骨干与任务而异。
- 轻量决策模型、独立 GNN 和融合系统对应不同的精度—开销选择，模型选择还取决于可用输入与是否需要置信筛选。
- 结果限于已有分类任务与数据划分；Phase 2 模型选择具有探索性，Phase 3 三种子共享固定测试集。机制对照存在基线漂移和独立配对诊断的证据等级差异，不能据此宣称已完成几何因果归因。

## 4. Methods

- **Datasets and tasks：** 两个 Matbench 组成任务与两个 JARVIS 结构任务，分别报告数据版本、类别定义、标签阈值、样本数量与排除规则。
- **Data splitting and model selection：** Phase 2 每种子先对五折等权平均，再汇总三个种子，并说明 fold 0 曾用于模型选择；Phase 3 采用组成分组隔离和固定训练、验证、校准及测试分区。
- **Models and representations：** THIS-THAT、Decider、JevEmbed，Qwen 分类头与标签生成，CGTNet-R、AtomNet、ALIGNN，以及对应文本、晶体图和 F1 特征融合，分别记录模型权重与代码版本。
- **Training and adaptation：** 各配置分别报告冻结与微调范围、训练超参数、随机种子、早停和模型选择规则。
- **Statistical analysis：** 报告 ACC、AUROC 与种子标准差；Phase 3 配对区间采用 2000 次组成组 bootstrap，以已有训练种子和划分为条件，未作确认性多重比较校正。
- **Efficiency measurement：** 记录设备、批量、预热、同步、缓存、计时范围与测量样本数，区分单次适配成本、全部实验成本和推理时延。
- **Probability evaluation：** 分别评价原始与独立校准后的 NLL、二类求和 Brier、ECE 及风险—覆盖表现；类别概率不等于认知不确定性分解或分布外可靠性保证。
- **Code and data availability：** 数据来源、模型版本和可共享代码及预测记录与对应任务配置关联，公共访问位置与使用许可随正式稿提供。

## Supplementary Information

- 完整任务与协议、逐种子性能、探索性配对区间，以及分阶段的效率与硬件记录。
- 原始与校准概率评分、可靠性图和风险—覆盖曲线，补充正文的概率质量与置信筛选评价。
- 低数据量、C0/C1/C2 与合成任务结果，包括低数据量下融合优势不保持、坐标输入增益依模型而异等适用边界。
- 全部 30 项机制对照及基线审计，分别标记基线漂移和独立配对诊断，不将混合协议汇总解释为统一的几何因果证据。

## References

1. Choudhary, K. & DeCost, B. [Atomistic Line Graph Neural Network for improved materials property predictions](https://doi.org/10.1038/s41524-021-00650-1). *npj Computational Materials* **7**, 185 (2021).
2. Jablonka, K. M., Schwaller, P., Ortega-Guerrero, A. & Smit, B. [Leveraging large language models for predictive chemistry](https://doi.org/10.1038/s42256-023-00788-1). *Nature Machine Intelligence* **6**, 161–169 (2024).
3. Niyongabo Rubungo, A., Arnold, C., Rand, B. P. & Dieng, A. B. [LLM-Prop: predicting the properties of crystalline materials using large language models](https://doi.org/10.1038/s41524-025-01536-2). *npj Computational Materials* **11**, 186 (2025).
4. Tang, Y. et al. [A multimodal large language model for materials science](https://doi.org/10.1038/s42256-026-01214-y). *Nature Machine Intelligence* **8**, 588–601 (2026).
5. Cheng, Z., Dai, W. & Sun, J. [this-that-model-1.0: A typed decision model that decides in 30 ms, for a millionth of a cent](https://arxiv.org/abs/2609.23886). arXiv:2609.23886 (2026).
6. Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). *Proceedings of the 34th International Conference on Machine Learning*, PMLR **70**, 1321–1330 (2017).
