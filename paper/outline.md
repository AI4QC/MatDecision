# 论文大纲（PRX Intelligence，Research Article）

版本：2026-11-10（v6）。数值引自 `reports/phase3_20261109/`，以 CSV 为准，均为三个训练种子的均值。主指标为 AUROC。标 † 的结论需等待配对检验或补充实验确认，所需工作见文末附注。

---

## 标题

**Fusing graph neural networks with decision-tuned language models recovers crystal geometry for property prediction**

备选：*Decision-tuned language models capture crystal composition and lattice, and graph neural networks add atomic geometry, in property prediction*

## 核心论点

决策微调语言模型能从文本中利用组成与晶格信息，但不能利用以文本给出的原子坐标；将周期图神经网络与之融合，可以恢复每个材料特有的原子几何信息，这是融合增益的来源。据此，晶体性质预测所用的信息可以按组成、晶格和原子几何三个层次分解，各层次的贡献随目标性质而不同。

## 摘要要点

1. 语言模型与晶体图神经网络的融合常能提高材料性质预测的精度，但融合后的增益来自哪一类结构信息尚未被检验。
2. 本文以决策微调语言模型（THIS-THAT）和同规模的通用语言模型（Qwen3.5-2B）为对象，用逐级增加结构信息的文本输入和反事实图对照，把预测性能分解为组成、晶格和原子几何三个层次的贡献。
3. 在 JARVIS 的 MBJ 带隙分类任务上，组成信息给出 0.952 的 AUROC，晶格信息将其提高 0.010，原子坐标文本没有带来提高；融合图神经网络后，AUROC 再提高 0.002–0.008。在 spillage 分类任务上，晶格的贡献可以忽略（+0.002），图神经网络的贡献更大（+0.006–0.025）。†
4. 将图替换为同组成的其他材料的图后，融合增益消失；参数量匹配的预测头和概率集成都不能达到同等增益。†
5. 结果表明，语言模型与图神经网络在晶体性质预测中承担不同层次的信息，这一分工可以通过反事实对照定量检验。

## 亮点

1. Counterfactual graph controls attribute the gain of language-model–graph fusion to material-specific atomic geometry. †
2. Composition and lattice information in text are used by decision-tuned language models, whereas atomic coordinates in text are not.
3. The relative contributions of composition, lattice and geometry differ between band-gap and spillage classification. †

---

## I. Introduction

1. **研究背景。** 语言模型为材料性质预测提供了统一的输入接口；决策微调使其直接输出类别判断及其概率。晶体结构以两种方式进入这类模型：写成文本，或与晶体图神经网络融合。
2. **已有工作。** 组成模型（Roost 等）表明，许多性质的大部分可预测信息来自组成。Alampara 等人（Nat. Comput. Sci. 2026）表明，通用语言模型不能有效利用文本中的原子坐标，但未研究融合模型。Hybrid-LLM-GNN、MatMMFuse 和 MatterChat 报告了融合带来的增益，但未确定增益来源。
3. **未解决的问题。** 融合增益有四种可能来源：(a) 图提供的原子几何；(b) 图对组成信息的重复编码；(c) 额外的模型容量或模型集成；(d) 语言模型本可利用、但坐标文本未能有效传递的几何。此外，语言模型对融合模型的贡献是否仅相当于组成特征，也未被检验。
4. **本文工作。** 构建组成、晶格、坐标、几何描述符四级文本输入，以及同组成错配图和保留组成、去除几何的图；以几何真值已知的合成任务作阳性对照；据此把预测性能分解到三个信息层次，并在两种性质上比较。

## II. Results

### A. A nested information ladder and counterfactual graphs isolate composition, lattice and geometry（图 1）
- 文本输入：
  - C0：元素比例与晶胞原子数；
  - C1：C0 加晶格参数、每原子体积与密度；
  - C2：C1 加全部原子的分数坐标；
  - C3：C1 加近邻距离与配位数等几何描述符 †。
  所有输入均显式给出原子数，避免 C2 的行数泄露原子数。
- 长度匹配对照：C1 加随机坐标，与 C2 的序列长度相同 †。
- 图输入：真实周期图；同组成的错配图；保留组成、去除几何的图 †。
- 输入审计：各模型实际接收到的坐标原子比例 †。

### B. Language models use composition and lattice information but not atomic coordinates written as text（图 2）
- **图 2a，信息阶梯**：D0 的 AUROC，MBJ 上 C0 为 0.952，C1 为 0.961，C2 为 0.958；spillage 上依次为 0.824、0.826、0.823。Qwen 标签生成模型的趋势相同：MBJ 上依次为 0.955、0.962、0.958。
- **Qwen 分类头不同**：C2 相对 C1，MBJ 上提高 0.008，spillage 上提高 0.006，但种子间标准差（0.018 和 0.012）大于均值差。该结果如实报告，不并入“坐标文本无增益”的结论 †。
- **图 2b，长度与表示对照**：C1 加随机坐标与 C2 的比较，用于检验 C2 的变化是否源于序列长度；C3 用于检验以描述符形式提供的几何能否被利用 †。
- **图 2c，合成任务**（改编自 Alampara 等人）：标签仅由原子间距离决定（α = 0）时，三类文本模型的准确率为 0.47–0.49，CGTNet 为 0.96。该任务的标签由距离定义，图网络以距离为输入，因此只作为阳性对照：它确认了图通道能够传递几何，不用于比较模型优劣。
- 统计：C2 相对 C1 的差异以等效检验（TOST）报告，等效界限事先由开发集的种子方差确定 †。

### C. Graph neural networks add material-specific geometry to the language model（图 3）
- **图 3a，融合增益**：融合模型的 AUROC 高于 D0 单独，MBJ 上高 0.002–0.008，spillage 上高 0.006–0.025；也高于对应 GNN 单独，MBJ 上高 0.011–0.026，spillage 上高 0.021–0.039。三种 GNN 都报告。
- **图 3b，反事实对照**，以 D0 加 ALIGNN 为主例，其余 GNN 放进 SI：
  - 真实图；
  - 同组成错配图；
  - 保留组成、去除几何的图；
  - 以错配图重新训练的融合头；
  - 参数量匹配的纯文本预测头；
  - D0 与 GNN 的概率集成。
  若增益来源于原子几何，则只有真实图组保持增益 †。
- **图 3c，阳性对照**：合成任务中，换成错配图或将图嵌入置零后，融合模型准确率下降 40–49 个百分点。
- 推理时干预的现有结果（在 CGTNet 融合上）：错配图引起的下降在 6 组中有 5 组大于置零，符号检验 p ≈ 0.11。作为探索性结果报告（图 S5）。
- **跨决策模型的重复**：在第二阶段的协议下（与本文主划分不同的划分，测试集为 1,815 和 1,137 个材料），融合 CGTNet 后 AUROC 的提高对三种 THIS-THAT 模型均成立：D0 在 MBJ 上 +0.002、spillage 上 +0.009；D7（4B）+0.002、+0.008；D8（0.6B 嵌入模型）+0.005、+0.006。不与主结果合并，单列于 SI（图 S12）。

### D. The language model contributes more than compositional features（图 3d）†
- 融合模型相对 GNN 单独的增益（MBJ 上 0.011–0.026）大于相对 D0 单独的增益（0.002–0.008），说明在两种模型中，语言模型提供了更多的判别信息。
- 对照：GNN 与组成及晶格特征的融合（例如 Magpie 特征加 MLP），用于检验语言模型的贡献是否超出手工组成和晶格特征 †。

### E. The contribution of each information level depends on the property（图 4a）†
- 以配对差值把 AUROC 分解为组成（C0）、晶格（C1−C0）和几何（融合 − D0）三部分，用同一划分、同一种子的配对运行计算。
- MBJ：晶格 +0.010，几何 +0.002–0.008。spillage：晶格 +0.002，几何 +0.006–0.025。
- 解释限定为数据层面的陈述：两种性质对晶格和局域几何的依赖程度不同。不提出物理机制。

### F. Decision tuning and computational cost（图 4b、4c；细节见 SI）
- 低数据（图 4b）：训练集占 1% 时，D0 在 MBJ 上的 AUROC 种子标准差为 0.004，Qwen 两种模型约为 0.2；训练集占 10% 时，D0 的 AUROC 为 0.913，与 CGTNet 相同，高于 Qwen（0.865 和 0.881）†。D0 与 Qwen3.5-2B 的预训练谱系未确认，比较限定为架构与规模相近条件下的经验比较。
- 推理时延（图 4c）：GNN 9–33 ms，语言模型约 92–102 ms，融合模型约 100–128 ms（同一设备重测 †）。温度校准后，融合模型的 ECE 不高于语言模型单独（图 S7）。

## III. Discussion

1. 晶体性质预测中，语言模型利用组成与晶格信息，图神经网络补充原子几何；两类信息的相对贡献随性质而变。
2. 实践含义：原子坐标不宜以原始文本形式输入语言模型；若 C3 有效，几何描述符是另一种可行的输入方式。
3. 反事实图对照与信息分解可以用于评估其他文本–结构多模态材料模型。
4. 与已有工作的关系：将 Alampara 等人关于通用语言模型的结论扩展到决策微调模型和融合模型；在与 Hybrid-LLM-GNN 相同的 JARVIS 任务上观察到相近幅度的融合增益，并确定其来源。
5. 局限：
   - 两个二分类任务；
   - 融合采用冻结父模型与拼接预测头；
   - 语言模型规模约 2B；
   - D0 谱系未确认；
   - 同组成供体覆盖率有限；
   - 信息分解基于配对差值，不同层次之间的交互项未单独估计；
   - 在只有组成信息的任务上，决策微调语言模型不具有一致优势：Glass 上 AUROC 低于 LightGBM 和 Roost（D0 0.881，LightGBM 0.931，Roost 0.901）；Expt-is-metal 上与二者相当（D7 0.961，LightGBM 0.958，Roost 0.957；D7 曾在 fold 0 上做过模型筛选）（图 S13）。本文结论不涉及这类任务。
6. 后续工作：回归任务、组成外推、端到端训练的融合模型。

## IV. Methods

- 数据集与划分：JARVIS MBJ 与 spillage 的结构分组划分；≥3 个独立划分 †；数据与划分的哈希校验。
- 文本输入 C0–C3 及长度匹配对照的模板。
- 合成任务的生成方式，以及相对 Alampara 等人的改动。
- 模型：D0、Qwen3.5-2B（分类头与标签生成）；CGTNet、AtomNet、ALIGNN；融合模型的结构与训练设置。
- 反事实图对照：同组成供体的选取规则与覆盖率；去除几何的图的构造；重新训练的设置。
- 基线：GNN 单独；概率集成；参数量匹配的预测头；GNN 加组成与晶格特征。
- 统计：
  - **事先登记三项主要假设**，在新划分运行前写入仓库并注明日期：
    - H1：C2 相对 C1 的 AUROC 差异在等效界限内；
    - H2：真实图融合相对同组成错配图融合的 AUROC 增益大于零；
    - H3：融合模型相对概率集成的 AUROC 增益大于零。
  - 样本级配对 bootstrap，三个种子共用同一组重采样；Holm 校正。
  - 准确率的 McNemar 检验作为补充；种子标准差单独报告。
  - 第三阶段已有结果标为探索性。
  - 基线审计：MBJ seed 17 的基线漂移；seed 42 置零对照使用独立的诊断基线。
- 温度校准与计时协议；数据与代码可用性；AI 工具使用声明。

## 图与 SI

主图面板见 [figures/figure_outline.md](figures/figure_outline.md)，SI 的内容与数据状态见 [si_outline.md](si_outline.md)。正文中的 “图 Sx”“表 Sx” 编号以 SI 大纲为准。

---

## 附注一：主张与证据

| 主张 | 现有证据（AUROC） | 缺少的证据 | 状态 |
|---|---|---|---|
| 语言模型利用组成与晶格信息 | MBJ 上 C1−C0：D0 +0.010，Qwen 生成 +0.007；spillage 上 +0.002 | 配对区间 | 在 MBJ 上成立 |
| 坐标文本不带来提高 | D0 −0.004，Qwen 生成 −0.004；Qwen 分类头 +0.008（方差大） | 等效检验、长度匹配对照、C3、token 审计 | 对 D0 和 Qwen 生成成立；Qwen 分类头待定 |
| 融合增益来自原子几何 | 合成任务阳性对照；真实任务上推理时干预（p ≈ 0.11） | 同组成错配图、去除几何的图、重新训练、集成基线 | 待验证 |
| 语言模型的贡献超出组成特征 | 融合减 GNN 的增益大于融合减 D0 的增益 | GNN 加 Magpie 特征 | 待验证 |
| 信息贡献随性质而变 | MBJ 与 spillage 上晶格与几何的贡献差异 | 配对区间、多划分 | 待验证 |

## 附注二：补充工作

| 优先级 | 工作 | 对应 | 成本 |
|---|---|---|---|
| P0 | 配对 bootstrap，主指标 AUROC（进行中）；登记 H1–H3 | B、C、E | — |
| P0 | 同组成供体覆盖率与错配图；保留组成、去除几何的图 | C | CPU 与 GNN 推理 |
| P0 | 以错配图重新训练融合头；参数量匹配头；概率集成；GNN 加 Magpie 特征 | C、D | 每项 ≤ 1 GPU·h |
| P0 | token 覆盖率审计 | A、B | CPU |
| P1 | C1 加随机坐标、C3（需重训三类文本模型） | B | 需先估算 GPU·h |
| P1 | ≥3 个独立划分 | 全部 | 中到高 |
| P1 | 完整 α 曲线 | B | 中等 |
| P2 | 低数据多划分；D0 谱系确认；同一设备计时 | F | 中等 |

若 C 节在真实任务上不成立，核心论点限定为 B 与 E：语言模型利用组成和晶格而不利用坐标文本，各信息层次的贡献随性质而变。标题改为 *Language models use composition and lattice but not atomic coordinates in crystal property prediction*。

## 附注三：本版相对 v5 的修改

- **亮点**：核心论点从“融合增益来自几何”扩展为“组成、晶格、几何三层信息的分解及其随性质的变化”。后者是可推广的结论，也能定量表述。
- **逻辑**：新增 D 节“语言模型贡献了什么”。AUROC 数据显示，融合相对 GNN 的增益大于相对 D0 的增益，读者必然会问语言模型提供了什么。新增 E 节，承接信息分解。
- **科学性**：
  - 合成任务明确定位为阳性对照（标签由距离定义，图网络以距离为输入）；
  - 等效检验替代“无差异”的表述；
  - 三项主要假设在新划分运行前登记；
  - 增加 GNN 加组成特征的基线。
- **证据**：
  - 全部数值统一为 AUROC，与主指标一致（v5 混用了准确率）；
  - 修正 v5 的一处过度概括：Qwen 分类头的 C2 相对 C1 为正（+0.008，方差大），“所有语言模型都不受益于坐标”不成立，已改为只对 D0 和 Qwen 生成模型陈述。
