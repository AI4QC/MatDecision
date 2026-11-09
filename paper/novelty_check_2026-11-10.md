# Novelty check: text LLM vs periodic GNN, fusion and mechanism controls (2026-11-10)

范围：对照 7 篇指定文献 + 2024–2026 补充检索。检索只用公开题名/通用术语，未向外部服务发送本项目任何数字或文本。
元数据（DOI、卷期页）均经 Crossref / arXiv API 核对；内容细节来自全文（arXiv HTML 或开放获取 PDF），未读全文者标 **未核实**。

## 1. 出版状态核对

| # | 论文 | 权威版本 | DOI / ID |
|---|---|---|---|
| 1 | Alampara, Miret, Jablonka, *Less can be more for predicting properties with large language models* | **已正式发表**：Nature Computational Science 6, 1124–1132 (2026-10-12)，CC BY 4.0 开放获取 | [10.1038/s43588-026-01045-2](https://doi.org/10.1038/s43588-026-01045-2)；预印本 [arXiv:2406.17295](https://arxiv.org/abs/2406.17295)（v3, 2025-07-09，arXiv 页面尚无 journal-ref） |
| 6 | *MatText: Do Language Models Need More than Text & Scale for Materials Modeling?* | **与 #1 是同一 arXiv 条目**（2406.17295 的 v1/v2 题名，v3 改题并发表为 #1）；未见单独的会议正式版 → 会议录用状态 **未核实** | [arXiv:2406.17295v1](https://arxiv.org/abs/2406.17295v1) |
| 2 | Li et al., *Hybrid-LLM-GNN: integrating large language models and graph neural networks for enhanced materials property prediction* | Digital Discovery 4, 376–383 (2025)，开放获取 | [10.1039/D4DD00199K](https://doi.org/10.1039/D4DD00199K) |
| 3 | Bhattacharya & Cloutier, *MatMMFuse: Multimodal fusion model for material property prediction* | Machine Learning: Science and Technology 6, 045054 (2025-11-25)；ICLR 2025 workshop 版本 **未核实** | [10.1088/2632-2153/ae1927](https://doi.org/10.1088/2632-2153/ae1927)；[arXiv:2505.04634](https://arxiv.org/abs/2505.04634) |
| 4 | Niyongabo Rubungo et al., LLM-Prop | **已发表**：npj Computational Materials 11, 186 (2025)，期刊题名改为 *LLM-Prop: predicting the properties of crystalline materials using large language models* | [10.1038/s41524-025-01536-2](https://doi.org/10.1038/s41524-025-01536-2)；[arXiv:2310.14029](https://arxiv.org/abs/2310.14029) |
| 5 | Moro et al., MultiMat (*Multimodal foundation models for material property prediction and discovery*) | Newton 1, 100016 (2025) | [10.1016/j.newton.2025.100016](https://doi.org/10.1016/j.newton.2025.100016)；[arXiv:2312.00111](https://arxiv.org/abs/2312.00111) |
| 7 | Tang et al., MatterChat | **已发表**：Nature Machine Intelligence 8, 588–601 (2026-04-24)，期刊题名 *A multimodal large language model for materials science* | [10.1038/s42256-026-01214-y](https://doi.org/10.1038/s42256-026-01214-y)；[arXiv:2502.13107](https://arxiv.org/abs/2502.13107) |

#1 的 Limitations 段（期刊版）**明确写道**：multimodal models that fuse text with explicit coordinate embeddings, and architectures with geometric priors built into the tokenization, "were not investigated"；只评估了 BERT（encoder）与 Llama-2（decoder），最大 70B、PEFT。来源：[Nature Comput. Sci. 全文](https://www.nature.com/articles/s43588-026-01045-2)。注意：arXiv v3 中**没有**单独的 limitations 段，这句话只在期刊版出现（[arXiv v3 HTML](https://arxiv.org/html/2406.17295v3)）。

## 2. 对比表

| 论文 | 任务 / 数据 | 模型族与输出方式 | 文本+图/几何融合? | 机制对照 | 校准 / 成本 |
|---|---|---|---|---|---|
| #1/#6 Alampara (NCS 2026; MatText) | 回归：合成 coordinate–category 势（α 在类别项 UFF 与成对 LJ 型距离项间扫描，另有距离分箱分类变体）；剪切/体模量、钙钛矿形成能；MatBench 对照 | BERT 从头预训练 + [CLS] 回归头；Llama-2 7/13/70B LoRA，**生成**补全；TF-IDF+XGBoost n-gram | **否**（只比较 LLM 与 GNN，“GNN-LM wall”）；期刊版 limitations 明确未研究融合 | 合成 α 任务（分离类别 vs 坐标）；9 种文本表示比较；注意力分析。**无** mismatched/shuffled 结构、无融合消融 | 无校准；仅 5 折 CV 误差棒；无成本分析（[arXiv HTML](https://arxiv.org/html/2406.17295v3)，[期刊](https://www.nature.com/articles/s43588-026-01045-2)） |
| #2 Hybrid-LLM-GNN (DD 2025) | **回归**，JARVIS-3D (2022.12.12) 7 个性质：形成能、Ehull、磁矩、**MBJ 带隙**、**spillage**、SLME、Tc；源模型为 MP 形成能 ALIGNN | ALIGNN 预训练嵌入 + BERT/MatBERT 均值池化嵌入（Robocrystallographer / ChemNLP 文本），特征提取式迁移 | **是：冻结特征拼接 → 全连接网络** | 仅 LLM-only / GNN-only / 拼接三者消融；文本 token 擦除解释。**无** mismatched 图、无置零图嵌入、无容量匹配头、无合成任务；作者自认拼接为 "tenuous connection" | 无校准、无延迟分析（[开放 PDF](https://par.nsf.gov/servlets/purl/10638142)，[RSC](https://pubs.rsc.org/en/content/articlehtml/2025/dd/d4dd00199k)） |
| #3 MatMMFuse (MLST 2025) | 回归：MP（形成能、Ehull、费米能、带隙）；零样本至钙钛矿与 JARVIS 子集 | CGCNN + SciBERT（Robocrystallographer 文本），端到端训练（是否冻结未明说） | **是：多头交叉注意力**（文本作 query） | 编码器替换、注意力子模块、数据量、文本扰动。**无** shuffled/mismatched、容量匹配、合成任务 | 无校准；成本仅定性（[arXiv HTML](https://arxiv.org/html/2505.04634)）。期刊版细节 **未核实** |
| #4 LLM-Prop (npj CM 2025) | TextEdge：带隙、体积回归；直接/间接带隙**二分类** | T5 **encoder + 线性头**（分类用 sigmoid/BCE）；数字距离/角度替换为 [NUM]/[ANG] token | 否（仅与 GNN 对比，声称优于 GNN） | 预处理逐步消融；无几何去除/错配对照 | 无误差棒/校准；仅参数量（[arXiv v1 HTML](https://arxiv.org/html/2310.14029v1)）。npj 版是否新增内容 **未核实** |
| #5 MultiMat (Newton 2025) | 回归（体/剪切模量、弹性张量、HSE 带隙）+ 检索式发现 | PotNet 晶体编码器 + DOS/电荷密度/文本（冻结 MatBERT+MLP），CLIP 式对比预训练；下游线性头 | 是，但为**对比对齐**而非预测头融合；下游只用晶体编码器 | 模态数消融；无错配/合成对照 | 3 seed 标准差；无校准、无成本（[arXiv HTML](https://arxiv.org/html/2312.00111v4)） |
| #7 MatterChat (NMI 2026) | 6 个分类（金属性、直接带隙等）+ 3 个回归 + 描述任务；MP 约 14 万结构 | CHGNet（冻结）→ Q-Former 式桥接 → Mistral-7B（冻结），**文本生成**输出 | 是：MLIP 原子嵌入经桥接注入 LLM | 基线含 CIF 文本 LoRA LLM（远差于融合）、simple adapter；**无** shuffled/mismatched 结构、无去结构消融 | 无校准、无延迟数字（[arXiv v3 HTML](https://arxiv.org/html/2502.13107v3)）。NMI 版是否增补对照 **未核实** |

## 3. 补充检索（2024–2026）最接近的 5 篇

| 论文 | 关系 | 来源 |
|---|---|---|
| CAST (Lee et al., 2025, arXiv) | coGN 节点 × MatSciBERT 文本的交叉注意力；text-only、graph-only、数值描述符替代文本等消融；**无** shuffled/mismatched、无合成任务；3 seed 误差 | [arXiv:2502.06836](https://arxiv.org/abs/2502.06836) |
| LLM4Mat-Bench (Niyongabo Rubungo et al.) | LLM 材料性质基准（含 CIF/文本输入、生成与微调）；MLST 6, 020501 (2025)；具体对照内容 **未核实** | [10.1088/2632-2153/add3bb](https://doi.org/10.1088/2632-2153/add3bb) |
| AtomWorld (Lv et al., 2025, arXiv) | LLM 晶体空间推理基准（CIF 修改、原始坐标 PointWorld、StructProp），显示 LLM 坐标推理差；不涉及 GNN 融合（细节据摘要/二手摘要，**部分未核实**） | [arXiv:2510.04704](https://arxiv.org/abs/2510.04704) |
| Atomistic Language Models (Edamadaka et al., 2026-06, arXiv) | 认为文本编码丢失原子信息，用连续桥接把原子编码器接入 LLM（生成任务为主）；摘要未见错配对照 | [arXiv:2606.21395](https://arxiv.org/abs/2606.21395) |
| SCALAR (Polat et al., 2026-01, arXiv) | 材料基础模型的结构幻觉/一致性评测；内容 **未核实**（仅核对题名与日期） | [arXiv:2601.22312](https://arxiv.org/abs/2601.22312) |

另：CrysMMNet ([arXiv:2307.05390](https://arxiv.org/abs/2307.05390)) 做了文本+图融合与文本表示消融；是否有错配对照 **未核实**。检索未找到任何在材料文本+图融合中使用 **mismatched/swapped graph** 或 **置零图嵌入** 对照的论文（不能证明不存在，只是本次检索未命中）。

## 4. 相对我们主张：已被覆盖 vs 未被覆盖

**已被覆盖（必须引用并据此定位）**
- “文本 LLM 用不上坐标、几何 GNN 能用”这一核心现象：#1 已在 NCS 2026 正式发表（“geometric blindness”，至 70B、至 2M 结构、多种文本表示）。我们不能把它当作新发现，只能作为在 Qwen 系 decoder、分类头 / 标签生成 / 决策模型这些设置上的**复现与延伸**。
- **合成任务设计高度相似**：#1 已用 α·类别项 +(1−α)·成对距离势的合成数据分离类别与坐标信息。我们的合成任务必须明确写成沿用/改编 #1，否则审稿人会认为是重复。
- **冻结文本嵌入 + 冻结 ALIGNN 嵌入拼接 + MLP，并在 JARVIS 的 MBJ 带隙与 spillage 上评估**：#2 已做（回归形式），且结论同样是“文本单独不如 GNN，拼接带来小幅增益”。数据集与融合方式重合度很高。
- 交叉注意力 / 对比 / 桥接式融合：#3、CAST、#5、#7 已覆盖；#7 已显示纯 CIF 文本 LLM 远差于结构感知融合模型。
- 编码器 + 线性分类头的文本模型（#4 T5 encoder；#1 BERT 回归头）以及生成式输出（#1 Llama、#7 Mistral）均已有人做，但没有在同一任务上对照。

**未被覆盖（本次检索范围内）——可主张的空白**
- 在文本+图融合模型上做**机制对照**：用另一材料的错配图替换、把图嵌入置零，以检验增益是否来自样本特异的几何。7 篇 + 补充检索均无此对照（#2 只有 text-only/graph-only 消融，CAST 同）。这是最强的新颖点。
- 把**合成 α 任务用于融合模型**，检验融合能否恢复坐标分量：#1 期刊版 limitations 明确写明未研究文本与显式坐标嵌入的融合，正好可作为“已知空白”的引用依据。
- 同一底座（Qwen）下 **分类头 vs 标签生成 vs 决策模型** 的输出方式对照，在坐标利用问题上：部分覆盖（#1 有 BERT 头 vs Llama 生成，但底座不同、任务为回归）。
- JARVIS MBJ 带隙 / spillage 的**二分类**表述 + **校准（ECE/NLL/Brier）** + **延迟**：所查论文均未报告校准指标或定量延迟。属增量但未覆盖。
- 容量匹配头对照：所查论文均未见。

**风险提示**：创新点应从“LLM 看不到坐标”（已发表）转为“融合增益的来源可被因果性对照识别（错配/置零图 + 合成 α）”，并在 related work 中正面对比 #1 与 #2。

## 5. 未核实清单
- MatText 是否有会议正式录用版；MatMMFuse 的 ICLR 2025 workshop 版本。
- #3、#4、#7 的期刊版是否新增了消融/对照（本表依据 arXiv 版）。
- LLM4Mat-Bench、AtomWorld、SCALAR、CrysMMNet 的具体对照细节。

<!-- end: novelty_check_2026-11-10.md by literature-scout -->
