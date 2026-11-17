# References

- 60篇独立学术文献，编号R01–R60；用于正文、方法及SI，按论证需要取用，不把数量当作期刊要求。
- 已核DOI/原始页面元数据并阅读摘要或所列原始片段；不声称60篇全文精读。R42为历史原文引言扫描，R43补充评分公式；逐条阅读层级与来源见 `sources/references-20261117.json`。
- 三篇PRX Intelligence样例只作写作参考；模型卡另作权重来源记录，不挤入60篇学术条目。
- 本稿未执行的DeLong、FDR校正、深集成、MC dropout、共形或LOCO方法，只能用于方法区别和讨论，不写为已实施。

## R01 — 材料ML背景

- Keith T. Butler; Daniel W. Davies; Hugh Cartwright et al.. Machine learning for molecular and materials science. Nature (2018) 559, 547-555. [原始条目](https://doi.org/10.1038/s41586-018-0337-2)。
- 建议段落：`paper-outline.md:I1; si-outline.md:S7-P2`；用途：背景综述：性质预测与材料发现的联系，不替代本文实测结果。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R02 — 材料ML背景

- Jonathan Schmidt; Mário R. G. Marques; Silvana Botti et al.. Recent advances and applications of machine learning in solid-state materials science. npj Computational Materials (2019) 5, 83. [原始条目](https://doi.org/10.1038/s41524-019-0221-0)。
- 建议段落：`paper-outline.md:I1`；用途：固体材料机器学习的任务与方法背景。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R03 — 材料ML背景

- Juan J. de Pablo; Nicholas E. Jackson; Michael A. Webb et al.. New frontiers for the materials genome initiative. npj Computational Materials (2019) 5, 41. [原始条目](https://doi.org/10.1038/s41524-019-0173-4)。
- 建议段落：`paper-outline.md:I1`；用途：数据驱动材料研究需求与可复用预测能力。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R04 — 数据工具

- Anubhav Jain; Shyue Ping Ong; Geoffroy Hautier et al.. Commentary: The Materials Project: A materials genome approach to accelerating materials innovation. APL Materials (2013) 1, 011002. [原始条目](https://doi.org/10.1063/1.4812323)。
- 建议段落：`paper-outline.md:M1; si-outline.md:S1-P1; si-outline.md:S7-P1`；用途：Materials Project原始数据来源背景，不混用数据版本。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R05 — 数据工具

- Kamal Choudhary; Kevin F. Garrity; Andrew C. E. Reid et al.. The joint automated repository for various integrated simulations (JARVIS) for data-driven materials design. npj Computational Materials (2020) 6, 173. [原始条目](https://doi.org/10.1038/s41524-020-00440-1)。
- 建议段落：`paper-outline.md:M1; si-outline.md:S1-P1; si-outline.md:S7-P1`；用途：JARVIS数据与性质来源。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R06 — 数据工具

- Alexander Dunn; Qi Wang; Alex Ganose et al.. Benchmarking materials property prediction methods: the Matbench test set and Automatminer reference algorithm. npj Computational Materials (2020) 6, 138. [原始条目](https://doi.org/10.1038/s41524-020-00406-3)。
- 建议段落：`paper-outline.md:M1; si-outline.md:S1-P1; si-outline.md:S7-P1`；用途：Matbench任务与评价协议。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R07 — 数据工具

- Logan Ward; Alexander Dunn; Alireza Faghaninia et al.. Matminer: An open source toolkit for materials data mining. Computational Materials Science (2018) 152, 60-69. [原始条目](https://doi.org/10.1016/j.commatsci.2018.05.018)。
- 建议段落：`paper-outline.md:M2; si-outline.md:S1-P2`；用途：材料描述符与传统基线特征背景；实际特征另以配置为准。
- 阅读范围：Original PDF abstract and first-page bibliographic data read; not a full-paper implementation audit.

## R08 — 数据工具

- Shyue Ping Ong; William Davidson Richards; Anubhav Jain et al.. Python Materials Genomics (pymatgen): A robust, open-source python library for materials analysis. Computational Materials Science (2013) 68, 314-319. [原始条目](https://doi.org/10.1016/j.commatsci.2012.10.028)。
- 建议段落：`paper-outline.md:M2; si-outline.md:S1-P2`；用途：晶体结构解析与数据处理工具。
- 阅读范围：Original PDF abstract and first-page bibliographic data read; not a full-paper implementation audit.

## R09 — 数据工具

- Alex M. Ganose; Anubhav Jain. Robocrystallographer: automated crystal structure text descriptions and analysis. MRS Communications (2019) 9, 874-881. [原始条目](https://doi.org/10.1557/mrc.2019.94)。
- 建议段落：`paper-outline.md:M2; si-outline.md:S1-P2`；用途：结构到文本的表示路线；不声称本稿所有文本都由该工具产生。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R10 — 组成基线

- Logan Ward; Ankit Agrawal; Alok Choudhary et al.. A general-purpose machine learning framework for predicting properties of inorganic materials. npj Computational Materials (2016) 2, 16028. [原始条目](https://doi.org/10.1038/npjcompumats.2016.28)。
- 建议段落：`paper-outline.md:M2; paper-outline.md:I2; si-outline.md:S1-P2`；用途：材料组成特征与传统基线。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R11 — 组成基线

- Rhys E. A. Goodall; Alpha A. Lee. Predicting materials properties without crystal structure: deep representation learning from stoichiometry. Nature Communications (2020) 11, 6280. [原始条目](https://doi.org/10.1038/s41467-020-19964-7)。
- 建议段落：`paper-outline.md:R1-P2; paper-outline.md:R1-P4; paper-outline.md:D1; paper-outline.md:I2`；用途：Roost组成预测原始方法。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R12 — 组成基线

- Anthony Yu-Tung Wang; Steven K. Kauwe; Ryan J. Murdock et al.. Compositionally restricted attention-based network for materials property predictions. npj Computational Materials (2021) 7, 77. [原始条目](https://doi.org/10.1038/s41524-021-00545-1)。
- 建议段落：`paper-outline.md:R1-P4; paper-outline.md:I2`；用途：CrabNet：组成表征的相关工作，不列为本稿已跑基线。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R13 — 组成基线

- Ke, Guolin; Meng, Qi; Finley, Thomas et al.. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems (2017) 30. [原始条目](https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)。
- 建议段落：`paper-outline.md:R1-P2; paper-outline.md:I2`；用途：LightGBM原始方法。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R14 — 组成基线

- Tianqi Chen; Carlos Guestrin. XGBoost: A Scalable Tree Boosting System. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (2016), 785-794. [原始条目](https://doi.org/10.1145/2939672.2939785)。
- 建议段落：`paper-outline.md:I2`；用途：提升树相关背景，与实际LightGBM基线区分。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R15 — 图模型

- Tian Xie; Jeffrey C. Grossman. Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties. Physical Review Letters (2018) 120, 145301. [原始条目](https://doi.org/10.1103/physrevlett.120.145301)。
- 建议段落：`paper-outline.md:D1; paper-outline.md:I2`；用途：晶体图神经网络基础方法。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R16 — 图模型

- K. T. Schütt; H. E. Sauceda; P.-J. Kindermans et al.. SchNet – A deep learning architecture for molecules and materials. The Journal of Chemical Physics (2018) 148, 241722. [原始条目](https://doi.org/10.1063/1.5019779)。
- 建议段落：`paper-outline.md:I2`；用途：原子结构表征方法背景。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R17 — 图模型

- Chi Chen; Weike Ye; Yunxing Zuo et al.. Graph Networks as a Universal Machine Learning Framework for Molecules and Crystals. Chemistry of Materials (2019) 31, 3564-3572. [原始条目](https://doi.org/10.1021/acs.chemmater.9b01294)。
- 建议段落：`paper-outline.md:I2`；用途：MEGNet图网络性质预测路线。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R18 — 图模型

- Kamal Choudhary; Brian DeCost. Atomistic Line Graph Neural Network for improved materials property predictions. npj Computational Materials (2021) 7, 185. [原始条目](https://doi.org/10.1038/s41524-021-00650-1)。
- 建议段落：`paper-outline.md:M3; paper-outline.md:I2; si-outline.md:S1-P3`；用途：ALIGNN本稿骨干来源。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R19 — 图模型

- Song, Zhilong; Lu, Shuaihua; Zhou, Qionghua et al.. T2MAT (text-to-materials): A universal agent for generating material structures with goal properties from a single sentence. arXiv (2024). [原始条目](https://arxiv.org/abs/2407.06489)。
- 建议段落：`paper-outline.md:M3; si-outline.md:S1-P3`；用途：CGTNet公开方法来源；CGTNet-R恢复实现须另记版本差异。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R20 — 图模型

- Jie Cao; Kai Huang; Jian Mao et al.. Physics-informed graph neural network representation learning for crystal property prediction. npj Computational Materials (2026) 12, 314. [原始条目](https://doi.org/10.1038/s41524-026-02131-9)。
- 建议段落：`paper-outline.md:M3; si-outline.md:S1-P3`；用途：本稿晶体AtomNet来源，不能误引同名药物模型。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R21 — 图模型

- Yan, Keqiang; Liu, Yi; Lin, Yuchao et al.. Periodic Graph Transformers for Crystal Material Property Prediction. arXiv (2022). [原始条目](https://arxiv.org/abs/2209.11807)。
- 建议段落：`paper-outline.md:I2`；用途：Matformer周期性结构表示相关工作。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R22 — 图模型

- Chi Chen; Shyue Ping Ong. A universal graph deep learning interatomic potential for the periodic table. Nature Computational Science (2022) 2, 718-728. [原始条目](https://doi.org/10.1038/s43588-022-00349-3)。
- 建议段落：`paper-outline.md:I2`；用途：通用原子势与图表示背景，不等同本稿GNN分类器。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R23 — 材料语言

- Kevin Maik Jablonka; Philippe Schwaller; Andres Ortega-Guerrero et al.. Leveraging large language models for predictive chemistry. Nature Machine Intelligence (2024) 6, 161-169. [原始条目](https://doi.org/10.1038/s42256-023-00788-1)。
- 建议段落：`paper-outline.md:D1; paper-outline.md:I3`；用途：GPT3向化学与材料预测迁移。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R24 — 材料语言

- Andre Niyongabo Rubungo; Craig Arnold; Barry P. Rand et al.. LLM-Prop: predicting the properties of crystalline materials using large language models. npj Computational Materials (2025) 11, 186. [原始条目](https://doi.org/10.1038/s41524-025-01536-2)。
- 建议段落：`paper-outline.md:R1-P4; paper-outline.md:D1; paper-outline.md:I3; si-outline.md:S1-P2`；用途：晶体文本与直接预测头前例。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R25 — 融合相关

- Yingheng Tang; Wenbin Xu; Jie Cao et al.. A multimodal large language model for materials science. Nature Machine Intelligence (2026) 8, 588-601. [原始条目](https://doi.org/10.1038/s42256-026-01214-y)。
- 建议段落：`paper-outline.md:R2-P4; paper-outline.md:I5`；用途：MatterChat结构与语言桥接，非本稿式F1的首创证据。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R26 — 融合相关

- Youjia Li; Vishu Gupta; Muhammed Nur Talha Kilic et al.. Hybrid-LLM-GNN: integrating large language models and graph neural networks for enhanced materials property prediction. Digital Discovery (2025) 4, 376-383. [原始条目](https://doi.org/10.1039/d4dd00199k)。
- 建议段落：`paper-outline.md:R2-P4; paper-outline.md:D2; paper-outline.md:I5`；用途：图文融合已有先例；不把特征拼接称全新方法。
- 阅读范围：Original author-institution abstract read; publisher-metadata short description rejected as inconsistent.

## R27 — 输入信息

- Nawaf Alampara; Santiago Miret; Kevin Maik Jablonka. Less can be more for predicting properties with large language models. Nature Computational Science (2026) 6, 1124-1132. [原始条目](https://doi.org/10.1038/s43588-026-01045-2)。
- 建议段落：`paper-outline.md:D2; paper-outline.md:I3; si-outline.md:S5-P1; si-outline.md:S6-P1`；用途：文本表示简化与信息利用背景；不证明本稿坐标无效。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R28 — 材料语言

- Rubungo, Andre Niyongabo; Li, Kangming; Hattrick-Simpers, Jason et al.. LLM4Mat-Bench: Benchmarking Large Language Models for Materials Property Prediction. arXiv (2024). [原始条目](https://arxiv.org/abs/2411.00177)。
- 建议段落：`paper-outline.md:I3`；用途：LLM材料评测相关协议，不能声称首次所有LLM材料benchmark。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R29 — 材料语言

- Vahe Tshitoyan; John Dagdelen; Leigh Weston et al.. Unsupervised word embeddings capture latent knowledge from materials science literature. Nature (2019) 571, 95-98. [原始条目](https://doi.org/10.1038/s41586-019-1335-8)。
- 建议段落：`paper-outline.md:I3`；用途：材料文本预训练表示的早期背景。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R30 — 材料语言

- Amalie Trewartha; Nicholas Walker; Haoyan Huo et al.. Quantifying the advantage of domain-specific pre-training on named entity recognition tasks in materials science. Patterns (2022) 3, 100488. [原始条目](https://doi.org/10.1016/j.patter.2022.100488)。
- 建议段落：`paper-outline.md:R1-P4; paper-outline.md:I3`；用途：材料领域语言模型背景与通用决策适配区别。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R31 — 决策模型

- Cheng, Zehua; Dai, Wei; Sun, Jiahao. this-that-model-1.0: A typed decision model that decides in 30 ms, for a millionth of a cent. arXiv (2026). [原始条目](https://arxiv.org/abs/2609.23886)。
- 建议段落：`paper-outline.md:M3; paper-outline.md:I4; si-outline.md:S1-P3`；用途：通用typed决策模型的定义；原生任务速度不外推材料。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R32 — 决策模型

- Deng, Boyuan; Fan, Shuyi; Zhang, Hongyang et al.. Jev for Scientific Decisions: Evaluating Semantic Choices and Their Consequences. arXiv (2026). [原始条目](https://arxiv.org/abs/2609.24965)。
- 建议段落：`paper-outline.md:M3; paper-outline.md:I4; si-outline.md:S1-P3`；用途：科学语义决策相关工作，不能声称首次科学Jev应用。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R33 — 语言骨干

- Zhang, Yanzhao; Li, Mingxin; Long, Dingkun et al.. Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models. arXiv (2025). [原始条目](https://arxiv.org/abs/2506.05176)。
- 建议段落：`paper-outline.md:M3; si-outline.md:S1-P3`；用途：JevEmbed所用嵌入骨干背景，决策适配权重另用模型卡。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R34 — 语言骨干

- An Yang; Anfeng Li; Baosong Yang et al.. Qwen3 Technical Report. arXiv (2025). [原始条目](https://arxiv.org/abs/2505.09388)。
- 建议段落：`paper-outline.md:M3; si-outline.md:S1-P3`；用途：Qwen家族技术背景；实际Qwen3.5权重不可用本报告替代。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R35 — 重复性与漂移

- Youjia Li; Daniel Wines; Kamal Choudhary et al.. Determinism analysis in Hybrid-LLM-GNN modeling for materials property prediction. Machine Learning: Science and Technology (2026) 7, 035031. [原始条目](https://doi.org/10.1088/2632-2153/ae696b)。
- 建议段落：`paper-outline.md:M8; si-outline.md:S6-P4`；用途：融合模型软硬件重复性文献；本稿漂移的背景边界，不据此断定实际漂移根因。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R36 — 语言骨干

- Colin Raffel; Noam Shazeer; Adam Roberts et al.. Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer. Journal of Machine Learning Research (2020) 21, 1-67. [原始条目](https://jmlr.org/papers/v21/20-074.html)。
- 建议段落：`paper-outline.md:I3; si-outline.md:S1-P2`；用途：T5与直接预测适配的背景来源。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R37 — 适配方法

- Edward J. Hu; Yelong Shen; Phillip Wallis et al.. LoRA: Low-Rank Adaptation of Large Language Models. arXiv (2021). [原始条目](https://arxiv.org/abs/2106.09685)。
- 建议段落：`paper-outline.md:M4; si-outline.md:S1-P3`；用途：低秩适配方法；以实际配置说明用了哪些模块。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R38 — 训练方法

- Diederik P. Kingma; Jimmy Ba. Adam: A Method for Stochastic Optimization. arXiv (2014). [原始条目](https://arxiv.org/abs/1412.6980)。
- 建议段落：`paper-outline.md:M4; si-outline.md:S1-P3`；用途：优化器原始方法，实际算法以运行配置核对。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R39 — 训练方法

- Ilya Loshchilov; Frank Hutter. Decoupled Weight Decay Regularization. arXiv (2017). [原始条目](https://arxiv.org/abs/1711.05101)。
- 建议段落：`paper-outline.md:M4; si-outline.md:S1-P3`；用途：AdamW与权重衰减方法。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R40 — 效率方法

- Tri Dao; Daniel Y. Fu; Stefano Ermon et al.. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. arXiv (2022). [原始条目](https://arxiv.org/abs/2205.14135)。
- 建议段落：`si-outline.md:S3-P3`；用途：计时的软件实现背景；不把内核速度当材料模型科学优势。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R41 — 概率评价

- Chuan Guo; Geoff Pleiss; Yu Sun et al.. On Calibration of Modern Neural Networks. International Conference on Machine Learning (2017) 70, 1321-1330. [原始条目](https://proceedings.mlr.press/v70/guo17a.html)。
- 建议段落：`paper-outline.md:M7; paper-outline.md:R4-P2; paper-outline.md:I5; si-outline.md:S3-P1`；用途：温度校准与置信度正确率关系。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R42 — 概率评价

- Glenn W. Brier. Verification of forecasts expressed in terms of probability. Monthly Weather Review (1950) 78, 1-3. [原始条目](https://doi.org/10.1175/1520-0493(1950)078<0001:vofeit>2.0.co;2)。
- 建议段落：`paper-outline.md:M7; paper-outline.md:R4-P1; si-outline.md:S3-P1`；用途：Brier评分的历史原始来源；本稿二类求和公式同时由R43 Sec.3.1及实际实现支撑，不声称已读完1950全文。
- 阅读范围：Original title/introduction and initial definition paragraph reproduced in slide deck, PDF page 16; formula itself is supported by R43 Sec. 3.1. No abstract exists in original. Original AMS full text not retrieved.

## R43 — 概率评价

- Tilmann Gneiting; Adrian E Raftery. Strictly Proper Scoring Rules, Prediction, and Estimation. Journal of the American Statistical Association (2007) 102, 359-378. [原始条目](https://doi.org/10.1198/016214506000001437)。
- 建议段落：`paper-outline.md:M7; paper-outline.md:R4-P1; paper-outline.md:I5; si-outline.md:S3-P1`；用途：严格proper scoring与总体概率质量，区别于单独校准。
- 阅读范围：Original PDF abstract and first-page bibliographic data read; Sec.3.1 categorical quadratic/logarithmic score definitions also read.

## R44 — 概率评价

- Vaicenavicius, Juozas; Widmann, David; Andersson, Carl et al.. Evaluating model calibration in classification. arXiv (2019). [原始条目](https://arxiv.org/abs/1902.06977)。
- 建议段落：`paper-outline.md:M7; paper-outline.md:R4-P2; si-outline.md:S3-P1`；用途：校准评估与统计检验口径。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R45 — 概率评价

- Nixon, Jeremy; Dusenberry, Mike; Jerfel, Ghassen et al.. Measuring Calibration in Deep Learning. arXiv (2019). [原始条目](https://arxiv.org/abs/1904.01685)。
- 建议段落：`paper-outline.md:M7; paper-outline.md:R4-P2; si-outline.md:S3-P1`；用途：ECE对分箱等定义的敏感性。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R46 — 不确定性边界

- Yaniv Ovadia; Emily Fertig; Jie Ren et al.. Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift. arXiv (2019). [原始条目](https://arxiv.org/abs/1906.02530)。
- 建议段落：`paper-outline.md:R4-P4; paper-outline.md:D3`；用途：分布漂移不确定性边界，不声称本稿已测OOD。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R47 — 不确定性边界

- Balaji Lakshminarayanan; Alexander Pritzel; Charles Blundell. Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. arXiv (2016). [原始条目](https://arxiv.org/abs/1612.01474)。
- 建议段落：`paper-outline.md:R4-P4; paper-outline.md:D3`；用途：多模型集成与单次类别概率区别；本稿三seed不是自动集成。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R48 — 置信筛选

- Yonatan Geifman; Ran El-Yaniv. Selective Classification for Deep Neural Networks. arXiv (2017). [原始条目](https://arxiv.org/abs/1705.08500)。
- 建议段落：`paper-outline.md:M7; paper-outline.md:R4-P3; paper-outline.md:I5; si-outline.md:S3-P2`；用途：风险—覆盖与拒判评价背景。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R49 — 置信筛选

- Ding, Yukun; Liu, Jinglan; Xiong, Jinjun et al.. Revisiting the Evaluation of Uncertainty Estimation and Its Application to Explore Model Complexity-Uncertainty Trade-Off. arXiv (2019). [原始条目](https://arxiv.org/abs/1903.02050)。
- 建议段落：`paper-outline.md:M7; paper-outline.md:R4-P3; si-outline.md:S3-P2`；用途：AURC与模型误差/置信排序的评价边界。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R50 — 不确定性边界

- Gal, Yarin; Ghahramani, Zoubin. Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. arXiv (2015). [原始条目](https://arxiv.org/abs/1506.02142)。
- 建议段落：`paper-outline.md:R4-P4; paper-outline.md:D3`；用途：认知不确定性方法背景；不是本稿已实施方法。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R51 — 不确定性边界

- Anastasios N. Angelopoulos; Stephen Bates. A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. arXiv (2021). [原始条目](https://arxiv.org/abs/2107.07511)。
- 建议段落：`paper-outline.md:R4-P4; paper-outline.md:D3`；用途：概率校准与覆盖保证的区别；不称本稿共形保证。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R52 — 统计

- B. Efron. Bootstrap Methods: Another Look at the Jackknife. The Annals of Statistics (1979) 7, 1-26. [原始条目](https://doi.org/10.1214/aos/1176344552)。
- 建议段落：`paper-outline.md:M8; si-outline.md:S2-P2`；用途：bootstrap基础，组重采样由数据依赖结构决定。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R53 — 统计

- Quinn McNemar. Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages. Psychometrika (1947) 12, 153-157. [原始条目](https://doi.org/10.1007/bf02295996)。
- 建议段落：`si-outline.md:S2-P3`；用途：McNemar样本配对检验，组相关未调整只辅助描述。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R54 — 统计

- Elizabeth R. DeLong; David M. DeLong; Daniel L. Clarke-Pearson. Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach. Biometrics (1988) 44, 837-845. [原始条目](https://doi.org/10.2307/2531595)。
- 建议段落：`si-outline.md:S2-P2`；用途：配对AUROC相关性背景，不暗示本稿用了DeLong检验。
- 阅读范围：Original PubMed-indexed abstract read through search results; direct publisher/full-text and direct PubMed page unavailable.

## R55 — 多重比较

- Yoav Benjamini; Yosef Hochberg. Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. Journal of the Royal Statistical Society Series B: Statistical Methodology (1995) 57, 289-300. [原始条目](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)。
- 建议段落：`paper-outline.md:M8; si-outline.md:S2-P3`；用途：多重比较的FDR原始方法背景；本研究现有54项探索性区间没有应用该程序，不写成已校正结论。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R56 — 指标

- Takaya Saito; Marc Rehmsmeier. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. PLOS ONE (2015) 10, e0118432. [原始条目](https://doi.org/10.1371/journal.pone.0118432)。
- 建议段落：`paper-outline.md:M5; si-outline.md:S2-P1`；用途：不平衡任务需PR类辅助指标，避免仅AUROC。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R57 — 评测边界

- Gavin C. Cawley; Nicola L. C. Talbot. On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. Journal of Machine Learning Research (2010) 11, 2079-2107. [原始条目](https://jmlr.org/papers/v11/cawley10a.html)。
- 建议段落：`paper-outline.md:M1; paper-outline.md:D4`；用途：模型选择泄漏与探索性评测边界。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R58 — 评测边界

- Sayash Kapoor; Arvind Narayanan. Leakage and the reproducibility crisis in machine-learning-based science. Patterns (2023) 4, 100804. [原始条目](https://doi.org/10.1016/j.patter.2023.100804)。
- 建议段落：`paper-outline.md:M1; paper-outline.md:D4`；用途：数据泄漏、划分与可复现性。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

## R59 — 泛化边界

- Bryce Meredig; Erin Antono; Carena Church et al.. Can machine learning identify the next high-temperature superconductor? Examining extrapolation performance for materials discovery. Molecular Systems Design & Engineering (2018) 3, 819-825. [原始条目](https://doi.org/10.1039/c8me00012c)。
- 建议段落：`paper-outline.md:D4`；用途：材料模型外推与leave-one-cluster-out背景；不是本稿已做新划分。
- 阅读范围：Original publisher abstract read through web search result; direct publisher requests returned 403.

## R60 — 泛化边界

- Kangming Li; Brian DeCost; Kamal Choudhary et al.. A critical examination of robustness and generalizability of machine learning prediction of materials properties. npj Computational Materials (2023) 9, 55. [原始条目](https://doi.org/10.1038/s41524-023-01012-9)。
- 建议段落：`paper-outline.md:D4; si-outline.md:S7-P2`；用途：benchmark分数不等于鲁棒性/泛化。
- 阅读范围：Original abstract read; bibliographic metadata checked against DOI record or primary original page. Full-paper methods/results not inferred from abstract.

