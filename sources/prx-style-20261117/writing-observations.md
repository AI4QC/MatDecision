# PRX Intelligence：来源研究与写作观察

访问日期：2026-11-17。供本批构建者与主代理参考，不是对尚未冻结稿件的review，也不替代投稿适合性判断。

## 1. 来源与实际阅读范围

官方资料为APS的[About](https://journals.aps.org/prxintelligence/about)、[Scope](https://journals.aps.org/prxintelligence/scope)及[Information for Authors](https://journals.aps.org/prxintelligence/authors)。网页通过web工具实际读取；普通Python请求返回403，未声称下载到原始HTML或给出其哈希。

三篇样例均由APS官方metadata确认：`journal.id=PRXINTELLIGENCE`、`articleType=article`，出版日期不晚于访问日；并非其他PRX刊物、Editorial、Tutorial或仅accepted稿。

| 正式发表样例 | 选取理由 | 实际阅读范围 |
|---|---|---|
| Martin et al., [General Learning of the Electric Response of Inorganic Materials](https://doi.org/10.1103/b116-xy8k), PRX Intelligence **1**, 013006 (2026-07-28) | 无机材料、基础模型适配、不同性质及验证边界 | 完整未编号Introduction、IV Results、V Discussion；全部12个主图图注；SI引用[46]的职责说明。未完整读理论/方法推导或独立SI文件 |
| Kim and Kim, [Probabilistic Denoising for Reliable Signal Extraction in Spectroscopy](https://doi.org/10.1103/yh1d-64cc), PRX Intelligence **1**, 023005 (2026-10-20) | 概率可靠性、真实科学任务中的不确定性用途 | 完整未编号Introduction、I Results、II Discussion；全部5个主图图注；Methods及SI引用[12]职责。未读独立SI文件 |
| Mokhtar et al., [Machine-Learned Particle Flow as a Foundation Model for Collider Physics](https://doi.org/10.1103/v5n3-d3tn), PRX Intelligence **1**, 023012 (2026-11-04) | 表征复用、多任务对照、精度与复杂度、补充诊断组织 | 完整I Introduction；三个任务的Results小节；VII Discussion、VIII Conclusion；全部8主图及附录6图图注；评价设计及Appendix A/B。未通读所有任务实现/文献表 |

PDF来自合法开放获取APS接口：`https://harvest.aps.org/v2/journals/articles/{DOI}/fulltext`；三篇均200及CC-BY-4.0。PDF、完整文本临时保存于`/tmp/matdecision-prx-style-20261117/`，不复制整篇进成果。永久来源记录为：

- `sources/prx-style-20261117/published-samples.json`：官方元数据、出版日期、DOI、PDF/提取文本SHA-256、实际阅读范围。
- `sources/prx-style-20261117/*-selected-extract.txt`：必要的精简原始提取，注明作者来源、许可证、原提取行号。
- `sources/prx-style-20261117/official-guidance.json`：官方页面定位及有限转述，不是原HTML副本。

## 2. 官方要求与编辑准则

- 面向跨学科科学读者，解释必要术语；关键结果应联系相关文献和具体科学能力。Research Article没有篇幅上限，但仍需满足编辑准则与充分验证。
- About列出advance、connection、capabilities、insight四类突出贡献维度；列入范围不等于达到录用门槛。
- 参考文献需要标题；SI中的引用归入主文参考文献。正文须独立、可理解且有说服力；不能把支撑核心结论的必要证据全部挪到SI。
- 图宜随相应文字出现，颜色以外还应有符号/线型区分；正式稿需Data Availability Statement。
- **未见60篇参考文献或固定主图数的官方要求。约60篇是本次用户的组织目标。**

## 3. 样例观察，不作为期刊硬规则

### 3.1 材料电响应样例

- 叙事从具体物理用途进入，随后解释已有计算与模型路线的局限，再提出两项明确贡献；没有先堆算法名单。
- Results按能力层次组织：原能力保持、跨化学空间性质表现、再到动态/谱学用途。图1结构、图2数据覆盖、图3–8定量与异常、图9–12物理验证；12图是该文所需证据量。
- 段落通常先说明验证对象，再引图、解释大小和反例，最后限定结论。Discussion保留迁移模型不及专用模型的性质，以及数据重叠使外部比较不等于OOD。
- SI承担训练配置、计时、划分、附加曲线及协议；正文仍保留关键局限和主要对照。

### 3.2 概率去噪样例

- 引言由科学可靠性不足收敛到一个具体测量问题；Results先定义输出/损失，再示范重建、概率检查和下游参数提取。
- 五张图顺序为问题/模型→结果与误差→科学参数→另一测量→信息量关系。图注逐panel说明对象、对照和误差含义，统计符号有明确解释。
- 可靠性价值依靠下游误差传播及具体失败区域讨论建立，不能只用漂亮重建图代替。SI补架构、校准细节与额外样例。
- **本项目仅能借鉴论证链，不能借用其计数噪声、误差传播或科学参数可靠性结论，替代材料分类校准证据。**

### 3.3 粒子流基础模型样例

- 引言从原工作流丢失的信息出发，明确“已有表征是否还能服务其他任务”，再说明与前作的增量。
- 实验先定义统一BASELINE/AUGMENTED/PROBE，再按三个任务递进。主图共享颜色/线型意义；规模曲线与最终测试图分工，图注明示五种子IQR或所选模型，不混作一种误差。
- 主文8图展示接口、表征及任务证据；容量和非线性探针对照为附录6图。机制解释保留可能性语气，并说明尚未测试的条件。
- 这提供了补充诊断的组织例子，**不授权把该文的容量/探针实验变成本项目新增必做作业，也不支持把单次消融等同因果证明。**

## 4. 对本项目的建议，属于推论

- 保持三维评测主线，把“科学研究者在什么数据和资源条件下选择哪类模型”作为文章贯穿问题。PRX风格应体现可迁移的使用认识，不把benchmark名称或模型数量本身说成突出发现。
- 每个Results小节可扩成3–5组bullet：比较对象/协议、完整模式、代表效应、反例或适用条件、对使用者的意义。各段不恢复正式正文，也不重复管理性模板。
- 图1补任务、模型和输入接口；图2纯模型的跨任务表现；图3融合相对两组成模型的配对效应；图4精度—开销；图5概率质量、可靠性和风险—覆盖。可合并或拆分，但正文须看得到三条主线和两个单模态基线。
- PR#5的机制/信息分析以科学问题分SI：输入增加了什么、低数据量何时失效、合成任务检验哪种能力、干预敏感性与基线稳定性。保留全部必要反例；核心区间、主要速度条件与概率定义不能只留SI。
- 不通过新增图题或扩充60refs抬高结论强度。未纳入的曲线、逐种子和方法细节保留“需从已有记录整理”的状态；没有数据时不画成已观测结果。
- 主稿参考文献按支持作用定位；本notes中的三篇样例是文风/证据组织校准，不必为了期刊名全部引用进科学论证。

## 5. 边界与待冻结审阅

上述观察来自真实目标期刊文章的已列阅读部分，不是统计代表性期刊风格调查，更不是对全部论文科学结论的复核。没有对“MatDecision适合投稿/将被接收”作保证。用户要求的约60refs应由实际论证用途、原始来源核验和去重决定，不能凑引文；当前未在本notes替主稿完成全量引用审计。

本次来源研究完成后等待主代理冻结v004。正式review将独立完整读取冻结主稿、所有新纳入材料和引用核验表后一次性交付。
