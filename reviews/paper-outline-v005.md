# Independent full review — paper-outline-v005

- 日期：2026-11-17；角色：B独立审阅者。
- 阶段：Paper Outline；基线commit：`1ac1b5578004f8b6957ccada46126a1d6d8e195a`。
- 绑定最终manifest：`manifests/paper-outline-v005.json`，SHA256 `c49f9f2f6942f868e569bf44d181a7315483d6bf4d24b539b5654631e351e9f7`。
- 初次未完成审阅的v005 manifest `0440e849ae43127a16d3fcdff35bade4a81057a8f20e0262f9e2daaacb061c5d`已被替代；本报告只判定最终re-freeze内容。
- 总判定：**PASS**。R4-01已闭环；本次范围内无未解决实质问题，无会改变主线、性能数值或图源可执行性的阻塞项。PASS仅针对现有证据支持的论文大纲及图表蓝图，不代表正文、全部图、公共存档或新实验已经完成。

## 1. Frozen artifact identities

9个成果、46个来源共55文件均重新读取字节核对SHA与大小，全部匹配最终manifest。

| Artifact | SHA256 |
|---|---|
| `current/claim-evidence.md` | `8fda0064d399702878df4fa6dd73d39c77dd7f312d080ce98ad8f63a0e820af6` |
| `current/evidence-notes.md` | `5c1870d87a77028add222d83398e04ecde0b550ae76222adcb6d9e0d8586a104` |
| `current/figure-outline.md` | `f21de090aca5732a863b35b16a3874927605f5a9d38313879d336ff6604f62e3` |
| `current/paper-outline.md` | `51b35e5095df6851aaf4bc7f29ff92bfbd3bf2726dcc06afaf84619f359abca0` |
| `current/pr5-si-assessment.md` | `f5969d95665e4c00f8bea20ed50ebdaf3f6964783db77e1434c912c9a3375069` |
| `current/reference-map.csv` | `6378de777e8eb47eeab136900bdbbbcb0581fb3988666d91b7da46a7a7b21de7` |
| `current/references.bib` | `a05253facc458a056dc4ccd0be5a942327705d183512134463be05eb9edadd00` |
| `current/references.md` | `17c396adf0626515fb25e4ddec5acdc562b485c242481f25148508b5ae425ddf` |
| `current/si-outline.md` | `665912b1457f4d5c98bff000e9ee93630f0a9c62dab79716b7fa7781a2c72ee2` |

## 2. Full reading coverage

本轮不是只审diff。最终版所有变更文件均全文重读；只有内容哈希未变的文件，才明确复用v004已经完成的全文阅读和证据核对。完整先前覆盖见`reviews/paper-outline-v004.md`。

| 成果 | 本版完整覆盖 |
|---|---|
| claim-evidence.md | 全文重读C01–C14、来源状态、观测/解释/未完成分工；C14谱系事实修正与科学限制一致 |
| evidence-notes.md | 全文重读全部范围、来源/聚合、轻量一致性、图源/文献边界及作者事项；修正未反向确认旧图定义 |
| figure-outline.md | 全文重读F1a–d、F2a–c、F3a–c、F4a–c、F5a–d、表1、FS1–FS6d/TS7与不作为完成图的项目；FS6c继续明确使用已核严格源 |
| paper-outline.md | 与v004相同SHA，复用已全文读取的P1–P3、图表安排、M1–M8、Results四节全部段落、D1–D4、I1–I6、A1–A5 |
| pr5-si-assessment.md | 全文重读全部11文件处置、SI主题/字段/状态、正文主线、不采纳内容、统计实现、最终时间与文献边界 |
| reference-map.csv | 最终版60行×11字段完整解析及逐条重读，全部129定位核到真正引文行；R01/R60不再将全局目录说明算引用 |
| references.bib | 与v004相同SHA，复用已全文读取的60条BibTeX及与来源完整作者顺序、标题、年份、DOI等交叉核对 |
| references.md | 最终版全文367行分块重读，60条出版身份、段落用途、阅读层级均覆盖；仅剔除两处非引文目录定位，保留真实论述引用 |
| si-outline.md | 全文重读S1–S7各段、图表/来源/引用对应；S6-P3保留严格同组成同原子数、相反标签、排名与同时正确率定义及重叠对限制 |

新增来源重读：

- `sources/p0-source-map-20261117.json`全部13记录、全部路径/字段/覆盖/限制、生成脚本、三提取索引和全局限制全文重读；SHA `af57f5d464368469f408edc35ec8397c9c8753606a25aa540d326ea57ad55d8f`。
- `sources/references-20261117.json`全部顶层说明与R01–R60的所有字段完整重读，包括完整作者顺序、DOI/原始网址、实际阅读层级、用途、中文转述及所有例外；SHA `bc13938cf14b065b8278b920a12fae331c7c9b7c823bffd210f910259facbec7`。
- 其余44个source文件与v004相同SHA，复用v004完整阅读。覆盖原15项科研来源及索引、v002六原始文献核对、v003会议指引、模型卡、PR5固定11个head文件与metadata/执行状态/脚本/三紧凑提取、PRX官方及三篇真实已发表Research Article的有界原始阅读材料。未因摘要或主代理解释替代本轮变更文件的全文。

## 3. Evidence and reference checks

- v004核对过的13个外部P0表本轮再次核精确路径、字节与SHA，全部与最终source-map相同；未重复计算未变结果。v004独立重算的36行概率、18行严格对与18行risk80继续适用，不能误说本版新完成了模型训练/逐样本评测。
- R01–R60均保留真实学术引用。最终CSV与来源目录的ID、标题、段落、支持用途一致；程序核对129处定位均在有效行且包含对应R编号。删除的是R01和R60在SI末尾“R01–R60目录”这一管理说明上的误定位，不删除I1或D4的真实支持。
- 主稿和BibTeX无变化；引用身份、60条独立文献数量和131→129处真实定位的区别明确。没有把60篇要求归于APS，也没有把实际仅摘要/局部阅读说成全文精读。
- PR5固定head、11文件和P0新旧时间边界继续有效；原PR计划不冒充执行结果，未完成的TOST/确认性校正/新视图/反事实重训不进入已完成科学主张。
- 原始配对含义、三种子SD、组成组条件bootstrap、可靠性bin加权和逐run风险聚合口径未变；大纲继续保留两个Spillage融合ECE反例、Glass反例、融合不一定最快及混合GPU计时限制。

本轮没有新增外部文献检索、原始预测重算、测试执行、新训练、图表导出或集群操作；不重复读取92MB逐样本risk源。旧SVG/PNG内容及实际生成链未核，正式稿也没有宣称本轮已核或替换它们。

## 4. Previous issue closed

**R4-01（P2）— 已解决。**

- 修正位置：`claim-evidence.md:96`、`evidence-notes.md:32`、`figure-outline.md:86`、`si-outline.md:136`、`pr5-si-assessment.md:44`，以及source-map的`pair_ranking_plot_source.scientific_limits`。
- 现稿一致区分三件事：保存R脚本读取宽松表；冻结plot CSV的全部18行rank/sd/pairs数值与严格提取一致；现存旧SVG/PNG定义及实际生成链仍未核。
- 新FS6c仍取已核`same_atom_pair_summary.csv`和明确unit的紧凑提取，不依赖不确定的旧图谱系；SI保留相反标签结构对排名与同时正确率的原始定义。
- 修正没有把“旧图来自宽松表”换成未经核验的“旧图一定严格”，也没有改变任何性能数据。无需新实验或重新绘制旧图来闭环本项。
- 审阅前re-freeze附加定位修正：R01/R60两处全局目录说明已移除于引用映射；六十篇真实引用和论证内容保留，已核129处真实位置。

## 5. PASS scope and substantive issues

- 主线：材料分类中纯决策、普通LLM、独立GNN与融合的精度、效率及概率质量；机制/信息/低数据量保持补充地位。
- 逻辑与证据：代表收益、反例、阶段协议、条件统计与未实施方法的界限保持一致；不从融合表现唯一归因几何或作分布无关风险保证。
- 图表：五主图及SI有实际来源字段、选择键、误差/聚合及状态；图号为蓝图，未把待绘文件宣称成已完成。
- 期刊风格与引用：官方要求、三篇实际样例观察、本文组织建议分开；60条引用按其有界阅读支持用途。
- **实质问题：无。** 不追加措辞偏好、全文要求或新训练要求。

## 6. Non-blocking author items

- 正式Methods从已有配置/日志补齐标签阈值、实际模型revision、参数更新、计时范围与类比例；参考文献不替代实施记录。
- 按蓝图导出新图及对应源数据/Caption；raw完整风险从已有run源按明确规则提取，不把cal曲线换标签。
- 公共DOI、数据/代码开放状态及第三方/派生权重许可按实际完成情况补写；私有共享定位不等于公共存档。
- 若正式稿保留“首次”，届时更新检索；本稿当前受限定位不需为完成大纲而追加实验。

上述事项不阻塞当前Paper Outline交用户审阅。本轮可由主代理完成Git版本记录后停下，等待用户审阅；不据PASS自动进入新实验、投稿或发布。
