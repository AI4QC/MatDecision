# Independent full review — paper-outline-v006

- Reviewer: B；日期：2026-11-17；阶段：Paper Outline。
- 批次基线commit：`23878e8d2d96662d1d375184dc699b94eb2fe933`。
- 冻结manifest：`manifests/paper-outline-v006.json`；SHA256 `8a8fdb66a5fbdd1a395909d788d39aab903af07be138a2f8250843447c92b096`。
- 总判定：**PASS**。在本版范围和可用证据内，没有未解决实质问题，没有会改变主线、数值或图源可执行性的阻塞项。可交作者审阅；不需为本轮结构修改新增实验或实际绘图。

## 1. Frozen identities and complete reading

本次正式审阅前重新读取full-review规范。全部9成果、47来源共56文件核对字节数与SHA256，56/56匹配；末次复核仍一致。不是只审diff或采信主代理摘要。

| Artifact | Lines | SHA256 |
|---|---:|---|
| `current/claim-evidence.md` | 105 | `4813b1f72c0c52a0730a64b938258897d76f8824fdcde2b0c90a826bad6351e9` |
| `current/evidence-notes.md` | 60 | `7dd87333532f7e7643759437d7c51c2ffadc240cc618f59cffb8c558535b035a` |
| `current/figure-outline.md` | 100 | `c45f0821899f23848d5b0d739ec69bf5caa84a11717f8c74b2a167f2bf4e6f49` |
| `current/paper-outline.md` | 206 | `cce2188307f8e1610d3f1387f3959c0e38bcfeeccd2e8e097353851c19bdcfa0` |
| `current/pr5-si-assessment.md` | 97 | `f5969d95665e4c00f8bea20ed50ebdaf3f6964783db77e1434c912c9a3375069` |
| `current/reference-map.csv` | 61 | `3b183846253056aeb29c88355a4f277f65da39d55e7c88b7cc219bb6c68e804c` |
| `current/references.bib` | 639 | `a05253facc458a056dc4ccd0be5a942327705d183512134463be05eb9edadd00` |
| `current/references.md` | 367 | `568c207e4a19129fd9cd410a26814a0f3ffeaa6207d2ef71d4756e0ecfafd5bb` |
| `current/si-outline.md` | 163 | `e60ec288b7787f254b080cb7cbac37c448d1297f1fffe1e583a5482e71ad16c4` |

七份变更成果均完整重读，未截断；两份未变成果仅在核同SHA后复用已完成的全文阅读：

- `paper-outline.md`：全文206行，P1–P3、图表安排、M1–M5、Results四节全部16段、D1–D3、I1–I4、Abstract四条均覆盖。
- `figure-outline.md`：全文100行，所有全局定义、F1a–d/F2a–d/F3a–d/F4a–d/F5a–d、表1、FS1–FS6d/TS7和未完成图范围均覆盖；新面板数、实际筛选键、误差定义与取数完整性核对。
- `si-outline.md`：全文163行，S1–S7各段、实现细节承接、参考/图号与旧图谱系限制完整覆盖。
- `claim-evidence.md`：全文105行，C01–C14及完成/解释/未完成分工；新I2文献比较、新I3接口依据和重新编排后的图号逐项读完。
- `evidence-notes.md`：全文60行，本轮结构调整、来源状态、数值/聚合、图源/文献限制和作者事项完整覆盖。
- `references.md`：全文367行，全部60条出版身份、真实段落用途和有界阅读说明重新阅读。
- `reference-map.csv`：全部60行×11字段完整解析并逐条读完；ID、题名、年份、DOI、原始网址、用途、段落与阅读层级对应来源目录，所有定位重新核对。
- `references.bib`与`pr5-si-assessment.md`：SHA与v005完全相同，复用v004/v005已完成的全文阅读和书目/固定PR11文件核对；没有把未变等同未读。详细先前范围见`reviews/paper-outline-v004.md`和`reviews/paper-outline-v005.md`。

## 2. Sources and scientific checking scope

- 新`author-feedback-v006.json`全文读取，确认它记录直接用户意见，而非文档转述自动产生的执行授权。
- 变更`references-20261117.json`顶层说明及R01–R60所有字段全文重读，分R01–20、21–40、41–60读取，无截断。变化是段落映射，原始元数据、支持转述与真实阅读层级继续适用；不声称本轮读取60篇全文。
- 其余45来源与v005同SHA，明确复用先前完整阅读：原15科研材料及索引、v002原始文献核对、v003会议指引、模型卡、PR5全部固定head文件/metadata/脚本/状态/紧凑提取、PRX官方与三篇真实Research Article有界阅读记录、P0 source-map等。
- 对本轮引言的新比较，额外只读复核了既有`literature-verification-v002.json`中的Jablonka及LLM-Prop原始摘要：前者的优势限其化学/材料任务及低数据情况下的专用/传统ML比较；后者明示其TextEdge带隙预测和直接/间接分类等任务相对所比较GNN的优势。新I2没有把前者泛称优于GNN，也没有把后者外推为LLM普遍优胜。
- LLM-Prop的T5编码器表述复用此前原始作者代码/框架片段核对；材料LLM生成回答与编码器直接分类的接口已区分。R27限其所测模型的坐标利用发现；R28提供规范评测背景，不代替本文实测。
- 预备阶段再次读R31–R33与模型卡：I3只把直接选项、不同规模、可融合结构当适用动机；语义任务速度/概率和默认温度没有外推材料成绩，也没有由Qwen嵌入报告推定JevEmbed历史checkpoint。
- 全部数值源CSV与v005哈希相同，原始材料/预测未改。13个外部P0小型表再次核精确路径、字节与SHA，全部与既有source-map相符；先前独立重算的36行概率、18行严格对、18行risk80可复用。本轮没有重新训练、重新推断、重算bootstrap、读取92MB逐样本risk源或访问集群。

## 3. Direct author feedback acceptance

| User constraint | Finding |
|---|---|
| Introduction四段及指定逻辑 | PASS。I1合并材料需求和组成/GNN路线，暂不展开开销/置信度；I2给材料LLM特定优势、坐标/接口限制后引三维需求；I3为语义决策形态、材料接口与实测动机；I4为本工作。旧独立I5已删除 |
| Methods 4–5节、简述、不配图 | PASS。M1–M5五节，主稿Methods没有图号/图片引用，模板、超参、revision、训练/计时/统计实现细节承接到SI |
| Discussion 2–3概括段 | PASS。D1–D3三段，无图号和具体结果数字；主题为意义、共同取舍和外推范围，没有将细诊断重新铺回Discussion |
| Results保留四节 | PASS。仍为纯模型、融合增量、效率、概率质量四节；数值、反例、条件推断和机制解释边界保留在对应段落 |
| 图2–4各四个有效panel | PASS。图2/4按四任务分面；图3两任务绝对AUROC加两类必要参照的森林图，非为凑数量重复整表 |
| Methods不配图，F1只作概览 | PASS。F1对应I3–I4及R1-P1，仅示接口、家族、覆盖、三维问题；冻结/维度/训练实现留SI |
| Abstract高度精简并沿引言逻辑 | PASS。四条分别是背景缺口、决策动机/本工作、有界结果、意义；未扩写正文或用无证据数字填满摘要 |
| 60引用及映射同步 | PASS。60条文献都保留真实引用；源码目录/MD/CSV映射同步，BibTeX身份未改 |

## 4. Figure and citation executability

- F2a/b在固定组成摘要中各有五模型AUROC，F4a/b各有四个非空时延点；LightGBM缺项保留NA。D0/D7/D8与实际模型名对应，传统基线没有SD时不填零。
- F2c/d各有三读出；F3a/b各有七系统；F4c/d各有九主系统。F3c/d在真实两任务、pooled和正确family筛选下各有六组差值及完整条件区间，不混入alpha合成任务。
- F3的种子SD与组bootstrap区间分开；F4只用记录p50、保留4090/4090D混合标记，不建严格同硬件排行榜。适配GPU·h进入SI仍有明确字段与单次均值含义。
- F5/SI继续区分raw/cal、bin加权与逐run风险后种子平均；现有曲线和待从已有源整理的raw风险不混淆。
- 引用映射双向核对：CSV所有**123处**定位均在实际对应R编号引文行；主稿/SI所有实际引文也都反向存在于映射，覆盖**60个唯一文献编号**。未把SI全局“R01–R60目录”当段落科学引用。
- 所有主图/SI编号仍是蓝图。没有将未导出图、未补齐实现参数或公共DOI声称为已完成。

## 5. Scientific boundaries and prior issue status

- 核心主线仍是精度、效率及概率质量；没有把机制或AUROC信息分解提升为主要几何因果贡献。
- Glass传统基线更好、MBJ普通标签生成接近THIS-THAT、Spillage＋CGTNet配对区间跨零、两个Spillage融合ECE反例、轻量模型精度代价及独立GNN记录更快均保留。
- Phase2模型选择探索性、三种子同一测试集、条件bootstrap未作确认性多重校正、机制自身参考与保存F1参照、MBJ基线漂移及独立诊断仍可见；摘要压缩没有创造新的确认性、等效或风险保证。
- **R4-01继续已解决。** 五文档/既有source-map仍区分保存脚本读取宽松表、现存CSV数值与严格提取一致、旧SVG/PNG生成链未核；FS6c使用已核严格源。没有回退为错误谱系断言。
- **新实质问题：无。** 不以个人措辞偏好、实际图尚未生成或未新增实验制造REVISE。

## 6. Non-blocking author items and stopping condition

- 正式扩写时，从现有配置补齐标签阈值、类比例、模型revision、参数更新及计时范围；摘要/Caption继承当前主线中明确的校准相位与记录开销口径。
- 后续按蓝图导出新图、图源表及Caption；raw完整风险从已有源按相同规则整理，旧图谱系未核不作为新图依据。
- 公共存档、DOI及第三方/派生权重许可仍按真实状态处理；无需为当前Paper Outline另开训练。

上述不是本轮大纲交作者审阅的阻塞。完成root本地Git版本记录后，应停止本批工作供用户审阅；本review不授权push、提交新作业、外部发布或投稿。
