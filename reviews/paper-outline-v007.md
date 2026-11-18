# Independent full review — paper-outline-v007

- 审阅者：B；日期：2026-11-18；阶段：Paper Outline。
- 基线：`70b8d8171b797581690b7f58c11525a593dc2005`。
- 冻结manifest：`manifests/paper-outline-v007.json`，SHA256 `a4c937e09e7da08fda18da08183edcf08beba0d9007a391f7540ae631fd21074`。
- 总判定：**PASS**。在本批Paper Outline范围和既有证据内无未解决实质问题，无影响主线、结果数值或交付身份的阻塞项。没有因图纲未迭代、图片未导出或缺少新实验制造修订要求。

## 1. Frozen identity

核验全部9个current成果、2个精确Markdown交付及48个source文件，59/59字节数与SHA256匹配最终manifest；末次写报告前重核仍一致。

| File | Lines | SHA256 |
|---|---:|---|
| `current/claim-evidence.md` | 105 | `99a7dd45d585e2f2612647edb24a23ed87c679ccdf4be5052f213efc59f2a2e6` |
| `current/evidence-notes.md` | 60 | `5bc40180b342a173257cc75e499e1f22da9aae97bf50043345b16552945ed23b` |
| `current/figure-outline.md` | 100 | `c45f0821899f23848d5b0d739ec69bf5caa84a11717f8c74b2a167f2bf4e6f49` |
| `current/paper-outline.md` | 199 | `c84225bd61544bb392bd1ec95119f570b9d43f279f47d9884ba8a94770d7ca04` |
| `current/pr5-si-assessment.md` | 97 | `f5969d95665e4c00f8bea20ed50ebdaf3f6964783db77e1434c912c9a3375069` |
| `current/reference-map.csv` | 61 | `1771a0f0b2bedaa8501c2b11bd7bc9c7da365a0484cd46c6e2d2eb999e2940d4` |
| `current/references.bib` | 639 | `a05253facc458a056dc4ccd0be5a942327705d183512134463be05eb9edadd00` |
| `current/references.md` | 367 | `a4e29e5add8aebe34ea1f56a8883165909499628cafd30b014ca4444678cdf7c` |
| `current/si-outline.md` | 168 | `b001f0ce68830736df98c5074eca984fcdfc583e3ac528201278667143b25370` |
| `exports/paper-outline-v06.md` | 206 | `cce2188307f8e1610d3f1387f3959c0e38bcfeeccd2e8e097353851c19bdcfa0` |
| `exports/paper-outline-v07.md` | 199 | `c84225bd61544bb392bd1ec95119f570b9d43f279f47d9884ba8a94770d7ca04` |

## 2. Complete reading coverage

本轮不是只读diff。六份变更current文档、变更来源目录及新作者反馈均全文读取；只对哈希完全相同且已完成全文阅读的旧材料复用阅读。

- **paper-outline.md：** 全文覆盖P1–P3、暂存锚点安排、M1–M5、Results四节全部16段、D1–D3、I1–I4及A1–A4。核对中心问题、观察/解释顺序、内部代号替换、全部新展示数字、反例与必要限制。
- **claim-evidence.md：** 全文C01–C14及结果/解释/未完成分工；核对摘要两项代表结果的所属模型和对照，概率相位、配对统计及漂移边界。
- **evidence-notes.md：** 全文覆盖本轮范围、结构调整、源状态、图源/统计/文献限制与剩余作者事项；Git授权与实际成功状态分开。
- **si-outline.md：** 全文S1–S7及图表/来源/引用对应。新增的材料ML/MGI、词嵌入/领域模型、提升树、结构表示及通用原子势背景五处承接均阅读，不把背景文献说成本地运行模型。SI保留原科学控制与不完整事项。
- **references.md：** 全文60条书目身份、段落用途及实际阅读层级。
- **reference-map.csv：** 60行全部11字段完整解析和逐条阅读，重新双向核对主稿/SI所有实际引用。
- **figure-outline.md、references.bib、pr5-si-assessment.md：** SHA与v006相同；复用已完成的全文阅读、60条BibTeX字段核对和PR5固定head的11文件/元数据/方法边界审查。Figure Outline按用户批准方案不迭代；其旧panel安排不作为v007验收条件。
- **exports/paper-outline-v06.md：** SHA与已完整读过的v006主稿完全相同，并通过只读Git取得基线commit的`current/paper-outline.md`blob逐字节核同；复用该精确文本的完整阅读。
- **exports/paper-outline-v07.md：** 与本轮已全文读取的current主稿逐字节相同，不是摘要或重写副本。

来源覆盖：

- 新`author-feedback-v007.json`全文读取，区分直接用户授权与截图讨论背景；明确本轮可commit/push、无PR，以及不迭代图纲。
- `references-20261117.json`顶层说明和60条记录所有字段重新全文读取，分R01–20、R21–40、R41–60输出，无截断。书目与支持内容未改，只有段落映射变化；不冒称60篇原文全文均已阅读。
- 其余46个source与v006同SHA，复用v004–v006已完成的全文阅读和限定证据核对：原15科研来源与索引、v002原始文献核对、会议指引、模型卡、PR5固定11文件/状态/脚本/紧凑提取、P0 source-map、PRX官方及三篇真实已发表Research Article的有界原始阅读记录、既有作者反馈。详细历史范围可追溯`reviews/paper-outline-v004.md`至`v006.md`。

## 3. Evidence, numbers and citations

### 3.1 Scientific data integrity and result bounds

所有冻结科研CSV、BibTeX、PR5评估和v006图纲身份未变；本轮没有改材料、预测或源数值。对本轮主稿新增具体数字，重新从固定摘要完整解析相关行：

- Decider实验金属性AUROC为0.961376…，约0.9614；同任务Roost0.956640…、LightGBM0.958135…；Glass相反排序的0.886500…、0.901179…、0.930580…均对应正确模型。
- MBJ的THIS-THAT/Qwen生成0.961500…/0.961565…，Spillage的0.829646…/0.813675…与主稿四舍五入一致。
- JevEmbed相对THIS-THAT的组成任务p50减少37.7606%和37.6385%，两项“约38%”对照明确；AUROC降低0.0098378和0.0267554，摘要同时保留精度代价。没有将Decider精度和JevEmbed速度合成一个全优系统。
- MBJ融合AtomNet的AUROC约0.9698、相对文本差和区间，以及Spillage融合ALIGNN的两参照差、融合CGTNet跨零区间，沿用已核配对源；新增写出的值与该源一致。
- MBJ文本p50为91.9860ms、融合AtomNet99.9327ms、独立AtomNet8.94497ms；主稿92.0/99.9/8.9ms及约8.6%增量与记录一致，没有据此声称严格同硬件加速榜。
- 六组NLL/Brier改善明确为校准后均值，两个Spillage融合的ECE反例保留；概率、校准与风险筛选分开，均值方向没有被改写成全部逐种子显著性。

先前完成的13个外部P0小型表及72行紧凑提取的来源审阅/算术核对可复用；本轮不重算原始预测、2000次bootstrap或新训练。没有访问集群、新文献检索或读取大型逐样本risk文件，也没有声称重新排除了全部原始数据问题。

### 3.2 Reference integrity

60条目录/CSV/MD使用真实段落ID，全部书目身份和原始支持界限保持一致。独立双向核对得到**111处实际引文、60个唯一文献**：CSV所有定位均落到包含对应R编号的主稿/SI引文行；主稿/SI所有真实引文也都能反向找到，未将全局目录范围误当科学引用。

引言减少模型名罗列后，R02/R03/R14/R16/R17/R21/R22/R29移入SI相关背景，R10/R30等亦按其实际支持分工。背景承接不暗示这些方法已跑本地基准。R23的特定低数据适配与R24的特定GNN比较没有外推成LLM普遍更强；R31/R32与模型卡支持接口动机，不承担材料速度/校准保证。嵌入骨干R33不替代JevEmbed适配权重证据。

## 4. Acceptance against approved Paper Outline plan

| Requirement | Finding |
|---|---|
| 中心问题为精度/效率/不确定性 | PASS。P1单一中心问题，P2/P3明确模型类别评估，融合与机制是补充对照 |
| Introduction四段、减少列名、加强接口动机 | PASS。I1少量代表解释输入差异；I2特定LLM能力/限制后引三维问题；I3由材料问题—候选标签对应直接语义决策，并承认普通分类头也可直接判别；I4概述本研究 |
| Results四节，观察先行 | PASS。各节先给实际结果、任务方向或测量范围，再给证据及必要解释；反例/统计限制仍在相应段落，没有把正文变成写作禁令清单 |
| Methods五节短、无图 | PASS。M1–M5无图片引用，模型/协议使用实义名称，模板/冻结/优化/时延与统计细节由SI承接 |
| 主稿移除内部代号 | PASS。主稿未出现D0/D7/D8/Phase2/Phase3/F1内部代号；证据索引和SI保留数据键有助溯源，不是主稿接口混淆 |
| Discussion三段高层、无图 | PASS。D1–D3为研究位置、共同取舍与结论范围，无图号，不重铺结果数字 |
| Abstract四条、1–2代表数字 | PASS。AUROC约0.9614归Decider，约38%p50减少归JevEmbed相对THIS-THAT；同时写低AUROC与校准后概率均值/校准例外 |
| Figure Outline不迭代 | PASS。字节/SHA保留v006，主稿/SI明确图号仅暂存；不要求当前定最终图数/panel或交出真实新图 |
| 精确v06/v07文件交付 | PASS。两份export分别与精确基线文本和本轮主稿逐字节一致 |

## 5. Scientific caveats and previous issues

- Glass反例、普通标签生成接近、Spillage融合CGTNet配对区间跨零、轻量精度代价、独立GNN记录更快和ECE两项例外均保留。
- 五折探索性选择、同测试材料上的训练种子、条件组bootstrap和未实施确认性多重校正仍明确；种子汇总、种子SD、测试组区间和概率集成的不同含义由Methods/SI支撑。
- MBJ种子17漂移和种子42独立诊断已进入Results解释，SI继续保留29条strict标签/30项机制、不同参照体系和组成扰动限制。
- R4-01继续闭环：保存脚本读取宽松表、现存plot CSV与严格数值一致、旧SVG/PNG生成链未核三者分开；没有借本轮文字改进反向确认旧图。
- 私有Git推送授权和公共数据存档/DOI/权重许可已分开，候选稿不预先声称推送成功。
- **新实质问题：无。** 没有需要新增实验、改变数值或重做图纲的阻塞项。

## 6. Remaining author work and stop

正式扩写时仍需按已有配置补足阈值、模型revision、样本/组数、参数更新及计时口径，保持均值、种子SD和条件区间各自含义；公共发布及许可按实际完成状态填写。图纲及实际绘图留待作者确认Paper Outline后单独推进。这些不是当前大纲交付的阻塞，不要求本批新增验证。

本批可在root完成处理决定及Git记录/授权推送后停止，给用户审阅；B不修改冻结成果、不commit/push、不建立PR，也不自行进入Figure Outline阶段。
