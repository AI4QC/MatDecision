# Paper Outline v001：独立完整审阅

## 版本与范围

- Version：`paper-outline-v001`；阶段：Paper Outline。
- 冻结清单：`manifests/paper-outline-v001.json`；来源基线：main `dd980b401cc118c2735a9c34d07ebfbae8d007aa`。
- 成果尚未由主代理提交；本审阅绑定以下内容 SHA-256，不以随后可能发生的修改替代。

| 成果 | SHA-256 |
|---|---|
| current/paper-outline.md | dd0a6cfa90dd73d8bdfdc68e8ef8dd38b4a2a9f5936bfb5a9b9c1bea3ac4dd55 |
| current/claim-evidence.md | 2454471e8356a1c87f900ae9ac16eaa6eaef7a15e38d889c14f8523812639dfe |
| current/evidence-notes.md | 11972bc22b5869684538e23c519b9c44368595e19be3bfeacdc5fd2d38fda9d5 |

三个成果的字节数与哈希、全部16个 source_files（15项来源及source-index.json）的字节数与哈希均与冻结清单匹配。先完整读取所有纳入成果和支持材料，之后一次性交付本报告。

## 阅读覆盖

| 纳入成果或证据 | 完整阅读范围 | 状态 |
|---|---|---|
| paper-outline.md | 全225行：定位、摘要6槽位、I1–I5、R1–R4全部段落、D1–D4、M1–M9、正文/SI映射和待决事项 | COMPLETE / PASS |
| claim-evidence.md | 全28行：状态定义、C01–C14全部字段、结论强度规则 | COMPLETE / PASS |
| evidence-notes.md | 全79行：范围、15项来源表、统计口径、派生数字、反例/冲突、数据定位及阶段边界 | COMPLETE / PASS |
| sources/writing-plan.md | 全270行，含完整贡献、结果、方法口径、摘要和参考文献线索 | COMPLETE |
| sources/novelty-search-record.md | 全文：有范围的首次、检索方法、相邻前作和历史核验边界 | COMPLETE |
| sources/phase3-report-readme.md | 全文：汇总协议、速度硬件、机制漂移及诊断、共享路径和历史输入副本限制 | COMPLETE |
| sources/p0-README.md | 全文：253运行、54配对、组bootstrap、曲线、输入核验记录和统计限制 | COMPLETE |
| published-three-objective-summary.csv | 全28数据行、16列完整解析，完整读取科学指标与来源键 | COMPLETE |
| published-fusion-joint-gains.csv | 全6数据行、32列完整解析和读取，独立交叉核对主表 | COMPLETE |
| phase2-performance.csv | 全22数据行、54列完整解析；科学均值、全部SD和重复数投影分块读取 | COMPLETE |
| phase3-main-model-summary.csv | 全18数据行、24列完整解析；全部均值/SD、硬件、划分和运行名读取 | COMPLETE |
| phase3-information-summary.csv | 全18数据行、8列完整解析和读取 | COMPLETE |
| phase3-lowdata-summary.csv | 全20数据行、25列完整解析；全部科学均值/SD、硬件、划分和运行名读取 | COMPLETE |
| phase3-synthetic-summary.csv | 全18数据行、24列完整解析；全部科学均值/SD、硬件、划分和运行名读取 | COMPLETE |
| phase3-mechanism-summary.csv | 全10数据行、6列完整解析和读取 | COMPLETE |
| phase3-mechanism-results.csv | 全30数据行、14列完整解析；全部结果/协议及路径与记录哈希投影读取，截断部分另行补读 | COMPLETE |
| p0-fusion_interval_summary.csv | 全15数据行、30列完整解析和读取，重点核对全部12项真实任务对照 | COMPLETE |
| p0-information_interval_summary.csv | 全18数据行、29列完整解析和读取 | COMPLETE |
| sources/source-index.json | 全部15条来源URL/路径、字节数、哈希及快照范围读取 | COMPLETE |

CSV行数指数据行。较长输出发生截断时使用更紧凑投影与分块重新读取，没有将截断内容计为完整阅读。所有科学/协议字段均在本阶段所需范围内覆盖。

本次完整审阅不包括来源URL所链接但未列入冻结清单的原论文、原始训练/推理记录、完整216行配对表、图源表或集群实时路径；也不是逐样本重算、重新实施bootstrap或实时文献检索。这些边界已在三个成果内明示。

## 总判定

**PASS。** 在Paper Outline阶段、上述固定汇总证据与审阅范围内，未发现需要修改的实质问题。此判定不代表稿件已完成、全部方法事实已证实、原始数据审计通过，或负责人已批准研究主张。

## PASS范围与依据

1. **贡献主次与结构：PASS。** 主线为通用语义决策模型材料分类的精度、效率与概率质量，纯决策→融合→开销→概率评价的顺序与教师收敛要求一致。C0/C1/C2、低数据量、合成任务及30项机制诊断明确进入有科学职责的SI，不再扩展训练。
2. **段落级论证：PASS。** 引言、四个Results小节和讨论均说明问题、论点、证据或待核项、衔接与结论边界；Methods以可填写事实清单组织。图表只分配论证职责，没有把尚未进入的Figure/Super Outline或制图任务冒充完成。
3. **精度与统计：PASS。** 既报告D7金属性的均值优势，也保留Glass传统基线更强和MBJ普通LLM标签生成略高的反例。六行融合表与18个主模型配置的AUROC、ACC、NLL、Brier、ECE逐项交叉相符；六组均值的AUROC/ACC方向为正、NLL/Brier方向为负，未重复未经本批逐种子核验的“18/18”。12项真实任务AUROC区间中11条下界为正、Spillage＋CGTNet对文本区间跨零，与大纲一致；未将ACC区间或均值方向混称全称显著。固定划分/种子条件、组重采样、未作确认性多重校正、Phase2探索性选择和SD非总体CI均有标明。
4. **效率：PASS。** 轻量模型的记录时延降低与AUROC代价并列；GPU·h明确为单次运行均值。融合AtomNet代表例与独立GNN更快同时呈现。CGTNet seed17的RTX4090与其他4090D差异保留；未声称严格同硬件总榜、端到端部署加速，亦未与MatterChat跨条件计算倍数。待核测量边界未作为已核事实。
5. **概率评价：PASS。** 六组校准NLL/Brier的均值收益与ECE反例分开。Claim表/证据说明同时保留Spillage＋CGTNet和＋AtomNet的ECE反例，大纲使用一个具体例子足以避免全面校准改善的错误叙述。原始评分、可靠性和风险—覆盖的现存产物待核，未编造其排序；未将单次类别概率称为认知不确定性分解、OOD或风险保证。
6. **补充分析与证据等级：PASS。** 1%融合AUROC更低、合成设置融合ACC可低于图、匹配批次输入对照基线与主表不一致、29条strict标签与1条独立配对诊断、MBJ seed17漂移等均保留，不以协议名称消除反例。未从消融推出几何因果机制或等效结论。
7. **来源与填写边界：PASS。** 历史新颖性记录未伪称实时穷尽检索；标签、权重、许可证、模型实现、计时和公开存储等明示待核。私有集群路径作为来源定位，不冒充公共存储或本批在线验证。当前标题和中心论证明确为候选、留负责人审阅。

## 实质问题

**无。** 无需为本批版本数制造修改；本阶段明确占位的论文补写事项不构成Paper Outline失败。

## 仍待作者补写或核对的事项

这些事项已被当前成果正确标记，不属于本版需修正的问题：有限首次的最终选择与投稿前刷新检索；现存方法/数据版本和计时边界；Phase3原始概率评分及曲线；最终标题与目标读者；公开数据/代码安排。可通过查已有记录、缩小结论或删除结论处理，不要求新增训练。

## 先前问题状态

首版，无上一版review问题。审阅期间没有发送局部修改要求，也没有改动构建成果或运行训练。建议主代理记录采纳本版并提交，提前结束本批等待用户审阅；两个代理之间达成一致不替代负责人确认。
