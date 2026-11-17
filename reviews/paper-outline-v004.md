# Independent review — paper-outline-v004

- Reviewer: B（独立审阅；未参与主稿编辑）。
- Date: 2026-11-17。
- Stage: Paper Outline，逐段 bullet、图表蓝图、引用与 SI 规划；不要求本轮生成真实图片或论文正文。
- Baseline: `d43c0c421c6975f99fd116dfd97e74b3987e8dba`。
- Frozen manifest: `manifests/paper-outline-v004.json`，SHA-256 `e6cecb721e76dab8116cd7bc849f42491a0fe4f7a431313fb5bc7336ceae578f`。
- Overall verdict: **REVISE**。有一项局部图源谱系事实需修正；未发现需要改变论文三维主线、主结果数值或已指定新图数据源的科学阻塞。修正不需要新训练、新统计试验或实际作图。

## 1. Frozen artifact identity and complete coverage

以下九文件均完整阅读；末次重新核对全部九成果及四十六来源的字节数/SHA-256，55/55 与 manifest 相符。大文件分块读；截断输出不计覆盖，已补读。未以 root 的检查代替独立阅读。

| File | Lines | SHA-256 |
|---|---:|---|
| `current/claim-evidence.md` | 103 | `9d857e3f520d7710f694d491249a0700da2a1bc0189e0d4a342245a93376c335` |
| `current/evidence-notes.md` | 52 | `324de29da229dd8ddc55e64b32d9fa8183f3b8be4f1df6f18fedf0ce816a8c71` |
| `current/figure-outline.md` | 94 | `6ccc59b52da5424f7d23d4955e71ab6d984c939930cae8d28d83c8c894cd035e` |
| `current/paper-outline.md` | 245 | `51b35e5095df6851aaf4bc7f29ff92bfbd3bf2726dcc06afaf84619f359abca0` |
| `current/pr5-si-assessment.md` | 97 | `ed1d7b97b925abcb96b6ec889d6dc4da996c38caf27da27d393f109ebcc8ee3f` |
| `current/reference-map.csv` | 61 | `1ab209b9fdf11113554ca40e8f84652ee4dc9556a4aad627d2a443aacd9e5680` |
| `current/references.bib` | 639 | `a05253facc458a056dc4ccd0be5a942327705d183512134463be05eb9edadd00` |
| `current/references.md` | 367 | `ab69f8dbbca1f31a71b4d2921e45857851518091146cd51cd78a3fb8874e33ed` |
| `current/si-outline.md` | 163 | `b1ff3fe21c2de55309833f2f7dd7683eb0daa480889a931056f7b53e2d4531f2` |

- `paper-outline.md`：P1–P3、图表分工、M1–M8、R1-P1–R4-P4、D1–D4、I1–I6、A1–A5全部覆盖。保持 bullet 写作框架；精度、效率、概率质量是主线，机制为次要补充。
- `figure-outline.md`：全局约定、F1a–d/F2a–c/F3a–c/F4a–c/F5a–d、表1、FS1–FS6d、TS7及未完成项目均覆盖；字段、筛选键、统计单位、误差定义、raw/cal 与图源状态已逐项对照。
- `si-outline.md`：S1–S7全部段落、图表/来源/引用对应覆盖；PR5采纳与不采纳范围覆盖。
- `claim-evidence.md`：C01–C14全部读完；证据身份、数值、反例、等级和限制核对。
- `evidence-notes.md`：五部分全部覆盖，包括阶段汇总、速度硬件、概率聚合、机制漂移和文献边界。
- `pr5-si-assessment.md`：固定 PR、逐文件判断、可采纳 SI、缺证据/不采纳主张、现有 P0 和图源状态完整覆盖。
- `references.md`、`reference-map.csv`、`references.bib`：R01–R60全部条目/字段读完。程序独立比对60个BibTeX键、标题、年份、DOI、卷页和完整作者顺序，与原始阅读目录一致；CSV60行及131个主稿/SI定位均对应冻结文件有效行号，逐段引用用途已读。

## 2. Supporting-source reading and checks

### 2.1 Earlier unchanged sources

复用 v001–v003已完成的完整阅读，并重新核验本版哈希：`source-index.json`及其15项来源（写作计划、新颖性检索记录、两张三维/融合摘要、Phase2完整性能、Phase3主模型/信息/低数据量/合成/机制摘要与逐项机制表、报告说明、P0说明和两张配对汇总）；`literature-verification-v002.json`；`meeting-guidance-v003.json`。CSV均完整解析，长路径/来源字段不以截断文本替代；讨论限定在已有摘要所能支持范围。会议材料只作为写作顺序参考，不视为新计算、群聊、Overleaf 或期刊硬门槛授权。

### 2.2 New references and model provenance

- `references-20261117.json`全部60条逐字段读完：原始元数据、作者顺序、原始来源网址、中文转述、真实阅读层级、支持论述、使用等级及例外说明；并与三种引用产物交叉比对。60篇是用户请求，并非APS要求，也未宣称60篇均全文精读。
- R01–R14材料预测/数据/组成与树；R15–R22图表示；R23–R30材料语言与融合；R31–R40决策、嵌入及训练背景；R41–R51校准、评分、选择性与不确定性边界；R52–R60配对统计、泄漏、泛化均完整覆盖。
- 检查了容易混淆的边界：晶体AtomNet不是同名药物模型；MatterChat不粗称传统GNN编码器；Qwen3背景不代替Qwen3.5实际权重；MatText与其NCS版本不重复计篇；BH/DeLong/共形/集成/贝叶斯近似不冒充已执行方法。R42只读可获得的原始开头与定义，Brier公式由R43相应节补充，而非声称完整读过裁切公式。
- `model-card-provenance-20261117.json`全文读完；模型卡证据不等于确认全部历史run实际revision。
- 审阅补充原始只读核对：作者代码 [LLM-Prop/llmprop_train.py](https://github.com/vertaix/LLM-Prop/blob/main/llmprop_train.py) 明示 `T5EncoderModel.from_pretrained` 与 `T5Predictor`，支持I3的编码器概述；只核此结构片段，不由此推断本项目采用其训练实现。该补充网页不属于55项冻结文件，不替换冻结来源。

### 2.3 PRX Intelligence style sources

完整覆盖 `sources/prx-style-20261117/`六文件：官方scope/作者指南、样例metadata、三篇原始选段、文风观察。此前由本审阅者亲自读取官方说明及三篇真实已发表Research Article的Introduction/Results/Discussion、主图图注和所标附录；本版哈希相同：

- *General Learning of the Electric Response of Inorganic Materials*，PRX Intelligence 1,013006 (2026)，DOI10.1103/b116-xy8k；读引言、Results/Discussion及12张图注，未读其独立SI全文。
- *Probabilistic Denoising for Reliable Signal Extraction in Spectroscopy*，1,023005 (2026)，DOI10.1103/yh1d-64cc；读引言、Results/Discussion及五张图注，未读独立SI全文。
- *Machine-Learned Particle Flow as a Foundation Model for Collider Physics*，1,023012 (2026)，DOI10.1103/v5n3-d3tn；读引言、Results/Discussion、所列Appendices A/B及全部14图图注，未声称完整读全部方法/参考文献。

官方要求、样例观察与给本文的建议已分开；没有把其他PRX期刊或2025文章当该刊样例，不承诺投稿适合性、首次性或必然达到编辑标准，不把样例图数写成固定模板。

### 2.4 PR5 pinned eleven files

固定head `3a0772125c7af92103749e55ea99d0e83ae9b687`下以下11文件均全文独立读完：`LICENSE`、`README.md`、`paper/README.md`、`paper/availability.md`、`paper/figures/figure_outline.md`、`paper/novelty_check_2026-11-10.md`、`paper/outline.md`、`paper/si_outline.md`、`scripts/analysis/paired_bootstrap.py`、`tests/test_paired_bootstrap.py`、`vendor/cgtnet/README.md`。另外完整解析固定PR metadata、changed-files清单和源索引；11个head文件git blob SHA均与API对应。changed-files里的patch为这些已全文读取文件的重复载体，未把patch当作额外实验结果。

执行状态索引、P0绘图R脚本及三张紧凑提取完整读取。原PR正文明确没有实际结果；本稿已用现存P0区别历史计划与已运行后处理。脚本/七测试函数经静态审阅，但未运行测试或重算2000次bootstrap。许可文本只覆盖其陈述范围，不将根MIT扩展到全部数据、第三方权重或派生材料。

### 2.5 External P0 tables and arithmetic checks

`p0-source-map-20261117.json`全部记录读完；以下13个精确外部源文件均核对字节数、SHA-256、列名和完整CSV行解析：

| Source | Rows | Check scope |
|---|---:|---|
| paired_intervals.csv |216|54对照的所有科学列/状态解析，54 pooled行全文投影、每种子参照标记；全部非空数值有限|
| fusion_interval_summary.csv |15|全部配置、差值、上下界与阶段|
| information_interval_summary.csv |18|三家族两任务三差值与区间|
| reliability_metrics.csv |506|全表字段/数值域，精确54主run×raw/cal=108行用于独立汇总|
| reliability_plot_source.csv |288|36个任务—模型—相位组，非空bin、置信度/正确率与范围|
| risk_plot_source.csv |1728|18个任务—模型组，每组96请求覆盖值、实际覆盖、risk域与80%摘要|
| training_curves.csv |2416|253个run全轨迹，epoch唯一、训练/验证损失非空有限、best epoch及coverage一致；按任务/家族/表示/mode完整分组|
| p0_coverage.csv |253|全run与history覆盖一致，253准确率gate真；不解释为充分收敛|
| token_budget_summary.csv |120|全部行/字段读完，四分区/五视图/三家族/两任务；0超预算不代表完成新视图训练|
| opposite_label_pair_summary.csv |253|全行unit/有效值/无对时空值；宽松270/182对与严格对不同|
| same_atom_pair_summary.csv |190|全行unit/有效值，主54run用于严格提取复算|
| pair_ranking_plot_source.csv |18|全部rank/sd/pairs与两类配对源比较，发现下述唯一问题|
| same_composition_coverage.csv |8|全字段/分区读完，测试严格覆盖951/3639与361/2287|

独立复算三张紧凑提取：36行主概率均值和样本SD、18行严格结构对均值/SD/对数/组数、18行80%风险与实际覆盖，全部与精确`run_names`及外部源相符。主图代表曲线选择来源于预定精度比较；R脚本证实可靠性按bin样本数加权、cal风险逐run取首个达到请求coverage的完整块再平均，不是概率集成。未重新读取92MB逐样本risk源、访问集群、重算原始预测或重新训练；这些均不在本版outline审核任务内。

## 3. PASS scope

- 贡献排序及任务边界：四分类任务，Phase2探索性模型选择、Phase3同测试集三种子，不声称全部材料AI首次或确认性领先。
- 数值主线：六组融合平均AUROC与NLL/Brier方向；MBJ＋AtomNet、Spillage＋ALIGNN代表效应和Spillage＋CGTNet跨零反例均有源；没有从均值声称每个种子胜出。
- 效率：D8更低记录时延伴随AUROC损失；融合额外开销、独立图可更快；4090/4090D混合在正文标明，未虚构严格同硬件Pareto或跨文献加速。
- 概率：两项Spillage ECE反例均保留；proper评分、校准、筛选排序和不确定性保证分开；没有把三种子视为已执行ensemble。
- 图表执行范围：F1–F5和FS1–FS6d指定的实际字段与选择可用；raw风险待整理、阈值/计时待取已有记录等均为明确任务槽位。新图尚未导出不影响Paper Outline完成判定。
- SI机制：30项干预、29个strict标签与独立诊断、漂移、干预自身参照和保存F1参照区别清楚；不据此唯一归因几何，不扩成新实验清单。
- 60条引用在其实际阅读层级内支撑相应背景/方法说明，没有将相关方法背景当本稿已做工作。

## 4. Substantive issue

### R4-01 — P2: frozen historical pair plot is numerically strict; provenance wording states it is loose

**Locations:** `current/claim-evidence.md:96`；`current/evidence-notes.md:32`；关联 `current/figure-outline.md:86`、`current/si-outline.md:136`、`current/pr5-si-assessment.md:44`；`sources/p0-source-map-20261117.json:590`。

**Problem:** 保存的R脚本第31–32行确实读取`opposite_label_pair_summary.csv`，但这只能证明该版本脚本的生成逻辑，不能证明现存冻结CSV的实际谱系。当前`pair_ranking_plot_source.csv`的18行在`rank/sd/pairs`三字段上与严格`same_atom_pair_summary.csv`按同一主run汇总的结果全部一致（绝对容差1e-12），而非宽松表。稿中两处直接断言“旧plot来自宽松配对”，越过了已核证据；source-map也把脚本行为直接写成现存文件事实。

**Evidence:** MBJ THIS-THAT：冻结plot为rank0.657657657657658、SD0.0372133145086899、pairs74，与新严格提取一致；宽松表三run汇总为rank0.7648148148148148、SD0.011564811108145202、pairs270。Spillage THIS-THAT：冻结plot为rank0.651515151515152、SD0.0200435705383681、pairs66；宽松表为rank0.5924908424908425、SD0.015861271131583133、pairs182。其余16配置同样表现为严格表匹配。冻结plot SHA为`94601961e6d13fdf90afd9c1056f45086e9aff2dc6e466b5956f8cf4aab161f4`。

**Impact:** 不改变本稿新严格紧凑表的数字、FS6c指定图源或三维主线；但会错误描述已有科研产物、令读者误认曾使用错误定义。是局部来源事实修正，不是需要新科学实验的阻塞。

**Suggested correction:** 改为“保存R脚本的宽松表读取逻辑与现存plot CSV不一致；现存CSV三字段与严格提取数值一致，实际生成链仍未核定。新图继续显式使用已核严格源与unit”。不要反向断言旧SVG/PNG一定严格，因为本轮未核其内容/生成链；也不必重绘它们。同步修改上述关联用语和source-map即可。

## 5. Remaining author items — not new-experiment blockers

- 从已有配置补齐具体标签阈值、类比例、权重/revision、参数更新和计时范围；避免正式Methods由参考文献反推实现。
- 后续按蓝图实际导出图、独立图源表和Caption；raw全风险曲线从既有源按相同规则提取，不能改cal标签。
- 公共数据/代码DOI、第三方及派生权重许可按真实发布状态补充；私有共享路径不是公共存档。
- 若将“首次”保留到正式稿，需届时更新检索；现稿已采用范围受限的评估定位，当前无需新增检索或训练来完成大纲。

## 6. Previous feedback status

- v001–v003无悬而未决的科学阻塞；用户关于删引言正文、全篇bullet、按写作顺序安排、机制次要化的要求继续满足。
- 本轮新增要求：PRX Intelligence真实样例/官方界限、逐段丰富、五主图与SI施工职责、约60引用、PR5有用组织并入SI均已覆盖。
- 本次仅R4-01须修正后再冻结复审。除此不要求追加正文、图、训练或确认性试验，不为凑审阅意见另列措辞偏好。
