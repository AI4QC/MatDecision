# PR #5：正文与补充材料采纳评估

## 审查范围与判定

- PR：https://github.com/AI4QC/Matdicision/pull/5；2026-11-17 读取状态为 open，固定 head `3a0772125c7af92103749e55ea99d0e83ae9b687`，base `bdf73e14e0e5148c6396d961893a9aa1ee7d6d0f`。
- 已完整读取全部11个改动文件及PR正文；固定来源在 `sources/pr5-20261117/`，精确路径、字节数和SHA-256见该目录 `source-index.json`。
- 本轮只审查论文可复用内容，没有合并PR、修改项目代码、重跑bootstrap/测试/训练，也没有新取集群原始预测。以下“完成”指现存后处理产物或明确已有汇总，不等于本批重新验证模型。
- **采纳原则：** 以精度、效率和预测概率质量的系统评估为正文主线；把PR中有证据的信息对照、稳健性和诊断移入SI。未完成的几何归因方案不转写为科研结果，也不作为本轮新增训练清单。
- PR正文的“No results yet”描述的是该PR写作时未在其机器运行统计脚本；现存P0有216行、54项配对及曲线，不能把其旧状态继续套到已有后处理上。

## 全部改动文件的处置

| PR文件 | 采纳判断 | 去向及限制 |
|---|---|---|
| `paper/outline.md`，175行，内部标v7 | 部分重用，拒绝旧中心论点 | 纯模型、融合均值、不同协议和反例可用；“恢复材料特异几何”“不能用坐标”不作新主线 |
| `paper/si_outline.md`，112行 | 重构采纳 | 保留方法、统计、低数据量、完整指标、输入信息与30项机制；删除/另列新实验占位，不沿用旧完成状态 |
| `paper/figures/figure_outline.md`，80行 | 复用图表组织原则与部分面板 | 一图一问、配对差值、源数据字段和统计口径可用；图题、面板状态与主次重写 |
| `paper/novelty_check_2026-11-10.md`，66行 | 历史相关工作线索 | 可识别重复前作和合成任务来源；未实时复核的“他人未做”不作优先权证明 |
| `paper/availability.md`，39行 | 数据/代码清单结构可用 | 原始预测、输入、权重、代码和图源数据分开；DOI、公开位置、再分发许可仍须事实支持 |
| `scripts/analysis/paired_bootstrap.py`，446行 | 统计实现说明可用 | 配对、组重采样、同测试材料跨种子重采样和数值门槛可解释；无NLL/Brier区间、TOST或Holm实现 |
| `tests/test_paired_bootstrap.py`，170行 | 可引用为方法软件验证范围 | 7个测试函数覆盖ties/repeats、零差、已知差、组相关、标签解析、乱序端到端及精度门槛；本轮未重新执行 |
| `paper/README.md`，11行 | 历史写作组织信息 | 期刊政策/费用/期限需按PRX最新官方信息另核，不是科研证据或用户授权 |
| 根 `README.md`，122行 | 研究路线与接口背景 | 状态截止2026-10-30，不能替代现有Phase3/P0；其中旧研究计划不恢复为必做任务 |
| `LICENSE`，22行 | 记录PR head的许可文本 | MIT文本不是第三方权重/数据许可或公开发布已完成的证据 |
| `vendor/cgtnet/README.md`，7行 | 代码来源追踪线索 | 同时存在MIT和来源CC BY-NC记录；不在大纲阶段裁决再分发，不把旧“尚未接入”当当前实测状态 |

## 可纳入SI的内容与当前状态

P0根路径记为 `P0=/home/sshusers/ting-hiuyu/jev/artifacts/phase3-p0-20261110/p0/`；本轮固定主汇总在 `sources/`。PR定位以下均相对 `sources/pr5-20261117/head/`。

| SI主题 | PR位置 | 当前证据与精确字段 | 采纳方式、反例和边界 |
|---|---|---|---|
| 输入C0/C1/C2定义与模板 | `paper/outline.md:42–51`，`paper/si_outline.md:24` | PR明示C0含元素比例与原子数，C1另含晶格、体积、密度，C2加分数坐标；现有 `sources/phase3-information-summary.csv` 键 `dataset,family,contrast` | 可作输入表示说明；C1−C0是多个新增量的合并变化，不单独证明晶格的因果贡献。正式模板需对实际配置核准 |
| 完整信息对照及区间 | `paper/outline.md:53–59`，`paper/si_outline.md:41` | `sources/p0-information_interval_summary.csv` 的 `delta_auc,delta_auc_lo/hi,n,n_groups`；完整54对照见 `P0/paired_intervals.csv` | 现有探索性配对后处理已完成；保留Qwen分类头C2正向差值，不写“全部文本模型不能利用坐标”。匹配批次C1的ACC与主表可不同 |
| token预算与输入覆盖审计 | `paper/figures/figure_outline.md:20,28`，`paper/si_outline.md:44` | `P0/token_budget_summary.csv`，键 `dataset,family,view,partition`，列 `n,min_tokens,median_tokens,max_tokens,over_budget`；`P0/token_independent_crosscheck.json` | 已有120行汇总，443115条预算检查零超限；C0/C1/C2独立交叉核对265869条零不一致。新增视图长度审计不是该视图已完成训练；无截断也不证明模型理解坐标 |
| 训练与验证曲线 | `paper/outline.md:58`，`paper/si_outline.md:43` | `P0/training_curves.csv`，2416行；`run,task,seed,family,representation,mode,epoch,train_loss,val_loss,best_val_epoch` | 已有曲线可进入稳健性SI；只能描述观察到的优化过程，不能“排除一切未收敛解释”或保证最优收敛 |
| 低数据量 | `paper/outline.md:86`，`paper/si_outline.md:59` | `sources/phase3-lowdata-summary.csv`，键 `training_percent,dataset,model`，列 `train_n,test_n,raw_roc_auc_mean/sd,raw_accuracy_mean/sd`；`sources/p0-README.md:9`记测试ID一致 | 1%/10%结果已有，100%由主表；P0记录已核同一测试ID，不能继续标“仅同样test_n”。1%时融合AUROC在两任务都低于文本，不只展示10%优势 |
| 原始与校准概率、可靠性 | `paper/si_outline.md:60` | `P0/reliability_metrics.csv`，506行，列 `run,task,seed,phase,n,accuracy,ece15,nll,brier,tie_aware_aurc,risk80,risk80_actual_coverage`；`P0/reliability_plot_source.csv`，288行，`dataset,model,phase,bin,confidence,accuracy` | 已有后处理及图源，不再列为尚未计算；可靠性图按非空分箱的样本数加权汇总种子，不是概率集成。Spillage融合ECE并非全面降低，NLL/Brier不是纯校准指标 |
| 风险—覆盖 | `paper/outline.md:87`，`paper/si_outline.md:61` | `P0/risk_plot_source.csv`，1728行，`dataset,model,requested,coverage,risk`；完整指标来源 `P0/reliability_metrics.csv` | 现有源表可作SI与正文代表性图，具体排序仍以该表实际选值为准；覆盖率实现值与请求值区分，不把类别概率解释为前瞻风险保证 |
| 历史协议下的家族与融合比较 | `paper/outline.md:74`，`paper/si_outline.md:69,75–77` | `sources/phase2-performance.csv`，键 `task=jarvis_mbj/jarvis_spillage,model=D0/D7/D8/F1-D0/F1-D7/F1-D8/F2-D0`，列 `raw_roc_auc_mean/sd,raw_accuracy_mean/sd,*latency*` | 可纳SI，明确它是不同协议/划分的重复；F2可较差。组成任务本轮是正文核心，不应把Glass负面结果藏到SI；第一阶段锚点未在固定科学来源纳入，不自动扩充 |
| 合成任务三点比较 | `paper/outline.md:57`，`paper/si_outline.md:42,89` | `sources/phase3-synthetic-summary.csv`，键 `dataset=alpha_0/alpha_0p5/alpha_1,model`，列 `raw_roc_auc_mean/sd,raw_accuracy_mean/sd,cal_nll_mean` | 只有三个alpha点的正式摘要；以离散点呈现，不画成已有密集alpha扫描。C0近随机而图很强是合成能力边界，不能替代真实材料因果论证 |
| 30项推理时机制干预 | `paper/outline.md:72–73`，`paper/si_outline.md:51,90` | `sources/phase3-mechanism-results.csv`，键 `name`，列 `protocol,samples,accuracy,reference_accuracy,accuracy_difference,shared_summary_path,shared_predictions_path`；`P0/paired_intervals.csv` 键 `family=mechanism_vs_reference/mechanism_mismatched_vs_zero` | 正式旧干预在CGTNet融合上，不能宣传三骨干正式反事实实验全部完成。29条strict标签、1条独立配对诊断；MBJ seed17漂移仍单独说明。扰动可能改变组成，下降不能唯一归因为几何 |
| 概率变化/分支依赖描述 | `paper/si_outline.md:52` | `P0/paired_intervals.csv` 的 `mean_tv,delta_auc,mechanism_protocol,reference_matches_saved_run,contains_independent_diagnostic` | mean TV为两概率向量差异的描述；无平均TV区间，不把它当因果重要性或真实几何贡献。正均值/干预下降并非全部种子成立 |
| 同组成、同原子数的相反标签结构对 | `paper/outline.md:71`，`paper/si_outline.md:53` | `P0/same_atom_pair_summary.csv`，190行，`run,task,seed,n_pairs,n_groups_with_opposite_labels,mean_pair_ranking,both_correct_rate,unit`；本批紧凑主表提取 `sources/pr5-20261117/p0-extracts/main-strict-same-atom-pairs.csv`，18行 | 已有有限子集的配对排名后处理；结构对可共享材料，不按对数作为独立n。保存R脚本读取普通同组成对表，但现存 `pair_ranking_plot_source.csv` 的18行rank/sd/pairs与严格提取一致；实际生成链及旧SVG/PNG定义未核，新图仍用已核严格源。部分融合并不优于文本；不是已控制晶格的几何因果试验 |
| 严格同组成供体覆盖率 | `paper/si_outline.md:27,91` | `P0/same_composition_coverage.csv`，`task,partition,n,any_donor,same_atom_donor,same_atom_coverage`；`sources/p0-README.md:17` | 已有MBJ951/3639=26.13%、Spillage361/2287=15.78%覆盖说明；后续所有比较必须同覆盖子集。覆盖率分析完成不等于同组成错配图模型训练/正式评测完成 |
| 数据与数值审计 | `paper/si_outline.md:23,29,85,93` | `P0/COMPLETE.json`，253运行和输入CSV哈希；`P0/p0_coverage.csv` 的 `accuracy_gate,n_predictions,n_groups`；旧漂移限制 `sources/phase3-report-readme.md:11,22` | 可纳可复核性SI；精度门槛通过不证明AUROC、校准、样本独立性等所有事项。行与划分哈希相同的替代副本不能称字节完全一致 |

## 主文可复用、且不应降格隐藏的内容

- **预测表现：** `paper/outline.md:62,74,102`提供融合家族、历史重复和组成反例线索；正文改用固定主表六组均值与P0条件区间，不采用“融合增益等于几何贡献”的解释。
- **完整普通LLM对照：** `paper/outline.md:54–55,86`强调分类头与标签生成分开，且存在C2正向差值；最新MBJ普通标签生成与THIS-THAT相近，不能挑出分类头较弱结果代表全部LLM。
- **效率：** `paper/outline.md:87`与旧SI S3d的结果不再边缘化；独立GNN通常记录更快，轻量D8有精度代价。CGTNet的4090/4090D混合硬件必须显式分开。
- **概率质量：** 原PR把ECE和成本放短附节；新正文须比较校准后NLL/Brier及ECE，展示概率可靠性及筛选的独立问题，保留Spillage＋CGTNet/＋AtomNet的ECE反例。
- **图表职责：** `paper/figures/figure_outline.md:3,47,58,71–79`的一图一问、相同覆盖子集、匹配运行、源数据和图注n/统计口径可采用；不能把其旧机制结论题目直接搬入新正文。

## 不适用或仍未完成的内容

| 旧主张/计划 | PR定位 | 判定与替代 |
|---|---|---|
| 融合恢复材料特异原子几何，是融合增益的来源 | `paper/outline.md:9–15,27,61–83` | 拒绝作为既定结果。现有正式数据支持预测增量；严格容量/供体/重训等替代解释尚未排除 |
| 原子坐标未被利用，或C2与C1等效 | `paper/outline.md:53–59,158` | 拒绝绝对结论。Qwen分类头有正差值，不显著不是等效，等效界限未事前锁定。可写已测输入扩展的性能差异 |
| AUROC分成组成、晶格、几何三个相加信息量 | `paper/figures/figure_outline.md:49–58` | 不采用堆叠“信息贡献”量图。AUROC差不是可加信息量；交互和训练差异未分离，C1增加多种量，匹配批次亦不同。改普通配对差值图并限于表示变化 |
| D0＋ALIGNN同组成错配/去几何/重训/容量头/概率集成已证几何来源 | `paper/outline.md:63–70`，旧图3b | 未提供正式结果。现有准备和小规模smoke不等于全数据科学对照；如未来要做，另行授权，本轮不必扩训练 |
| GNN＋Magpie与D0融合完成并证明语言额外信息 | `paper/outline.md:76–78`，旧图4b | 未提供正式结果；且融合对图增益更大不单独证明语言“判别信息更多” |
| C3/随机坐标已完成预测、完整alpha扫描、多独立划分确认 | `paper/outline.md:47–49,107,153–155`，SI S1b/S4a | 输入导出、审计或配置准备不等于训练完成；固定来源没有正式完整结果，不写进已完成图或摘要 |
| H1–H3已预注册并完成TOST/Holm | `paper/outline.md:115–122`，SI TableS8 | PR只是提案；现有followup的历史状态仍称等效界限未登记、confirmatory=false。后验补登记不能追溯成已有结果的预注册 |
| 同硬件时延重测与多划分低数据重复已完成 | `paper/outline.md:156`，SI S3d/S4a | 未见本轮固定正式结果；使用已有记录并说明异质性，勿用工程smoke速度替代预测benchmark |
| 所查论文均无错配图，因此本文具有几何因果新颖性 | `paper/novelty_check_2026-11-10.md:52–59` | 旧检索含未核期刊版/预印本差异，未命中不等于不存在；对照仍未完成时更不能以机制新颖性代替结果 |
| 数据已公开且所有图均有源数据；派生权重可按MIT全部再分发 | `paper/availability.md:16–31` | 有明确AUTHOR_INPUT_NEEDED，不能直接粘贴为事实；私有共享路径不替代公共DOI，根许可不覆盖第三方权益 |
| 期刊政策、免APC期限、作者/截止日等旧安排 | `paper/README.md:5,11` | 必须按本轮PRX官方来源核对，且示例日期/期刊适配不是硬科研要求或用户授权 |

## 统计实现的可复用部分与实际边界

- `paired_bootstrap.py:52–57,374–378`按样本ID对齐并核对标签，避免文件顺序差异造成虚假配对。
- `:109–115`给出含ties/repeats的加权AUROC；`:164–177`以组为单位重采样并取2.5/97.5百分位；`:180–228`让多个种子共享同一组重采样，pooled是各种子统计量的平均，不是概率集成。
- `:317–327,380–391`从一份参考run的rows.jsonl读取组；方法写作要明确使用实际划分组，不把种子数当独立样本量。
- `:336–358`仅对记录的accuracy设门槛；机制预测可核SHA-256。`:393–399`比较的是参考accuracy是否相等，不是全部预测/概率逐项相等；该标记不能消除独立漂移审计的警告。
- `:150–161`只算accuracy、AUROC和真实类概率差，另有mean TV；没有NLL/Brier/ECE差值区间，没有TOST、等效界限拟合或Holm实现。
- `:118–129,193–207`的exact McNemar按样本对计算，未调整组成组内相关，仅作补充描述；不能用其p值代替组级推断。
- 原PR测试文件有7个 `test_` 函数；PR正文开头“6 tests”是旧摘要，末段“7 passed”与当前函数数一致。此处只核静态覆盖，不声称本轮测试通过。
- 现有P0还在原始CSV上增加 `analysis_status,mcnemar_scope,contains_independent_diagnostic,all_reference_accuracy_matches_saved` 标记；不能仅凭PR脚本源头就声称它与P0执行代码逐字相同。

## 建议SI结构与本轮范围

- S1 任务、划分、输入模板、模型和训练配置：服务正文方法可复核性；旧 NoteS1–S4可重组，未核方法事实保持主题。
- S2 完整性能与配对统计：服务正文精度；54项已有对照分组，种子变异与条件区间明确区分。
- S3 效率和预测概率评价：服务正文效率/不确定性；原始/校准评分、可靠性和风险—覆盖完整源数据。
- S4 低数据量与历史协议：服务适用条件；保留1%失败方向、F2较弱及旧结构测试集不同等反例。
- S5 输入信息、token和学习曲线：服务表示依赖分析；配对差值不包装成几何因果信息分解。
- S6 合成与30项干预、同组成结构对：服务解释边界；分开真实材料、合成任务、基线漂移和独立配对诊断。
- S7 数据/代码定位与许可：保存预测、输入、统计代码、图源数据和版本索引；公开存档仍需实际完成后再填写事实。

**完成与未完成的时间边界：** `sources/pr5-20261117/p0-artifact-status.json`记录现存P0文件和小型完成标记；followup的 `as_of=2026-11-10`、`production_submissions=0` 只是历史准备状态，不据此宣称2026-11-17实时集群队列状态。本批没有新作业，也不把33项小规模smoke作为正式机制科研证据。

**真实图源与紧凑提取：** `sources/p0-source-map-20261117.json`记录13个现存P0表的绝对路径、SHA-256、字段、覆盖和已存在图。`sources/pr5-20261117/p0-extracts/`仅保存主表run_names严格筛选后的36行原始/校准概率均值与种子SD、18行校准风险80%提取、18行严格同原子数结构对汇总。可靠性图为分箱样本数加权汇总，风险曲线是各运行先取达到请求覆盖率的首个完整置信度组、再平均种子的风险/实际覆盖率；均不等于种子概率集成。未复制大型逐样本数据，也没有新运行模型。

**文献复用边界：** MatText与《Less can be more》是同一arXiv谱系的不同题名，不能为凑参考文献数重复计为两篇独立研究；旧检索中MatterChat和LLM-Prop的预印本细节不能覆盖本批已核出版摘要。约60篇参考文献按实际支持分工选择，不把数量写成图表或结论可信度的替代。
