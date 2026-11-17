# Figure Outline

## 全文图表约定

- 主线：材料分类中的模型选择；五张主图依次承担接口、纯模型、融合增量、精度—开销、概率质量与筛选。
- 下列均为施工蓝图：没有新作图或新增训练。状态“已有源表/待重绘”不表示新图已导出。
- `S=`本成果目录的`sources/`；`P0=/home/sshusers/ting-hiuyu/jev/artifacts/phase3-p0-20261110/p0/`；`X=S/pr5-20261117/p0-extracts/`。
- 数据定位、SHA-256、字段和覆盖由`S/p0-source-map-20261117.json`固定；P0统计是现有后处理，不是PR5文档本身产生的科研结果。
- 颜色表示模型家族：决策模型蓝、普通LLM紫、独立GNN橙、融合绿、传统基线灰；骨干/读出通过固定点型与文字区分，同一配置跨图不换含义。
- 数据集按Expt-is-metal、Glass、MBJ、Spillage固定顺序；不以图间颜色变换暗示不同证据等级。
- AUROC/ACC用未校准概率对应指标；NLL/Brier/ECE明确raw或calibrated。AUROC差保持0–1单位，ACC差用百分点并注明换算。
- 种子SD与组bootstrap区间分开标识；不绘制未经计算的置信区间或显著性星号。三种子不能当三份独立测试集。
- 图注注明n的单位、任务/划分、种子、指标、误差定义、校准状态和必要限制；主要限制不能只藏SI。
- 目标为双栏可读的矢量图；布局优先科学比较，字体和尺寸在正式导出时按APS当期指南核对。沿用R/ggplot2路线可复用已有汇总逻辑，不执行作图。
- 每panel保留实际筛选键和单独CSV；SVG/PDF为可编辑交付方向，PNG仅预览，不把位图贴入幻灯片称元素可编辑。

## Figure 1. Decision interfaces and evaluation design

- 读者问题：研究对象是什么，各模型看到什么，怎样进行三维比较？对应定位、Methods与Results开头；这是设计说明，不是性能结果图。
- **F1a｜材料分类接口。** 材料描述→性质问题与候选标签→类别概率的示意；只展示明确标为示意的输入，不伪造真实材料或预测概率。来源`S/writing-plan.md`及实际模型定义；状态：已有定义/待绘示意。
- **F1b｜单模态与图融合。** 文本分支、独立GNN和F1融合关系；Qwen分类与标签生成并列区分。来源`S/writing-plan.md:68–74,101`；具体冻结/特征维度须以实际配置补核，不在示意图猜测；状态：关系已有/实现细节待整理。
- **F1c｜任务—对照覆盖矩阵。** 组成两任务的D0/D7/D8与Roost/LightGBM；最新结构两任务的THIS-THAT、两Qwen读出、三GNN和三融合。来源`S/published-three-objective-summary.csv`键`panel,task,model`；值为是否有结果，不将未跑组合涂为零性能。状态：已有源表/待绘。
- **F1d｜评价设计。** 精度、记录的适配/推理开销、概率质量/校准/筛选三个评价分支；注明Phase2五折选择的探索性及Phase3固定分组划分三种子。来源`S/writing-plan.md:94–101,224–228`；状态：已有协议摘要/待绘。
- 布局：上排接口与分支关系，下排覆盖与评价；箭头只表达数据流，不表达尚未证明的几何因果。
- 图注职责：定义“通用语义决策模型”“普通LLM两读出”“F1”；说明不同阶段并非所有模型×任务的完全交叉实验，不在图1填满性能数字。

## Figure 2. Pure decision models across composition and structure tasks

- 读者问题：纯决策模型在哪些任务有竞争力，其优势是否依赖性质与读出？对应Results 4.1。
- **F2a｜组成任务AUROC。** Expt-is-metal/Glass分面，D0/D7/D8/Roost/LightGBM点图。来源`S/published-three-objective-summary.csv`键`panel=composition_phase2,task,model`列`auroc`；D0/D7/D8误差可取`S/phase2-performance.csv`的`raw_roc_auc_sd`。传统基线SD未在固定摘要提供时不画误差、不填零；状态：已有均值/部分SD，待重绘。
- **F2b｜结构任务普通LLM对照。** MBJ/Spillage分面，仅THIS-THAT C1、Qwen classifier C1、Qwen generation C1。来源`S/phase3-main-model-summary.csv`同名键，列`raw_roc_auc_mean/sd`；三种子点在逐次源未纳入时不补造；状态：已有均值SD/待绘。
- **F2c｜精度指标交叉检查。** 相同配置ACC对照或辅助小面板；来源上述表`accuracy/raw_accuracy_mean`及相应SD。可并入表1避免重复；是否保留依版面，不因ACC有利而替代AUROC。
- 视觉重点：Glass传统基线更强、MBJ标签生成与THIS-THAT接近，两项均必须可见；不只突出较弱的Qwen分类头。
- 图注职责：Phase2先五折等权后种子汇总；fold0曾用于模型选择，结果探索性；Phase3种子SD不是总体CI；近均值不解释为等效。
- 配套SI：S1配置和划分，S2完整性能；正文不删除反例后仅指向SI。

## Figure 3. Paired gains from graph integration

- 读者问题：图融合相对两个组成模型有多大增量，统计支持怎样变化？对应Results 4.2。
- **F3a｜绝对AUROC。** 两任务×三骨干，文本基线参照，独立图与融合点并列；来源`S/phase3-main-model-summary.csv`键`dataset,model`，列`raw_roc_auc_mean/sd`。状态：已有源表/待绘。
- **F3b｜融合减文本。** 六条森林图，来源`S/p0-fusion_interval_summary.csv`键`dataset,family=fusion_vs_text,seed=pooled,contrast`，列`delta_auc,delta_auc_lo,delta_auc_hi`；零线为无差值。状态：现有P0源/待按新稿重绘。
- **F3c｜融合减独立图。** 同六配置、同样式，`family=fusion_vs_graph`且`dataset`限`jarvis_mbj/jarvis_spillage`，同三列；不可混入alpha合成对照。状态：现有P0源/待重绘。
- 视觉重点：MBJ＋AtomNet及Spillage＋ALIGNN为代表，但全部六配置保留；Spillage＋CGTNet减文本的区间跨零不隐藏。
- 图注职责：2000次组成组bootstrap，固定已有三种子与划分，n为测试材料与组数；区间未作确认性多重比较校正。正均值不等于所有对照显著，F1增量不命名为“几何贡献”。
- 配套SI：S2给ACC配对区间和54项完整对照，S6机制诊断不得替代本图的单模态基线。

## Figure 4. Predictive quality and recorded computational cost

- 读者问题：轻量决策、独立GNN与融合如何在预测质量和记录开销之间取舍？对应Results 4.3。
- **F4a｜组成任务精度—时延。** 横轴记录p50 ms，纵轴AUROC，任务分面。来源`S/published-three-objective-summary.csv`的`panel=composition_phase2`，列`p50_ms,auroc`；LightGBM缺时延则不放散点，表中保留NA。可标D0→D8的延迟减少及精度下降，不能只标约38%更快。状态：已有源/待绘。
- **F4b｜结构任务精度—时延。** MBJ/Spillage各九系统，来源`S/phase3-main-model-summary.csv`，列`bench_p50_ms_mean,raw_roc_auc_mean,benchmark_gpu_by_seed`。硬件混合点加固定纹理/空心标记及注释，不画严格同条件Pareto前沿；状态：已有记录/待绘。
- **F4c｜组成任务单次训练开销。** D0/D7/D8和有记录Roost，纵轴`training_gpu_hours`，数据来自`S/published-three-objective-summary.csv`；是单次运行均值，不是五折三种子总数。缺项留空，不推算任意硬件成本。状态：已有摘要/计时细节待整理。
- 视觉重点：独立GNN记录更快，融合需额外开销；MBJ文本→AtomNet融合p50增约8.6%仅为代表，不替代全部记录。
- 图注职责：Phase2/3分开，设备/批量/计时范围、缓存与适配计数口径；CGTNet seed17为4090而另两种子4090D。无MatterChat跨条件加速比，无工程利用率/作业成本分析。
- 配套SI：S3完整计时与软件条件；未知前后处理范围时用“记录p50”，不写端到端服务时延。

## Figure 5. Probability quality, calibration and selective prediction

- 读者问题：融合的概率评分改善是否等于校准全面改善，置信度怎样关联筛选错误率？对应Results 4.4。
- **F5a｜NLL与Brier变化。** 六配置融合相对文本和对应图的校准后均值差，以两个指标分面点图，零线表示无差；来源`S/published-fusion-joint-gains.csv`的`cal_nll_delta_text/graph,cal_brier_delta_text/graph`。不共用未标准化的两指标轴，不画不存在的评分差区间。状态：已有源/待绘。
- **F5b｜ECE例外。** 同六配置校准ECE均值或差值；来源同表`cal_ece_fusion/text/graph`；让Spillage＋CGTNet与＋AtomNet反向变化可见。状态：已有源/待绘。
- **F5c｜代表性原始/校准可靠性。** MBJ选THIS-THAT、AtomNet与其融合，Spillage选THIS-THAT、ALIGNN与其融合，选择依据F3代表性配置，不按曲线好坏再筛；来源`P0/reliability_plot_source.csv`键`dataset,model,phase,bin`列`confidence,accuracy`。绘y=x参考，不把空bin补为零正确率。状态：已有P0图源/待重绘。
- **F5d｜相同代表配置风险—覆盖。** 来源`P0/risk_plot_source.csv`，键`dataset,model,requested`，列`coverage,risk`，只含calibrated；横轴实际coverage，纵轴错误率。必要80%摘要取`X/main-risk80.csv`，请求coverage与实现coverage分别展示。状态：已有源/待绘。
- 聚合口径：可靠性按非空bin样本数加权汇总种子；风险先各run取首个实际coverage≥requested的完整置信度块，再对种子算术平均。两图均不是三种子概率集成。
- 图注职责：NLL/Brier是总体概率质量，ECE受15分箱定义影响，风险—覆盖反映排序；没有NLL/Brier配对区间，不声称全部显著、OOD或分布无关风险保证。
- 配套SI：S3展示全部九模型raw/cal指标和曲线，并给tie-aware AURC与实际80%覆盖值；核心概率收益及ECE反例保留正文。

## Table 1. Complete principal comparisons

- 行：按组成Phase2与结构Phase3分组；各行保持模型、输入和训练配置一致，不拼不同系统各自最佳指标。
- 列：任务、模型、重复数/折数、ACC、AUROC、记录p50、校准NLL/Brier/ECE；原始指标和扩展指标在SI完整提供。
- 来源：`S/published-three-objective-summary.csv`、`S/phase2-performance.csv`、`S/phase3-main-model-summary.csv`；传统基线只保留已提供的统计量。
- 缺失：LightGBM时延/训练开销等记NA，不能填0；三种子SD注明独立种子层面而非跨划分CI。

## Supplementary figures and tables

- **FS1｜数据与协议。** 任务/模型覆盖图、样本/组数量表、分区和模型选择说明。来源主表`train_n,test_n,split_hash,rows_sha256`；阈值/原始数据版本/正类比例未在固定摘要确认时标“需从已有配置整理”，不补造。对应SI S1、Methods。
- **FS2｜完整配对统计。** `P0/paired_intervals.csv`全216行，按精度、输入、机制分别分面；只对真实任务融合主分析用F3简版，完整源保留`analysis_status,mcnemar_scope,mechanism_protocol`。状态：已有源/待重绘。对应SI S2。
- **FS3｜完整概率与效率。** 全九模型raw/cal可靠性和风险曲线、评分表，以及硬件/计时表；来源`X/main-probability-summary.csv`、P0曲线与主表硬件列。raw风险曲线需原`P0/risk_coverage.csv`按相同规则提取，不能将cal曲线改标签充当raw；状态：cal曲线和raw/cal评分已有，raw完整风险待从已有源整理。对应SI S3。
- **FS4｜低数据量与历史重复。** 两任务1/10/100% AUROC学习曲线；`S/phase3-lowdata-summary.csv`与主表，种子SD；100%不是该20行表的新行而是主表连接。另分面历史Phase2 D0/D7/D8与F1/F2，`S/phase2-performance.csv`；不跨协议连成一条曲线。状态：已有源/待绘。对应SI S4。
- **FS5a｜输入信息配对。** `S/p0-information_interval_summary.csv`的三家族两任务C1−C0/C2−C1/C2−C0森林图；保留所有方向、条件CI；不能标“信息量”或“坐标无用”。状态：已有源/待重绘。
- **FS5b｜输入预算。** `P0/token_budget_summary.csv`，按`dataset,family,view,partition`的token分布摘要与`over_budget`；箱线分位数不足时不能从min/median/max伪造箱体。逐条分布如需绘，读既有token审计CSV，状态：汇总已有/完整分布需整理。
- **FS5c｜训练/验证轨迹。** `P0/training_curves.csv`按`run,epoch`配对C1/C2，原始运行名从信息配对记录匹配，`train_loss,val_loss`作纵轴，不把两个任务原始损失值相互排名。状态：曲线已有/待重绘，不能据此证明最优收敛。对应SI S5。
- **FS6a｜合成任务。** 三个实际alpha（0、0.5、1）×六系统，来源`S/phase3-synthetic-summary.csv`，AUROC与ACC分面，种子SD；三个离散观测点不绘成已完成密集扫描或普适几何能力。生成定义/改编来源以原方案和相关文献分开说明。状态：三点已有/待绘。
- **FS6b｜30项机制。** `S/phase3-mechanism-results.csv`按`name`展示`accuracy_difference`（干预减其自身记录参考，乘100为百分点），标`protocol`；MBJ seed17漂移、seed42独立诊断专用标记。若加区间须转用P0对应明确参照定义，不把两个参考体系混在一轴。状态：逐项源和探索性配对源均已有/待重绘。
- **FS6c｜严格同组成同原子数结构对。** `X/main-strict-same-atom-pairs.csv`的`pair_ranking_mean,pair_ranking_seed_sd,n_pairs_per_seed,n_groups_with_opposite_labels`，同任务九配置。来源是已核`P0/same_atom_pair_summary.csv`；保存脚本读取宽松表，现存plot CSV的18行rank/sd/pairs与严格提取一致，但实际生成链及旧SVG/PNG定义未核；误差为种子SD，对可重叠，不能按pair数算独立CI。状态：紧凑提取已有/待绘。
- **FS6d｜供体覆盖。** `P0/same_composition_coverage.csv`，键`task,partition`列`n,any_donor,same_atom_donor,same_atom_coverage`；区分任意同组成与严格同原子数覆盖。状态：覆盖分析已有；不暗示严格错配图正式训练已做。对应SI S6。
- **TS7｜可复核性索引。** 原数据、输入划分、预测、统计源、图源表和代码版本路径；现存私有共享路径与公开存档状态分开。状态：本轮来源索引已有，公共DOI和派生权重许可不得预填完成。对应SI S7。

## 不作为已完成图的项目

- C3、随机坐标预测、密集alpha扫描、新划分确认、三骨干严格同组成反事实重训、容量匹配及概率集成：只有计划/准备或小规模smoke，不进入完成面板。
- TOST等效界限与H1–H3事前登记、Holm确认性校正：既有结果没有这些保证，不绘等效灰带或确认性显著标记。
- 原PR“组成/晶格/几何”的AUROC堆叠分解和几何来源图题不沿用；改为可观测输入变化、预测效应和诊断边界。
