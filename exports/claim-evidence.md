# Claim–Evidence

## 来源与状态

- 科研结果来源：本成果`sources/`内既有固定摘要，以及`p0-source-map-20261117.json`所固定的现有P0曲线/指标表；不是本轮重新运行模型。
- 外部文献来源：`sources/references-20261117.json`的R01–R60，记录元数据、原始摘要/局部来源的阅读层级与简明支持转述；不等于60篇全文已读。
- PR5来源：`sources/pr5-20261117/source-index.json`所列全部11改动文件和PR元数据；计划、方法与结果分别对待。
- 观测＝已读源表或完成记录；解释＝在限定条件下的推论；假设＝尚未验证；缺失＝不能据现有材料作为结果。当前 `v009` 已将主图收敛为每章节一张核心大图（Figures 1–5），详细子图规格与源表字段见 `exports/figure-outline.md`。

## 主要论点与证据定位

### C01｜研究对象与贡献范围

- 状态：研究定位/有限解释；主文P1–P3、I3–I4；精度、效率与不确定性是中心问题，图融合为补充对照。
- 来源：`sources/writing-plan.md:32–36,60–84,209–228`；THIS-THAT定义R31、科学语义Jev背景R32。
- 引言I2的文献比较：R23支持其特定化学/材料任务的低数据适配及相对专用/传统ML表现，不能泛称优于GNN；R24支持其TextEdge特定任务相对所测GNN的优势，均不当本文结果。
- 引言I3模型形态：THIS-THAT原论文R31与`sources/model-card-provenance-20261117.json`的Decider/JevEmbed接口说明；Qwen嵌入背景R33不代替决策适配卡片，也不建立未经核实的继承时间线。
- 边界：系统评估特定模型类别，不声称首次全部材料AI、分类头或图文融合。历史新颖性检索不是实时优先权证明。

### C02｜纯决策模型具有任务依赖性

- 状态：观测；主文R1-P1/P2、Abstract A3及暂存图2a–b。
- 来源：`sources/phase2-performance.csv`键`task=expt_is_metal/glass,model=D0/D7/D8`列`raw_roc_auc_mean/sd,raw_accuracy_mean/sd`；传统基线取`published-three-objective-summary.csv`的`panel=composition_phase2,task,model`及`auroc,accuracy`。
- 反例：Glass中D7均值低于Roost/LightGBM；金属性D7更高均值不能自动称显著，Phase2 fold0选择具有探索性。

### C03｜普通LLM对照必须按读出和任务区分

- 状态：观测；主文R1-P3、图2c–d。
- 来源：`sources/phase3-main-model-summary.csv`键`dataset,model=THIS-THAT C1/Qwen classifier C1/Qwen generation C1`，`raw_roc_auc_mean/sd,raw_accuracy_mean/sd`。
- 反例：MBJ标签生成AUROC均值略高于THIS-THAT，不能声称决策模型全面超越普通LLM；接近均值不证明等效。

### C04｜六组结构配置的融合均值增量

- 状态：观测；主文R2-P1/P2、图3a–b、表1。
- 来源：`sources/published-fusion-joint-gains.csv`全部六行，键`dataset,gnn`列`raw_roc_auc_fusion/text/graph,raw_accuracy_*`；与主表按模型精确对应。
- 边界：均值表不独立支持18个逐种子对照全部改善；不把AUROC增量直接命名为原子几何的信息贡献。

### C05｜配对效应的统计支持依配置变化

- 状态：观测/条件推断；主文R2-P2/P3、图3c–d、SI S2。
- 来源：`sources/p0-fusion_interval_summary.csv`键`dataset=jarvis_mbj/jarvis_spillage,family=fusion_vs_text/fusion_vs_graph,seed=pooled,contrast`，`delta_auc,delta_auc_lo/hi,n,n_groups`；完整源`P0/paired_intervals.csv`。
- 反例/边界：Spillage＋CGTNet减文本区间跨零；2000次组bootstrap条件于已有种子和划分，未作确认性多重比较校正。McNemar未调组相关，TOST/等效/DeLong/BH均非现有实施结论。[R52–R55]

### C06｜轻量模型开销下降伴随精度代价

- 状态：观测/均值派生；主文R3-P2、图4a–b与SI S3适配成本表。
- 来源：`sources/published-three-objective-summary.csv`键`panel=composition_phase2,task,model=THIS-THAT 1.0/JevEmbed 0.6B`列`auroc,p50_ms,training_gpu_hours`；单次开销口径见写作计划137–146行。
- 边界：JevEmbed相对THIS-THAT的记录p50下降约38%同时AUROC下降；主文Abstract A3亦用此对照。GPU·h是单次运行均值，LightGBM缺记录不填0。

### C07｜融合提供预测收益但需额外开销

- 状态：观测/均值派生；主文R3-P1/P3/P4、图4c–d。
- 来源：`sources/phase3-main-model-summary.csv`键`dataset,model`列`bench_p50_ms_mean/sd,benchmark_gpu_by_seed`；硬件限制`phase3-report-readme.md:11`。
- 反例/边界：独立GNN记录更短时延不代表经过统计检验；CGTNet含4090/4090D，整体不是严格同硬件速度榜，不与外部论文计算跨条件加速比。

### C08｜总体概率评分改善不等于所有校准指标改善

- 状态：观测；主文R4-P1/P2、图5a–c。
- 来源：`sources/published-fusion-joint-gains.csv`的`cal_nll_*,cal_brier_*,cal_ece_*`；`sources/pr5-20261117/p0-extracts/main-probability-summary.csv`按`dataset,model,phase`给原始/校准均值与种子SD。
- 反例：Spillage＋CGTNet和＋AtomNet的ECE可高于两单模态；六组均值NLL/Brier改善无对应配对区间，不称全部统计显著。
- 定义：NLL/Brier为总体概率评分，ECE为特定分箱校准误差；Brier历史R42与公式/评分含义R43分工，不能据R42有限阅读冒称已读1950全文。

### C09｜可靠性与筛选已有真实源表，仍需按口径作有限解释

- 状态：已完成后处理/待按新图纲重绘；主文R4-P2/P3、图5c–d、SI S3。
- 来源：`P0/reliability_plot_source.csv`键`dataset,model,phase,bin`列`confidence,accuracy`；`P0/risk_plot_source.csv`键`dataset,model,requested`列`coverage,risk`；`P0/reliability_metrics.csv`列`ece15,nll,brier,tie_aware_aurc,risk80,risk80_actual_coverage`。
- 聚合：可靠性按bin样本数加权种子合并；风险在每run取首个达到请求覆盖的完整置信度块后平均种子，calibrated源不冒充raw源。均非种子概率集成。
- 边界：现有表可以画图，不因此宣称所有覆盖率融合获胜；单次概率和校准不提供认知不确定性、OOD或覆盖保证。[R41, R44–R51]

### C10｜输入变化呈模型与任务依赖

- 状态：观测/有限解释；SI S5、FS5a。
- 来源：`sources/phase3-information-summary.csv`及`p0-information_interval_summary.csv`，键`dataset,family,contrast`，列`auc_delta_mean/delta_auc,delta_auc_lo/hi`。
- 反例/边界：Qwen分类头有C2正向差值；不显著不等效，C1新增多量；匹配批次ACC与主表可不同，不能按模型名嫁接。R27只作相关背景。

### C11｜低数据量优势并不普遍

- 状态：观测；SI S4、FS4。
- 来源：`sources/phase3-lowdata-summary.csv`全部20行，键`training_percent,dataset,model`，`train_n,test_n,raw_roc_auc_mean/sd,raw_accuracy_mean/sd`；100%来自主表，测试ID一致性为P0既有记录。
- 反例：1%两任务融合AUROC均低于文本；10%结果不能代表全部数据比例。历史Phase2家族/F2结果与主协议分图。

### C12｜合成任务是能力诊断而非真实材料几何因果证明

- 状态：观测/有限解释；SI S6-P1、FS6a。
- 来源：`sources/phase3-synthetic-summary.csv`键`dataset=alpha_0/alpha_0p5/alpha_1,model`，`raw_roc_auc_mean/sd,raw_accuracy_mean/sd,cal_nll_mean`。
- 反例/边界：仅三个alpha观测，融合ACC可不及图；完整alpha扫描未正式完成。改编/生成细节需按已有定义，R27背景不能替代本稿标签机制。

### C13｜机制诊断与基线限制必须保留

- 状态：观测/混合证据等级；SI S6-P2/P4、FS6b。
- 来源：`sources/phase3-mechanism-results.csv`全部30行，`name,protocol,accuracy,reference_accuracy,accuracy_difference,shared_*`；`P0/paired_intervals.csv`的机制族及诊断标记；`sources/phase3-report-readme.md:11`漂移警告。
- 边界：29条strict标签、1条独立配对诊断；MBJ seed17漂移不因精度门槛而消除。图错配可改变组成，概率/精度差不能唯一归因几何；R35仅为相近重复性背景。

### C14｜补充输入审计、结构对与公开定位的边界

- 状态：部分已完成后处理、部分事实待整理；SI S5–S7。
- 来源：`P0/token_budget_summary.csv`、`token_independent_crosscheck.json`、`training_curves.csv`、`same_atom_pair_summary.csv`、`same_composition_coverage.csv`；字段/哈希见新source-map。
- 边界：零超预算不证明理解坐标，训练曲线不证明最优收敛；结构对可重叠、供体覆盖不等于新对照训练完成。保存脚本读取宽松表，但现存`pair_ranking_plot_source`的18行rank/sd/pairs与严格提取一致；实际生成链及旧SVG/PNG定义未核，新图仍用已核严格源。
- 可用性：共享原始路径在README及索引；公共DOI、派生权重再分发和所有新图源数据尚不能从PR草稿直接宣称完成。

## 结果、解释与未完成项的分工

- P0已完成：既有模型后处理的概率/曲线、输入审计、配对统计和结构对摘要；这些状态已更新，不沿用v001“曲线未纳入”的缺口。
- 尚非正式科研结果：新视图预测、完整alpha扫描、新划分、严格三骨干反事实重训、容量头/集成及确认性登记；准备与smoke均不当结果。
- PR5 逐项采用记录已固定在 `sources/pr5-20261117/source-index.json` 与 `sources/p0-source-map-20261117.json`；目标期刊样例只用于论证与图表组织，不提供本文科学结果支持。
