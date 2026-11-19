# Evidence Notes

## 本轮读取与新增证据范围

- 主稿与SI整合在 `exports/paper-outline.md`，按核心立意与图表总览→Abstract→Introduction→Results→Discussion→Methods→Supplementary Information（S1–S7）的自然阅读顺序组织。
- 沿用既有15项科研来源、60篇核验目录、PRX官方/样例、PR5全11改动文件及P0源映射，不新增科学数据或引用本体。
- 既有完整阅读覆盖PR5、13张P0源表及60篇核验目录的有限证据；本轮围绕 `sources/` 与 `P0` 源表逐项核对了全部数值、置信区间、源表路径与字段名，不声称独立重读60篇全文或重算原始预测。
- PRX来源使用独立审阅者真实阅读后的notes、官方有限转述和出版metadata；不把三个样例的科学结论或图数强套本稿。
- 没有新训练、原始预测重算、图表生成或投稿；分支提交与推送均按用户指令执行。

## 本轮结构调整（v009）

- Abstract与Introduction保持叙事对齐（均由传统化学组成模型与晶体GNN引出材料大模型与MatterChat背景，进而锚定通用语义决策模型的未探索潜力），引言严格I1–I4，其他相关工作由Methods/SI承接。
- I2中R23仅支持其低数据适配/传统ML比较，R24提供其特定任务相对所测GNN优势的例子，R25提供MatterChat多模态桥接背景；I3模型形态依原文与卡片，不虚构发展时间线。
- Methods合为M1–M5，简述任务/输入、模型/融合、训练、评价和配对边界；模板、超参、计时和统计实现详情留SI。Discussion为D1–D3，不含图号或具体数值。
- 主图按每章节一张核心大图收敛为 **Figures 1–5**（详细子图类型、源表与列名见 `exports/figure-outline.md`），其中15分箱 `ECE15` 对比图移入 `SI FS3a`，`Figure 2` 的逐样本 `RAW_PRED` 显式标注待从原始预测目录导出。
- Abstract保留四条（A1–A4），数值口径与Results 3.1–3.4及源表完全对齐；Results四节按发现、证据及必要解释组织。

## 来源及结果状态

- `sources/pr5-20261117/source-index.json`：PR URL、open状态、固定head `3a0772125c7af92103749e55ea99d0e83ae9b687`、11文件哈希及必要小型metadata/提取。
- `sources/p0-source-map-20261117.json`：P0表绝对路径、SHA-256、数据行/列、任务/模型/phase覆盖、现有图路径与科学限制；未复制大型逐样本risk数据。
- `sources/pr5-20261117/p0-extracts/main-probability-summary.csv`：主表18配置×raw/cal共36行；精确join固定`run_names`，每指标对三个run算术平均与种子SD，不是概率集成。
- 同目录`main-risk80.csv`：18行现有calibrated曲线的请求80%点，保留实际coverage和既有聚合口径。
- 同目录`main-strict-same-atom-pairs.csv`：18配置严格同组成同原子数结构对排名的种子均值/SD、pair/组数量；不按pair数建立独立CI。
- `sources/pr5-20261117/p0-phase3_p0_plots.R`：现有图源聚合脚本快照，解释可靠性bin加权、calibrated风险网格和旧结构对图的源；不是本轮新绘图脚本。

## 轻量一致性核对

- 18个主配置的紧凑calibrated提取与已发布主表核对：NLL和Brier均值最大绝对差0，ECE最大绝对差约3.47×10^-18；这只核对既有表间派生关系，不替代逐样本重算。
- 先前固定口径继续有效：D8相对D0两个组成任务的记录p50约低37.8%/37.6%，AUROC同时低0.00984/0.02676；MBJ＋AtomNet记录p50约增8.6%。
- 六组融合的AUROC均值和校准NLL/Brier方向仍按固定joint-gains表；Spillage＋CGTNet和＋AtomNet的ECE反例必须保留。
- P0已有54对照、216行、2000次组bootstrap；三种子同划分，pooled不把同一材料重复当独立样本，未实施确认性多重校正。

## 图源口径与限制

- 可靠性：`reliability_plot_source.csv`288行，含raw/calibrated；按各run非空bin样本数加权汇总，不是先平均概率再评价。
- 风险：`risk_plot_source.csv`1728行、只含calibrated；请求覆盖网格0.05至1，步长0.01，每run取首个实际覆盖达到请求的完整置信度块，再平均种子。平均risk不等于集成risk。
- 全体概率指标：`reliability_metrics.csv`506行＝253运行×raw/calibrated；主图只能按18个固定配置的run_names筛选，不误混低数据量、历史输入或合成运行。
- 严格结构对：`same_atom_pair_summary.csv`190行；保存R脚本读取宽松表，但现存`pair_ranking_plot_source.csv`的18行rank/sd/pairs与严格提取一致，实际生成链及旧SVG/PNG定义未核。新图继续使用已核严格源与unit。
- 供体覆盖：`same_composition_coverage.csv`8行，列`task,partition,n,any_donor,same_atom_donor,same_atom_coverage`；测试严格覆盖MBJ951/3639、Spillage361/2287。资格分析不是对照已训练。
- 训练曲线：2416行，原始run/epoch/representation；曲线不证明最优收敛。token摘要120行，443115条预算检查零超限；输入审计不代表新视图预测完成。
- 原机制30项的自身参考ΔACC与P0相对已存F1的参照定义不可混用；baseline漂移与独立配对诊断标记不能因显示同平均ACC就抹去。

## 文献与期刊适配的边界

- R01–R60是约60篇用户目标下的候选学术目录，不是APS要求；每篇按实际保留论述引用，Methods/SI分担引文，不全塞引言。
- R20是2026晶体AtomNet，R21 Matformer为arXiv:2209.11807，R30为MatBERT领域NER研究，R35为Hybrid-LLM-GNN确定性分析，R49为arXiv:1903.02050；不沿用初始误配。
- R42只有历史原文引言/定义段扫描的有限阅读，Brier公式和proper scoring的支持主要来自R43 Sec.3.1；没有声称读完1950原文。
- R55为Benjamini–Hochberg FDR背景，不是Holm；本稿既有54项区间没有实施两者的确认性校正。R54为配对AUROC方法背景，没有实施DeLong。
- R26原始作者摘要与Crossref短概述不一致，采用原始作者来源，不转引25%准确率；R27与MatText为同一谱系，不重复计篇。
- R34 Qwen3报告不能替代实际Qwen3.5 revision；R37–R40方法背景不能证明本稿每个配置都实施LoRA、某优化器或FlashAttention；R46–R51不提供本稿OOD、Bayesian或共形已完成保证。
- PRX官方强调跨学科可理解、主文自足、图注与支持关系、参考标题和DAS；v006的五图规划不是期刊要求，也不是本轮已固定的最终结构。

## 剩余缺口的处理

- 任务阈值、全部模型/骨干revision、具体冻结/训练与计时边界，依现有配置/日志完善；主题式Methods不凭文献补造实施事实。
- 新图均未绘；raw完整风险曲线、完整逐种子点、某些样本分布/超参数表仍需从已有源整理，图纲逐panel给状态，不自动重训练。
- PR5的几何恢复中心论点、AUROC信息量分解、等效结论与未完成新对照不采纳为事实；主要结果继续围绕精度、效率和概率质量。
- 公共DOI、代码/权重许可、公开时间与AI使用声明属于正式发表材料，尚未实际完成者不从旧草稿直接填写成功。
