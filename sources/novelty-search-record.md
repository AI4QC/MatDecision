# 决策模型首次材料应用：主张范围与检索记录

核查日期：2026-11-10。用途：支持论文贡献定位；不是穷尽性优先权证明。

## 建议主张

“据我们所知，这是对语言基础的通用 typed decision models 在材料性质分类中的首次系统评估，并进一步考察其与晶体 GNN 结合的性能收益。”

研究对象是以通用语义决策为训练目标、对候选类别给出概率的模型，具体评测包含 THIS-THAT、Decider 和 JevEmbed。不能将这个“首次”扩展为首次用分类模型、语言模型、概率模型或任意基础模型预测材料性质。

## 检索范围与结果

公开网页及论文检索采用：`"decision foundation model" materials crystal`、`"this-that-model" materials`、`"Jev" "crystal" model`、`"decision-tuned" "materials"`、`"typed decision model" "material"`、`"this-that" "property prediction"`、`"Jev" "materials science"`、`"decision foundation" "property prediction"`、`"typed decision" "crystalline"`。同时检查 Jev 论文目录中的材料与晶体条目，用目录发现线索，再回到原始论文核对。

在本次检索覆盖范围内，未找到先于本项目的同类模型直接用于晶体材料性质分类的系统评测。未检索到不等于证明不存在；正式稿采用“据我们所知”，并在投稿前刷新检索。

## 最接近的前作与区别

| 原始来源 | 已完成的内容 | 与拟定主张的关系 |
|---|---|---|
| Cheng et al., THIS-THAT, [arXiv:2609.23886](https://arxiv.org/abs/2609.23886) | 通用 typed decision model 及语言决策评测 | 定义本文评测的模型路线；其公开摘要未提供材料性质分类基准 |
| Deng et al., [Jev for Scientific Decisions](https://arxiv.org/html/2609.24965v4) | 科学证据中的语义关系选择，代码执行后续计算；包括制造／材料案例 | 因而不能声称首次把 Jev 用于科学或材料相关工作；本文范围限定于直接性质预测 |
| Niyongabo Rubungo et al., [LLM-Prop](https://www.nature.com/articles/s41524-025-01536-2) | T5 编码器与性质预测头 | 文本模型直接分类已经有先例；新意在通用决策模型的材料域评估 |
| Li et al., [TabPFN 材料性质预测](https://arxiv.org/abs/2601.00133) | 表格基础模型结合材料描述符及 GNN 嵌入 | 任意“决策／预测基础模型”的宽泛首次不可使用，需限定语言基础的语义决策模型 |
| Li et al., [Hybrid-LLM-GNN](https://pubs.rsc.org/en/content/articlehtml/2025/dd/d4dd00199k) | 图与文本嵌入结合进行材料回归 | 图文拼接本身已有先例；本文将其用于已适配的通用决策模型，并评价精度、效率和概率 |

## 写作采用方式

将新模型类别的材料应用放在贡献首位。用纯决策模型、GNN 融合和三维性能支撑其研究价值。引用并区分直接相关前作，不让优先权措辞取代定量贡献。
