# MatText 表示缓存接入

MatText 用于把相同晶体转换成可比较的文本表示。当前交付实现的是离线数据准备；训练、模型 tokenizer 审计、结构扰动与新模型性能评测见[下一步计划](plans/2026-10-30-coordinate-information-and-gnn-complementarity.zh-CN.md)。

## 已实现范围

`scripts/prepare_mattext.py` 支持五种表示：`composition`、`atom_sequences`、`atom_sequences_plusplus`、`cif_p1`、`crystal_text_llm`。通过官方 `mattext.representations.TextRep` 接口转换，不重新实现它们的生成规则。

- 输入支持 JSONL 或 JSONL.gz：发布的 JARVIS `atoms/target/split` 记录；或者本项目的 `structure/label` 记录加 `split.json`。
- 只把晶格、元素和坐标传给 MatText。ID、标签、划分、材料来源、站点属性与任意描述字段均不进入表示生成器。
- 保持 ID、标签、分区及原始记录顺序；拒绝重复 ID、冲突标签、错误划分、非有限坐标、空/无序结构及转换失败。没有自动删样本或重划分功能。
- 输出 `rows.jsonl` 与 `manifest.json`，记录结构、每种文本、输入/划分文件和输出的 SHA-256，以及上游版本、环境版本、字符长度和分区计数。
- 已有输出目录一律拒绝覆盖。转换中断不会发布成功 manifest；消费者应要求两个文件同时存在并核对 manifest 中的输出哈希。

这是一份**表示缓存**，不是完整的训练数据集：几何仍从原始输入按 ID/哈希关联；训练适配器还需要选择一个 `texts` 字段、组装性质问题与类别提示，并用实际 tokenizer 检查长度。`tokenization_audited` 和 `geometry_roundtrip_audited` 在导出 manifest 中明确为 false；局部集成测试不代表整份数据已通过这些审计。

## 独立 CPU 环境

官方完整 MatText 依赖包含 TensorFlow、Keras、训练框架及 SLICES 组件。为避免改动训练环境，此处建立只运行以上五种表示的独立预处理环境，安装必要依赖后对两个上游包使用 `--no-deps`。这是项目限定的预处理配置，不是完整 MatText 训练/全部表示安装；不保证 SLICES、Local-Env、模型训练等额外入口可用。

在仓库根目录执行：

```bash
uv venv .venv/mattext-preprocess --python 3.11
uv pip install --python .venv/mattext-preprocess/bin/python \
  -r requirements-mattext-preprocess.txt
uv pip install --python .venv/mattext-preprocess/bin/python --no-deps \
  'mattext @ git+https://github.com/lamalab-org/MatText.git@2a594a4c69237da2daccab04e0515cf8cdcd715d' \
  'xtal2txt @ git+https://github.com/lamalab-org/xtal2txt.git@c6cf9593596ce99f054f1ebbdc4346d7dbec99fb'
```

两个包的安装来源必须带上述精确 commit，导出器通过安装元数据核查。不接受只有相同版本号、来源不明的 wheel。完整成功导出的 manifest 保留实际依赖版本，以便进一步锁定环境；顶层 requirements 不是所有传递依赖的完整锁文件。

`bibtexparser` 固定为 1.4.3：上述 pymatgen/robocrys 导入链使用 1.x 的 `bparser` 接口；实际安装到 2.1.0 时会在导入阶段失败。这一兼容性约束已写入 requirements。

## 使用已有数据

发布的 MBJ 数据已经含 `split` 字段：

```bash
.venv/mattext-preprocess/bin/python scripts/prepare_mattext.py \
  --input data/prepared/phase2/jarvis/mbj_bandgap/id_disjoint.jsonl.gz \
  --output data/prepared/mattext/mbj-id-disjoint-v1 \
  --representations composition atom_sequences_plusplus cif_p1 crystal_text_llm \
  --decimal-places 8
```

本项目原生结构记录的划分可以另行指定：

```bash
.venv/mattext-preprocess/bin/python scripts/prepare_mattext.py \
  --input data/prepared/geometry/rows.jsonl \
  --splits data/prepared/geometry/split.json \
  --output data/prepared/mattext/geometry-v1 \
  --representations composition cif_p1
```

第二个例子中的 geometry 数据是后续计划产生的输入，不表示已存在。划分文件允许 `train`、`val`、`cal`、`test`；如没有单独校准集，本工具不会自动创建。划分必须恰好覆盖输入 ID，一条记录不能属于多个分区；嵌入记录内的划分不能被另一个文件静默覆盖。

输出中的标签只在记录外层，模型输入仅应来自指定表示的 `texts` 值；不要把整条 JSON 直接喂给模型。

## 解释表示结果时要保留的差异

| 表示 | 本次固定上游版本的行为 | 使用边界 |
|---|---|---|
| `composition` | 化学式文本 | 不等同于原 C0 的规范化元素比例字符串 |
| `atom_sequences` | 保留原子顺序的元素列表 | 包含原子数与序列顺序信息 |
| `atom_sequences_plusplus` | 元素列表、晶格长度及取整角度 | 无逐原子坐标，也不是原 C1 的逐字替代 |
| `cif_p1` | CIF writer 输出后按参数舍入数字 | 明确数值精度，正式实验前回读检查原子数、晶胞、元素与坐标；导出不自动标准化晶胞 |
| `crystal_text_llm` | 长度一位小数、角度取整、分数坐标两位小数 | `--decimal-places 8` 不能提高其固定精度；小位移可能被舍入抹去 |

上游会将某些转换异常转换成 `None`；本工具将其作为失败终止，不允许空文本混进训练。未知格式在调用前拒绝，避免落入上游的宽松默认行为。

当前 MatText 的 transformations 转发路径与固定 xtal2txt 的实际模块路径不同。本交付不调用该转发接口，也没有修补或修改第三方源码。后续结构变换采用经周期几何测试的实现，并在独立提交中接入。

## 验证

不安装训练框架即可运行数据契约测试：

```bash
python -m unittest discover -s tests -p test_prepare_mattext.py
```

在上述真实 MatText 环境运行完整测试，包含官方接口转换和 CIF 回读：

```bash
MATTEXT_INTEGRATION=1 .venv/mattext-preprocess/bin/python \
  -m unittest discover -s tests -p test_prepare_mattext.py
```

单元测试中的记录后端用于隔离元数据泄漏、划分、哈希与输出保护；只有带 `MATTEXT_INTEGRATION=1` 的集成测试才调用真实官方包。集成与实际样本验证记录随[证据文件](research/evidence/2026-10-30/mattext-integration.json)提供。本交付没有训练模型、生成新性质标签，也没有把少量转换样本当成科学实验结果。

2026-10-30 验证通过 14 项测试（11 项数据契约、3 项真实上游集成）。仓库包含 [6 条 MBJ 样本及转换结果](research/evidence/2026-10-30/mattext-smoke/source.json)：从现有 train/val/test 各取最前两条，保留原顺序，生成五种表示共 30 段文本。集成测试核对输出哈希、ID/标签/分区、CIF 原子数与组成、晶格长度/角度，以及同元素原子匹配后的周期距离（误差小于 10⁻⁵ Å）。这些检查只覆盖这六条样本，不替代完整数据验收。

另一个集成测试实证了固定精度问题：分数坐标从 0.1231 变成 0.1241 时，`crystal_text_llm` 文本相同，而 `cif_p1` 文本不同。因此该紧凑格式不能承担更精细位移的独立敏感性对照。

可用仓库内样本复现 CLI 导出，不需要下载全部训练数据：

```bash
.venv/mattext-preprocess/bin/python scripts/prepare_mattext.py \
  --input docs/research/evidence/2026-10-30/mattext-smoke/input.jsonl \
  --output artifacts/mattext-smoke-replay \
  --representations composition atom_sequences atom_sequences_plusplus cif_p1 crystal_text_llm
```

## 来源

- [MatText 固定版本](https://github.com/lamalab-org/MatText/tree/2a594a4c69237da2daccab04e0515cf8cdcd715d)，代码 MIT。
- [xtal2txt 固定版本](https://github.com/lamalab-org/xtal2txt/tree/c6cf9593596ce99f054f1ebbdc4346d7dbec99fb)，代码 MIT；MatText 的 TextRep 由其实现。
- [NCS 正式论文](https://doi.org/10.1038/s43588-026-01045-2)。采用其方法和工具时引用论文及代码，当前 Git commit 不自动等同于论文归档版本。
