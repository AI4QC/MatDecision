English | [中文](MATTEXT.zh-CN.md)

# MatText Representation Cache Integration

MatText is used to convert the same crystal into comparable text representations. The current delivery implements offline data preparation only; training, model tokenizer audits, structure perturbations and performance evaluation of new models are out of scope for this delivery.

## Implemented Scope

`scripts/prepare_mattext.py` supports five representations: `composition`, `atom_sequences`, `atom_sequences_plusplus`, `cif_p1`, `crystal_text_llm`. Conversion goes through the official `mattext.representations.TextRep` interface; their generation rules are not reimplemented.

- Input can be JSONL or JSONL.gz: published JARVIS `atoms/target/split` records, or this project's `structure/label` records plus a `split.json`.
- Only the lattice, elements and coordinates are passed to MatText. IDs, labels, splits, material sources, site properties and any descriptive fields never enter the representation generator.
- IDs, labels, partitions and the original record order are preserved; duplicate IDs, conflicting labels, invalid splits, non-finite coordinates, empty/disordered structures and conversion failures are rejected. There is no feature for automatically dropping samples or re-splitting.
- Outputs `rows.jsonl` and `manifest.json`, recording the SHA-256 of the structures, of each text, of the input/split files and of the outputs, as well as upstream versions, environment versions, character lengths and per-partition counts.
- An existing output directory is always refused (no overwriting). An interrupted conversion does not publish a success manifest; consumers should require both files to be present and verify the output hashes in the manifest.

This is a **representation cache**, not a complete training dataset: geometry is still linked back to the original input by ID/hash; a training adapter still has to select one `texts` field, assemble the property question and class prompt, and check lengths with the actual tokenizer. `tokenization_audited` and `geometry_roundtrip_audited` are explicitly false in the exported manifest; passing local integration tests does not mean the full dataset has passed these audits.

## Standalone CPU Environment

The official full MatText dependencies include TensorFlow, Keras, training frameworks and SLICES components. To avoid modifying the training environment, a standalone preprocessing environment is set up here that runs only the five representations above: the necessary dependencies are installed, and then the two upstream packages are installed with `--no-deps`. This is a project-specific preprocessing configuration, not a full MatText training/all-representations install; additional entry points such as SLICES, Local-Env and model training are not guaranteed to work.

Run from the repository root:

```bash
uv venv .venv/mattext-preprocess --python 3.11
uv pip install --python .venv/mattext-preprocess/bin/python \
  -r requirements-mattext-preprocess.txt
uv pip install --python .venv/mattext-preprocess/bin/python --no-deps \
  'mattext @ git+https://github.com/lamalab-org/MatText.git@2a594a4c69237da2daccab04e0515cf8cdcd715d' \
  'xtal2txt @ git+https://github.com/lamalab-org/xtal2txt.git@c6cf9593596ce99f054f1ebbdc4346d7dbec99fb'
```

Both packages must be installed from sources pinned to the exact commits above; the exporter verifies this via the installation metadata. Wheels that merely share the same version number but have an unknown source are not accepted. The manifest of a fully successful export retains the actual dependency versions so the environment can be locked further; the top-level requirements file is not a complete lock file of all transitive dependencies.

`bibtexparser` is pinned to 1.4.3: the pymatgen/robocrys import chain above uses the 1.x `bparser` interface; with 2.1.0 actually installed, it fails at import time. This compatibility constraint is recorded in the requirements.

## Using Existing Data

The published MBJ data already contains a `split` field:

```bash
.venv/mattext-preprocess/bin/python scripts/prepare_mattext.py \
  --input data/prepared/phase2/jarvis/mbj_bandgap/id_disjoint.jsonl.gz \
  --output data/prepared/mattext/mbj-id-disjoint-v1 \
  --representations composition atom_sequences_plusplus cif_p1 crystal_text_llm \
  --decimal-places 8
```

For this project's native structure records, the split can be specified separately:

```bash
.venv/mattext-preprocess/bin/python scripts/prepare_mattext.py \
  --input data/prepared/geometry/rows.jsonl \
  --splits data/prepared/geometry/split.json \
  --output data/prepared/mattext/geometry-v1 \
  --representations composition cif_p1
```

The geometry data in the second example is an input to be produced by later plans; it does not mean it already exists. The split file allows `train`, `val`, `cal`, `test`; if there is no separate calibration set, this tool will not create one automatically. The split must cover exactly the input IDs, and a record cannot belong to more than one partition; a split embedded in the records cannot be silently overridden by another file.

Labels in the output appear only at the outer level of each record; model input should come solely from the `texts` value of the chosen representation. Do not feed the whole JSON record directly to a model.

## Differences to Keep in Mind When Interpreting Representations

| Representation | Behaviour in the upstream version pinned here | Usage boundary |
|---|---|---|
| `composition` | Chemical formula text | Not equivalent to the normalised element-fraction string of the original C0 |
| `atom_sequences` | Element list preserving atom order | Contains atom-count and sequence-order information |
| `atom_sequences_plusplus` | Element list, lattice lengths and rounded angles | No per-atom coordinates, and not a verbatim replacement for the original C1 |
| `cif_p1` | CIF writer output with numbers rounded according to the parameter | Make numerical precision explicit; before formal experiments, read back and check atom count, unit cell, elements and coordinates; the export does not automatically standardise the cell |
| `crystal_text_llm` | Lengths to one decimal place, angles rounded to integers, fractional coordinates to two decimal places | `--decimal-places 8` cannot increase its fixed precision; small displacements may be erased by rounding |

Upstream converts some conversion exceptions into `None`; this tool treats that as a failure and aborts, so empty text cannot slip into training. Unknown formats are rejected before the call, to avoid falling into upstream's permissive default behaviour.

The forwarding path for transformations in the current MatText differs from the actual module path in the pinned xtal2txt. This delivery does not call that forwarding interface, nor does it patch or modify third-party source code. Later structure transformations will use an implementation tested on periodic geometry and will be integrated in a separate commit.

## Verification

The data-contract tests run without installing the training frameworks:

```bash
python -m unittest discover -s tests -p test_prepare_mattext.py
```

Run the full tests in the real MatText environment described above, including official-interface conversion and CIF read-back:

```bash
MATTEXT_INTEGRATION=1 .venv/mattext-preprocess/bin/python \
  -m unittest discover -s tests -p test_prepare_mattext.py
```

The recording backend in the unit tests is used to isolate metadata leakage, splits, hashing and output protection; only the integration tests run with `MATTEXT_INTEGRATION=1` call the real official packages. Records of the integration and real-sample verification are provided with the [evidence file](research/evidence/2026-10-30/mattext-integration.json). This delivery did not train models, did not generate new property labels, and does not treat a handful of converted samples as scientific experimental results.

On 2026-10-30, 14 tests passed (11 data-contract, 3 real-upstream integration). The repository includes [6 MBJ samples and their conversion results](research/evidence/2026-10-30/mattext-smoke/source.json): the first two records were taken from each of the existing train/val/test sets, in their original order, producing 30 texts across the five representations. The integration tests check output hashes, ID/label/partition, CIF atom count and composition, lattice lengths/angles, and periodic distances after matching atoms of the same element (error below 10⁻⁵ Å). These checks cover only these six samples and do not replace acceptance of the full dataset.

Another integration test empirically demonstrates the fixed-precision issue: when a fractional coordinate changes from 0.1231 to 0.1241, the `crystal_text_llm` text is identical, while the `cif_p1` text differs. Therefore this compact format cannot serve as an independent sensitivity control for finer displacements.

The CLI export can be reproduced with the in-repository samples, without downloading the full training data:

```bash
.venv/mattext-preprocess/bin/python scripts/prepare_mattext.py \
  --input docs/research/evidence/2026-10-30/mattext-smoke/input.jsonl \
  --output artifacts/mattext-smoke-replay \
  --representations composition atom_sequences atom_sequences_plusplus cif_p1 crystal_text_llm
```

## Sources

- [MatText pinned version](https://github.com/lamalab-org/MatText/tree/2a594a4c69237da2daccab04e0515cf8cdcd715d), code MIT.
- [xtal2txt pinned version](https://github.com/lamalab-org/xtal2txt/tree/c6cf9593596ce99f054f1ebbdc4346d7dbec99fb), code MIT; MatText's TextRep is implemented by it.
- [NCS published paper](https://doi.org/10.1038/s43588-026-01045-2). When using its methods and tools, cite both the paper and the code; the current Git commit is not automatically equivalent to the paper's archived version.
