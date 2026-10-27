# 03 Storyline

Built with `paper-storyline` Workflow A; paper-type skeleton from `paper-storyline/references/ai4science.md`.

## Workstreams (only when the paper combines several, e.g. a literature-mining study + a model evaluation; Stage 3 step 1)

| Workstream | Question it answers (one line) | Its C#s | Role in the paper (motivation / evidence / validation / method) | How it serves the governing question |
|---|---|---|---|---|

- Governing question (the one Question all workstreams answer together):
- Grouping test (Minto: every workstream is one kind of support for the governing point, and the set is complete and non-overlapping):
- Causal chain (Storr / Schimel: because A (workstream 1) … therefore B (workstream 2) … so C):
- Bolt-on check: a workstream that no Key Line point needs → SI, companion paper, or cut:

## Take-home messages (2–4, each from a C#)

## Claim
- Two-sentence mini-summary (question + answer):
- One sentence:
- nature-writing one-sentence argument: In [system/problem], we show [advance] using [approach], supported by [E#s], with [boundary].
- Controlling statement form: thesis / enthymeme / hypothesis

## Lens and frame
- Lens (and why):
- S: 
- C:
- Q:
- A (= the claim):

## Pyramid / Key Line (plural noun: ______ ; order by: time / structure / degree)

| Point | C-ID | Results subsection | F-ID |
|---|---|---|---|

## Figure and table plan

| F-ID | Form (figure / table / diagram) | Proves C | Source E | Legend's first sentence (what the reader should see) | Main / SI | Status |
|---|---|---|---|---|---|---|
| F1 | diagram: workflow | — (method) | — | One crystal enters a text decision model and a crystal-graph model, and leaves as a calibrated class probability. | main | draft r1 |
| F2 | figure: phase-1 metrics, paired deltas, cost | pending (plan H1/H3 anchor) | pending (phase1_result_anchor.json) | On mp_is_metal the decision model beats CGTNet-R and fusion adds a small, seed-consistent gain at large cost. | main or SI (open) | draft r1 |
| F3 | figure: per-task comparison | pending (plan H1) | pending (phase-2 stage C) | Decision models are competitive on composition-dominated properties. | main | planned |
| F4 | figure: per-task fusion gain with attribution controls | pending (plan H3) | pending (phase-2 stage D) | On each structural task, a fusion gain counts as coming from the crystal graph only if it survives matched-capacity, mismatched-graph and second-backbone controls and an existing text+graph fusion baseline. | main (core) | planned |
| F5 | figure: ablations and error complementarity | pending | pending (phase-2 stage E) | Gains trace to structure information, not to a larger head or decision training alone. | main | planned |
| F6 | figure: probability quality, OOD and conformal coverage | pending (plan H4a) | pending (per-sample predictions) | Temperature scaling makes the probabilities numerically more reliable; how much of that survives a composition shift is measured, not assumed. | main | blocked |
| F7 | figure: selective prediction and budgeted screening | pending (plan H4b) | pending (per-sample predictions; screening scenario) | At a fixed screening budget, models are compared by hits and enrichment; calibration leaves the binary confidence ranking, and hence risk–coverage, unchanged. | main | blocked |

Planning draft from `figures/figure_outline.md` (2026-10-28). C#/E# are not defined yet; legend sentences are hypotheses to test, not results. SI items S1–S9 are listed in the figure outline only. Revised 2026-10-28 after `review/2026-10-27-prx-intelligence-reassessment-zh-CN.md`: F4 no longer claims a monotone trend across tasks; the former F6 is split into F6 (probability quality) and F7 (selection and screening).

<!-- Illustrative rows (invented; ignored by the checker):
| F1 | figure: schematic + parity plot | C1 | E1, E2 | The committee matches DFT barriers across three systems | main | mock-up |
| F2 | table: ablation | C2 | E4 | Removing the calibrated trigger erases most of the saving | main | needs T2 |
-->

## Terminology ledger (format: nature-shared/core/terminology-ledger.md)

| Canonical term | First-use definition | Variants seen in repo | Decision |
|---|---|---|---|

## Resolution (how the paper ends; same width as the opening)

## Repo protocol compliance (only when 00_brief.md "Repo rules" names a narrative/writing protocol)
<!-- The repo protocol governs how the story is told, never evidence levels (claim grades follow the repo's claim ledger). A conflict with the venue profile or a craft skill is flagged for the human at Checkpoint B, never silently resolved. -->

| Storyline choice (claim form, lens, Key Line order, result + boundary placement, negative results, figure plan) | Protocol rule it satisfies (`path` § or `path:L<n>`) | Conflict with venue profile / craft skill (→ human) |
|---|---|---|

## Proposed action items (agents: one `A?` row per need, never prose only; the orchestrator drafts them with collect_actions.py and merges accepted rows into ACTION_PLAN.md)

| A-ID | Type | Item | Affects | Priority | Fallback |
|---|---|---|---|---|---|
<!-- Illustrative (invented): | A? | new analysis | Count of prior benchmarks that report cost per DFT call, for the F1 context panel | F1 | should-fix | drop the panel; one cited sentence in the Introduction | -->

## Checkpoint B record

<!-- Completion marker: an agent (or the orchestrator) writing this file ends it with the line `end: 03_storyline.md by <agent>` inside an HTML comment, as its last line (references/subagents.md rule 10; check_complete.py treats a file without it as an interrupted write). Human-written files (coach mode) need none. -->
