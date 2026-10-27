# 02 Scientific logic

Rules: claims are defined only here. Every C# lists E#s from 01_evidence.md. Strength per `paper-evidence` audit step 4: strong / moderate / weak / belief. Layer per Schimel ch8: data / inference / interpretation. If the repo keeps its own claim ledger, import it first (section below; mapping rules in `references/evidence-and-ledgers.md` §4). Strength never exceeds the mapped ledger grade or the Source-status cap of the supporting E rows.

## Repo claim ledger (imported; skip if none)
- Ledger: `<path>` · last updated: · grade vocabulary (verbatim):
- Grade mapping used (ledger grade → paper strength; e.g. 已建立 → strong, 支持 → moderate, 历史描述性 → moderate-descriptive, 候选 → weak, 假说 → belief, 不支持/未检出 → null, 工程资源 → resource (not a claim), 撤回 → not usable; compound → weakest; missing or undefined → weak + governance item; full rules `references/evidence-and-ledgers.md` §4):

| Ledger claim (ID, verbatim grade) | Can say (ledger scope) | Cannot say (ledger scope) | Our C-ID | Note |
|---|---|---|---|---|

### Ledger ↔ evidence disagreements (each → ACTION_PLAN item or a decision)

| Kind (result not in ledger / ledger claim without committed backing / scope wording mismatch / grade vs evidence / stale ledger) | Ledger says | Evidence says (E#) | Decision / A-ID |
|---|---|---|---|

## Problem (Minto R1 → R2, via paper-evidence plan step 1)
- Opening scene:
- Disturbing event:
- R1 (current measurable shortfall):
- R2 (measurable target):

## Research question ("to learn X, we did Y")

## Controlling statement (hypothesis with scope and not-claimed, or thesis)
- Statement:
- Scope:
- Not claimed:
- Observable if true / if false:

## Claims

| C-ID | Claim (one sentence) | Supporting E | Strength | Layer | Type | Scope / not claimed | Ledger claim (grade) |
|---|---|---|---|---|---|---|---|

<!-- Illustrative rows (invented; ignored by the checker):
| C1 | The uncertainty-triggered committee reproduces DFT reaction barriers within 0.05 eV while calling DFT 8x less often than active learning | E1, E2, E6 | moderate (3 systems, 3 seeds) | data | superiority | tested on 3 catalytic systems; not claimed for liquids | L-3 (支持) |
| C2 | The gain comes from the calibrated trigger, not from the larger committee | E4 | weak (3 seeds, one system) | inference | causal | needs ablation on all systems -> A2 | not-in-ledger |
-->

In draft mode the candidate framings may each carry a claims table; keep one C-ID per claim across them.

## Adopted claims (written at Checkpoint A; the scripts read this table)
<!-- Only the C-IDs the human adopted, one row each. Once it has rows, collect_actions.py (priorities, --reprioritize)
and check_trace.py (unused C#) ignore the candidate-framing tables; until then they use every C# row and warn.
| C1 | main claim | 2026-10-02, PI |
-->

| C-ID | Role (main / bound / heterogeneity / limitation) | Decided (date, who) |
|---|---|---|

## Alternative explanations and observed limits

For each adopted main claim, record its strongest observed counterexample, null result or scope limit and how that changes the wording. Keep these E#s separate from Supporting E in the Claims table; an adverse observation is not positive support. If none was located, say so without implying that every possible counterexample was tested. Include competing explanations and their discriminating controls here as before. Place material limits in the main text; SI can hold detail with a main-text pointer. An unrun control remains an ACTION_PLAN item, not an observed result.

| Alternative / observed limit | Affected C# | Adverse or boundary E# (or none located) | Control / effect on claim scope | Status / manuscript or SI location |
|---|---|---|---|---|

## Gaps (each → an ACTION_PLAN.md item with type, priority, owner, fallback)

## Proposed action items (agents: one `A?` row per need, never prose only; the orchestrator drafts them with collect_actions.py and merges accepted rows into ACTION_PLAN.md)

| A-ID | Type | Item | Affects | Priority | Fallback |
|---|---|---|---|---|---|
<!-- Illustrative (invented): | A? | new experiment | Seed-variance run (5 seeds) for the barrier comparison | C1 E2 | should-fix | report one seed and hedge "within 0.05 eV" | -->

## Checkpoint A record
<!-- Date, who confirmed, main claim(s) chosen, claims narrowed instead of tested. -->

<!-- Completion marker: an agent (or the orchestrator) writing this file ends it with the line `end: 02_logic.md by <agent>` inside an HTML comment, as its last line (references/subagents.md rule 10; check_complete.py treats a file without it as an interrupted write). Human-written files (coach mode) need none. -->
