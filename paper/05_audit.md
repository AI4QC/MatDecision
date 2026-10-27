# 05 Audit

## 1 check_trace.py summary
<!-- paste the summary block and exit code; list any waived findings with reasons -->

## 2 Figure package and rendered-panel audit
<!-- paste check_figures.py --require-final summary and exit code; record exceptions with reasons -->

| F-ID / panel | Visible result at final size | Source data / E# | C# it supports | What it cannot establish; plausible alternative | Action / A# / D# |
|---|---|---|---|---|---|

## 3 Claim–evidence audit (paper-evidence Workflow B)

| Claim as written (location) | C-ID | Evidence | Strength | Missing controls / baselines | Stats reporting | Wording issue | Fix | Severity |
|---|---|---|---|---|---|---|---|---|

## 4 Red-team objections (paper-evidence Workflow C + AI4Science angles)

| # | Objection | Blocking / improvement | Evidence that would answer it | Cost | Route (stage) | Decision |
|---|---|---|---|---|---|---|

<!-- Illustrative (invented; ignored by the checker):
| 1 | Composition-OOD split still shares prototypes with training data | blocking | re-split by prototype; report both | 2 GPU-days | 1 -> 2 | run (T3) |
-->

## 5 Statistics audit (anthropic-skills:nature-statistics)

## 6 Mock review (optional, anthropic-skills:nature-reviewer)

## 7 Reference audit (anthropic-skills:nature-ref-verifier / literature cite)

## 8 Section cross-checks (paper-sections Workflow B)

Accepted section/figure versions checked:

| Shared item (term, n, split, baseline, method, main/SI reference, boundary result) | Locations / versions compared | Consistent or conflict | Source-backed resolution / action |
|---|---|---|---|

## Checkpoint D record

<!-- Completion marker: an agent (or the orchestrator) writing this file ends it with the line `end: 05_audit.md by <agent>` inside an HTML comment, as its last line (references/subagents.md rule 10; check_complete.py treats a file without it as an interrupted write). Human-written files (coach mode) need none. -->
