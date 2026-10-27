# STATUS

<!-- Fill the header fields below in place at Stage 0 (no placeholders; Sensitivity exactly as in 00_brief.md) and tick each checklist box with its date when a stage or checkpoint completes. The Decisions log records decisions; it does not replace the header or the ticks (check_trace.py warns when they lag). -->

- **Mode**: [CHECK: coach (default) or draft — ask authors]
- **Venue**: PRX Intelligence (APS journal), Research Article
- **Venue skill**: manuscript (format + draft) + APS author guidelines
- **Paper type**: [CHECK: proposed model-analysis + method]
- **Venue profile**: model-analysis × PRX-family physics journal (see 00_brief.md)
- **Sensitivity**: [CHECK: proposed none]
- **Section modes**: n/a
- **Audience**: [CHECK: physicists/materials scientists using ML + ML-for-science developers]
- **Deadline**: [CHECK] (APC waived if submitted by 2026-12-31)
- **Patent planned**: no <!-- if yes: file before any public disclosure -->
- **Workspace**: paper/ <!-- or the existing manuscript/ / overleaf/ folder the authors chose -->

## Stage checklist

- [ ] 0 Setup: 00_brief.md confirmed
- [ ] 1 Repo intake: 01_evidence.md built (scan_report.md saved)
- [ ] 2 Scientific logic: 02_logic.md (repo claim ledger imported if one exists), ACTION_PLAN.md items
- [ ] **Checkpoint A**: main claim(s) confirmed by a human
- [ ] 3 Storyline: 03_storyline.md (claim, lens, Key Line, F# plan, terminology)
- [ ] **Checkpoint B**: storyline approved
- [ ] 4 Outline: 04_outline.md, every C# placed
- [ ] 5 Sections drafted (Checkpoint C per section): methods · results · discussion · introduction · conclusion · title/abstract
- [ ] 6 Audit: 05_audit.md, check_trace.py exit 0
- [ ] **Checkpoint D**: blocking issues resolved or accepted
- [ ] 7 Revise & polish & format
- [ ] **Checkpoint E**: authors approve submission
- [ ] 8 After review

## Decisions log

| Date | Stage / checkpoint | Decision | By |
|---|---|---|---|
<!-- Illustrative only:
| 2026-10-02 | Checkpoint A | Main claim C1 confirmed; C3 narrowed to "in-distribution only" instead of running a new OOD split | student + advisor |
| 2026-10-05 | mode | Switched 03_storyline.md to draft mode at the student's request | student |
-->

## Blocking action items (paste `collect_actions.py paper/ --blocking` at each checkpoint)

## Open questions

- Confirm mode, paper type, audience, sensitivity, authors (00_brief.md [CHECK] fields).
- Is the 2026-12-31 APC-waiver date a real target, given phase 2 has not started?
- Figures (see figures/figure_outline.md "当前总结"): freeze the F4 control and comparison protocol; define the F7 screening scenario (pool, positive target, budget); F2 main vs SI; where H2 goes; F1 example material. F6, F7 and S2 need phase-1 per-sample predictions and per-fold CSV retrieved from the server.
- Reassessment (review/2026-10-27-prx-intelligence-reassessment-zh-CN.md): run the minimal two-structural-task control before widening the model screen.
