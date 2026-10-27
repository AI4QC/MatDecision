# ACTION PLAN

This is the single list of work between the evidence and a paper you can submit. It replaces `todo_experiments.md`, which stays as a pointer. Stages 0, 1, 2, 3 and 6 add items here, and so do refactor steps R0 (retargeting profile diff), R2 (diagnosis) and R4.

Scripts:
- `python3 ~/.claude/skills/paper-workflow/scripts/collect_actions.py paper/` drafts new items from [CHECK], [TODO-EXP:], [CITE:] and [Evidence needed:] markers, from conflicts, ledger-only supports, venue-profile gaps and evidence-routed D items. It groups related rows (per source directory, conflict type or ledger claim) and never duplicates existing A-IDs. Add `--write` to append the draft section below.
- An A-ID written in another artifact (a CF row, a venue row, a PD or D row) routes that row only if the item exists in the Items table below and is not done without Done evidence. Dangling A-IDs are reported.
- Every checkpoint shows `--blocking`.
- The Stage 7 gate is `--gate`. It fails while a blocking item is open, unless a human accepted its fallback.

Vocabulary:
- **Type**: new experiment · new analysis · fix result · commit artifact · code feature · human labels · literature · governance
- **Priority**: blocking-for-venue · should-fix · nice-to-have · time-critical (YYYY-MM-DD). Before 02_logic.md has C#s, drafted priorities read `… (provisional: <reason>)`; `collect_actions.py paper/ --reprioritize` rewrites them from the 02_logic.md Adopted claims (all C# rows until that table exists). A human priority decision is applied with `--set-priority A8=should-fix --reason "…"`, which logs it under Decisions.
- **Status**: open · in-progress · done · fallback-accepted (who, date) · dropped (reason)
- **Affects**: the C/E/F/P IDs the item touches. Add D-, CF- or PD- IDs if it came from those.
- **Source**: stage or agent, venue profile, or reviewer. collect_actions.py adds a `k:` key.
- **Done evidence**: the new E# that closes the item. Then run `collect_actions.py paper/ --impact A<n>` to list the claims, outline rows, sections and figures to update.
- **Fallback**: what happens to the claim if the item is not done or fails (rescope to …, move to limitations, drop). Decide it when you add the item, not at the deadline.

## Items

| A-ID | Type | Item | Affects | Source | Priority | Effort | Owner | Expected outcome | Fallback if not done / fails | Status | Done evidence |
|---|---|---|---|---|---|---|---|---|---|---|---|

<!-- Illustrative rows (invented; ignored by the scripts):
| A1 | commit artifact | Commit the aggregate JSON behind the refusal-rate table (now gitignored) | C2 E12 | Stage 1 · scout-results · CF3 | blocking-for-venue | 1 h | student | E12 becomes committed-file | report C2 as ledger-only in limitations | open | |
| A2 | new experiment | Trigger ablation on all 3 systems, 5 seeds | C2 E4 | Stage 2 · paper-logician | should-fix | 3 GPU-days | student | C2 moves from weak to moderate | narrow C2 to "one system" | done | E14 (results/ablation_all.csv) |
| A3 | governance | Decide data/code availability for restricted records | — | Stage 0 · sensitivity flag · venue profile (D&B) | blocking-for-venue | PI decision | PI | an availability statement the venue accepts | target a venue without mandatory data release | open | |
| A4 | human labels | 200-item human audit of the automatic judge | C1 E30 | Stage 6 · reviewer-2 | time-critical (2026-10-15) | 2 days | RA | judge agreement reported | call judge scores "automatic" and hedge | open | |
-->

## Decisions (fallbacks accepted, items dropped, priority changes)

| Date | A-ID | Decision | By |
|---|---|---|---|
