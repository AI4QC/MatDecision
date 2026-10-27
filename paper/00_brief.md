# 00 Brief

| Field | Value | Source / date checked |
|---|---|---|
| Target venue (ranked shortlist) | 1. PRX Intelligence (APS, Regular/Research Article)  2. [CHECK: fallback, e.g. npj Comput. Mater. / Digital Discovery] | https://journals.aps.org/prxintelligence/about, checked 2026-10-27 |
| Venue type | journal (APS, fully open access, CC BY 4.0) | about page, 2026-10-27 |
| Paper type | [CHECK: proposed model-analysis (primary) + method — controlled study of when a decision LLM complements crystal-graph geometry] | proposal by Claude, not yet confirmed |
| Venue profile (type × family, `references/venue-profiles.md`) | model-analysis × other physics journals (PRX family; no local profile — follow APS author guidelines) | venue-profiles.md §1 'Other physics journals', 2026-10-27 |
| Length / page limit | Research Article: no length limit; Supplemental Material allowed but the paper must stand alone | https://journals.aps.org/prxintelligence/authors, checked 2026-10-27 |
| Required sections / checklist | Data Availability Statement (mandatory); disclosure of substantive AI-tool use; author contributions; REVTeX apstemplate preferred (PDF ok for first review); figures inline; reference titles required; accessible colour palettes | authors page, 2026-10-27 |
| Primary audience | [CHECK: proposed — physicists/materials scientists using ML, plus ML-for-science method developers] |  |
| Deadline | [CHECK] APC fully waived for submissions received on or before 2026-12-31 | about page, 2026-10-27 |
| Mode | [CHECK: coach / draft — ask authors] |  |
| Sensitivity | [CHECK: proposed none — public Matbench/JARVIS data, MIT-licensed model weights] |  |
| Data / code availability constraints | Raw data public (Matbench v0.1, JARVIS); code repo AI4QC/matdicision is private — DAS must state what will be released | README.md; repo visibility |
| Authors and approvers | [CHECK] |  |

## Authors' intent (in the student's own words, unpolished)

## Constraints
<!-- double-blind? preprint policy? code release? confidential collaborator data? patent? -->

## Repo rules (the repo's own governance and writing rules; they outrank workflow defaults inside the repo)
<!-- Source: scan_report.md "Repo rules to honour" → the docs scout's "Repo rules" block → recorded here by the orchestrator.
Cite each rule as `path:L<n>`. Unknown at Stage 0 → keep paper/ out of git tracking until Stage 1 fills this (stages/00-setup.md step 6). -->
- Rule files read (path, date): none found — scan_repo.py reports no AGENTS.md / CLAUDE.md / CONTRIBUTING.md / writing protocol in the repo (2026-10-27). Repo docs are written in Chinese (README.md, docs/).
- Workspace status: created 2026-10-27, not committed — contains unpublished results; commit/push only with author approval.

| Rule area | Rule (verbatim or close paraphrase + `path:L<n>`) | Consequence for `paper/` and the manuscript | Status (done / exception approved by … / open) |
|---|---|---|---|
| Language (docs, READMEs, comments) | | | |
| Documentation registration (registry file, index to regenerate, check to run) | | | |
| Headers (owner, as-of date, lifecycle status on the first screen) | | | |
| Narrative / writing protocol | | | |
| Evidence governance (authoritative documents such as the claim ledger; they outrank `paper/` artifacts) | | | |
| Branch / PR / commit conventions | | | |
| Other (generated files only via their generators, forbidden edits …) | | | |

Exceptions and conflicts (repo rule vs venue profile or craft skill, e.g. an English manuscript under a Chinese-docs rule): rule, conflicting requirement, decision, who approved, date.
<!-- Illustrative (invented): "All project Markdown in Chinese (AGENTS.md:L85) → paper/README.md in Chinese; manuscript sections in English for the venue — exception approved by the PI, 2026-10-02." -->

## Sensitivity handling (fill if Sensitivity ≠ none; every agent prompt repeats it)
<!-- What agents may record (categories, denominators, rates, statistics) and must never copy (prompts, hazardous procedures, model outputs, identifiable records, proprietary structures). Who screens manuscripts before blind review. What the data/code availability statement can promise (→ ACTION_PLAN governance item). -->

## Venue profile (from `references/venue-profiles.md`; verify current author guidelines)
- Structure the outline follows (e.g. Methods last; Results by finding; ML Intro–Method–Experiments):
- Abstract style:
- Drafting engine (Stage 5): nature-writing / ml-paper write / ml-paper benchmark / manuscript draft
- Required statements and checklists (names; limits via `manuscript` format mode (if installed) / `ml-paper`):

### Profile evidence expectations (uncovered rows become ACTION_PLAN items)

A row counts as covered only if its E rows are committed or verified. `partial`, `mostly`, `weak`, `none yet` or ledger-only coverage is a gap: it becomes an item (blocking-for-venue unless the row names another priority) unless the Gap cell holds an A-ID that exists in ACTION_PLAN.md.

| Expectation (profile × paper type) | Covered by (E#/F#/§) | Gap → A-ID |
|---|---|---|

<!-- Illustrative:
| Strong, equally tuned baselines | E2, F2 | |
| Human validation of automatic labels | — | A5 |
-->

## Profile diff (retargeting only: old venue → new venue; feeds R3 and the R4 paragraph map)

| PD-ID | Dimension (structure / evidence / framing / length / statements) | Old venue | New venue | Consequence | Route (R3 / R4 map / A# / budget) |
|---|---|---|---|---|---|

<!-- Illustrative (invented):
| PD1 | structure | ICML: Method before Experiments | Nat Commun: Results by finding, Methods last | Method section moves to Methods; each Results subsection opens with what was done | R4 map (move rows, reason PD1) |
| PD2 | evidence | ablations enough | reviewers expect physical validation | add a stable-MD check | A7 |
| PD3 | length | 8 pages + appendix | ~5,000 words incl. Methods, ≤10 display items | cut to budget; SI for extra tables | budget |
-->

<!-- Illustrative brief (not a real project):
| Target venue | 1. npj Comput. Mater. 2. Digital Discovery | |
| Paper type | method | |
| Primary audience | computational materials scientists using ML potentials | |
| Length | ~5000 words main text, ≤8 display items | journal author guide, checked 2026-10-01 |
Authors' intent: "our uncertainty trigger needs far fewer DFT calls for reactive MD and still gets barriers right".
-->
