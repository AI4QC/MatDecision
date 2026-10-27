# 01 Evidence inventory

Rules (full schema: `references/evidence-and-ledgers.md`):
- **One number-bearing result per row.** Two sources that disagree get two rows plus a Conflicts row. Never put two values in one cell.
- **Artifact** = `path:L<n>` (or `path:L<n>-L<m>`), CSV row/column, JSON key, notebook cell or figure file. Never write `:53` or "line 53". Numbers appear exactly as in the artifact.
- **Status** (the result itself): final / preliminary / superseded / needs re-run / CONFLICT.
- **Source status** (where the number lives): verified-recomputed / committed-file / local-uncommitted / ledger-only / missing / conflict.
- **Project grade**: the repo's own claim-ledger grade, verbatim (e.g. `支持`, `established`). Use `not-in-ledger` for a result the ledger omits, `contradicts-ledger: <grade>` for one that disagrees with it, and `—` if the repo has no ledger. Flagged rows must reach a C#, the outline or ACTION_PLAN.md; `check_trace.py` warns otherwise.
- **Row key** (optional; scouts always fill it): `<repo-relative path>#<field>` (JSON key, `L<n>`, `row=<r>,col=<c>`, `cell <n>`), used by `merge_scouts.py` to dedupe.
- **IDs**: bare `E<n>` / `CF<n>` are workflow IDs. Ledger labels (`C-B1`) and scout IDs (`R-E53`) are external labels and are never read as IDs (`references/evidence-and-ledgers.md` §0).
- Every number the paper will use must be here, including Methods constants from configs. Sensitive projects (00_brief.md) record categories, denominators, rates and statistics only.

Scan report: `paper/scan_report.md` (scripts/scan_repo.py; see its Warnings for ledger-cited paths that are missing or gitignored).

## Evidence items

| E-ID | Artifact (path:location) | What it shows (no interpretation) | Key numbers | Setting (data, split, seeds, level of theory) | Status | Source status | Project grade | Row key |
|---|---|---|---|---|---|---|---|---|

<!-- Illustrative rows (invented numbers; the checker ignores this comment block):
| E1 | results/main_table.csv: row "ours", col test_mae | Test MAE of our model on the OOD split | 0.041 eV/atom (± 0.003, 5 seeds) | dataset X, composition-OOD split, 5 seeds, PBE labels | final | verified-recomputed | 已建立 |
| E2 | results/main_table.csv: row "baseline_B" | Strongest baseline on the same split | 0.058 eV/atom (± 0.004) | same as E1, baseline re-tuned with equal budget | final | committed-file | 支持 |
| E3 | configs/train.yaml:L12-L18 | Training constants | lr 3e-4, 300 epochs, batch 32 | — | final | committed-file | — |
| E4 | notebooks/ablation.ipynb cell 14 | Removing the long-range term | MAE rises to 0.052 | as E1, 3 seeds only | preliminary | committed-file | not-in-ledger |
| E5 | README.md:L40 | README headline for E1 | 0.039 eV/atom | — | CONFLICT | conflict | 支持 |
| E6 | CLAIM_LEDGER.md:L88 (cites outputs/agg/rates.json, gitignored, absent) | Refusal rate, canonical representation | 7.5% | — | preliminary | ledger-only | 支持 |
-->

## Conflicts (typed; one row per disagreement; never resolved silently)

Type: numeric · missing-backing · scope-mismatch · stale-artifact · label-version · claim-vs-data

| CF-ID | Type | E rows | What each source says | Suggested resolution | A-ID |
|---|---|---|---|---|---|

<!-- Illustrative (invented):
| CF1 | numeric | E1, E5 | CSV 0.041 vs README 0.039 | use the CSV; fix README | A2 |
| CF2 | missing-backing | E6 | ledger states 7.5%, cited file not in checkout | commit the aggregate | A1 |
-->

## Scanned, not used (and why)

## Prior work seeds (from existing .bib / notes; verify with `literature` (if installed) before refs.bib)

| Key / title | Where found | Why relevant | Verified? |
|---|---|---|---|

## Holes noticed (→ ACTION_PLAN.md items)
