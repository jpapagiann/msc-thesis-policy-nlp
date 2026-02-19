# Stage 17 — Human-in-the-loop validation packs

## Inputs (latest auto-detected)

- Stage 6 dir : `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage6_20260115_220949`
- Stage 9 dir : `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage9_20260116_011937`
- Stage 10 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage10_20260116_124917`
- Stage 13 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage13_20260116_142435`
- Stage 14 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage14_20260116_143108`
- Stage 16 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage16_20260116_150445`

## Output files

- `policies_stage17_base_merged.csv` (merged base with cluster/topic/disability/burden + snippet)

- `stage17_validation_pack_disability_candidates.csv` (top disability-sensitive HIGH candidates)

- `stage17_validation_pack_admin_burden_top.csv` (top administrative burden)

- `stage17_validation_pack_cluster_representatives.csv` (cluster representatives for manual validation)

- `stage17_validation_pack_stratified_sample.csv` (stratified sample per cluster)

## Counts

| pack                          |   rows |
|-------------------------------|--------|
| disability_candidates_high    |     30 |
| admin_burden_top              |     30 |
| cluster_representatives       |     15 |
| stratified_sample_per_cluster |     15 |

## How to use (Excel)

- Open each CSV in Excel.
- Fill columns: `manual_label`, `manual_notes`, `reviewer`, `review_date`.
- Do NOT change other columns.
- Save as CSV again (or Excel) for later ingestion in Stage 18.
