# Stage 13 — Disability-sensitive detection (keyword heuristic)

## Input (latest auto-detected)

- Stage 6 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage6_20260115_220949`

## Output files

- `policies_stage13_disability_detection.csv` (all policies with scores/flags)
- `stage13_candidates_high_score.csv` (high confidence candidates)
- `stage13_audit_sample.csv` (manual audit sample: high/medium/low)
- `stage13_keyword_hits_summary.csv` (group-level hit summary)
- `stage13_label_counts.csv` (low/medium/high counts)

## Label counts

| label   |   n_policies |
|---------|--------------|
| low     |           46 |
| medium  |           52 |
| high    |           55 |

## Keyword hit summary

| group               |   n_policies_with_at_least_1_hit |   total_group_hits_sum |
|---------------------|----------------------------------|------------------------|
| disability_terms    |                              106 |                    211 |
| accessibility_terms |                               34 |                     61 |
| energy_terms        |                               74 |                    193 |

## Heuristic definition

- Score = 0.6*(has_disability_term) + 0.3*(has_accessibility_term) + 0.1*(has_energy_term)
- Labels: low (<0.40), medium (0.40–0.69), high (>=0.70)


## Notes / Limitations

- Keyword heuristics can miss implicit disability-sensitive policies (false negatives).
- Also may flag generic mentions (false positives). Use the audit sample for validation.
