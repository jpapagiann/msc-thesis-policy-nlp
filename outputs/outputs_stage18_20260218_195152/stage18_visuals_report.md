# Stage 18 — Visuals report

## Inputs

- Stage 17 base merged: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage17_20260116_151643\policies_stage17_base_merged.csv`
- Stage 18 report (for robustness parsing): `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage18_20260116_153835\stage18_report.md`

## Outputs

### Figures

- `figure_4_10_admin_level_counts.png`
- `figure_4_11_cluster_counts.png`
- `figure_4_12_topic_counts.png`
- `figure_4_13_robustness_ari_jaccard.png`
- `figure_4_14_disability_thresholds_by_country.png`
- `figure_4_15_admin_burden_by_country_boxplot.png`
- `figure_4_9_country_counts.png`

### Tables

- `stage18_admin_burden_summary_by_country.csv`
- `stage18_counts_admin_level.csv`
- `stage18_counts_cluster.csv`
- `stage18_counts_country.csv`
- `stage18_counts_topic.csv`
- `stage18_disability_thresholds_by_country.csv`
- `stage18_robustness_metrics.csv`

## Notes

- Harmonize 'European Union / Spain' -> 'Spain': `True`
- Disability thresholds used: [0.4, 0.7]