# Stage 7 Report — Pre-ML quality control

## Objective
Compute basic text-quality metrics and flags before applying embeddings, clustering, and topic modeling.

## Input / Output
- **Input (Stage 6 canonical):** `outputs\outputs_stage6_20260115_220949\policies_stage6_with_clean_text.csv`
- **Output dataset:** `policies_stage7_qc_metrics.csv`

## Metrics computed
- Character length (raw/clean)
- Token count (raw/clean) using simple whitespace tokenization (transparent baseline).

## Flags
- Empty clean text
- Very short text (chars < 200)
- Very short text (tokens < 40)

## Summary
- Rows: 153
- Empty clean texts: 0
- Very short (chars): 0
- Very short (tokens): 0

## Outputs
- QC dataset: `policies_stage7_qc_metrics.csv`
- Shortest 10: `stage7_shortest_10.csv`
- Longest 10: `stage7_longest_10.csv`
- Excerpts (first 8): `stage7_samples_before_after.csv`

## Notes
- Thresholds are conservative and intended for diagnostic flagging, not automatic exclusion.
