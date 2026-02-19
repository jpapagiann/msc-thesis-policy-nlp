# Stage 6 Report — Light text preprocessing

## Objective
Create `policy_text_clean` via light, transparent preprocessing suitable for reproducible NLP/ML.

## Rules applied
- Normalize whitespace (spaces, tabs, line breaks).
- Remove common invisible artifacts (BOM/zero-width/non-breaking spaces).
- Preserve numbers, currency symbols (e.g., €), percentages (%), and thresholds.
- No tokenization, lemmatization, or stopword removal in this stage.

## Input / Output
- **Input (Stage 5 canonical):** `outputs\outputs_stage5_20260115_220312\policies_stage5_with_policy_text.csv`
- **Output dataset:** `policies_stage6_with_clean_text.csv`

## Quality checks
- Empty policy_text_clean rows: 0
- Avg raw chars: 1026.4
- Avg clean chars: 1026.4
- Avg char delta (raw-clean): 0.0

## Samples
- Before/after excerpts (first 8): `stage6_samples_before_after.csv`

## Notes
- Stage 6 performs minimal cleaning to support robust embeddings and TF-IDF later.
