# Stage 15 — Policy recommendation prototype (case-based retrieval)

## Inputs (latest auto-detected)

- Stage 8 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage8_20260116_010616`
- Stage 6 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage6_20260115_220949`

## Configuration

- QUERY_POLICY_ID: 12
- TOP_N: 10
- FILTER_MUNICIPAL_ONLY: True
- EXCLUDE_SAME_COUNTRY: True
- TARGET_COUNTRY: 

## Notes / Limitations

- Retrieval baseline using Sentence-BERT embeddings + cosine similarity.
- Similarity suggests textual similarity, not feasibility/eligibility/legal compatibility.
- Explainability is addressed in Stage 16.
