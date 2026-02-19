# Stage 10 Report — Topic modeling (TF-IDF + NMF)

## Objective
Discover latent topics in policy texts using TF-IDF features and NMF as a transparent baseline topic model.

## Input
- Stage 6 dataset: `outputs\outputs_stage6_20260115_220949\policies_stage6_with_clean_text.csv`
- Text column: `policy_text_clean`

## TF-IDF settings
- max_features: 8000
- ngram_range: (1, 2)
- min_df: 2
- max_df: 0.9

## Topic model
- Model: NMF
- Topics tried: 5–12
- Selected topics: **10** (smallest within +2% of best reconstruction error)
- random_state: 42

## Outputs
- Topic score table: `stage10_nmf_topic_scores.csv`
- Top terms per topic: `stage10_top_terms_per_topic.csv`
- Policy-topic assignments: `policies_stage10_with_topics.csv`
- Topic prevalence: `stage10_topic_prevalence.csv`

## Notes / Limitations
- Reconstruction error typically decreases with more topics; selection is heuristic.
- Topics require qualitative interpretation (naming) based on top terms and representative documents (Stage 16).
