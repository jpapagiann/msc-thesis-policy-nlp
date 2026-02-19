# Stage 8 Report — Semantic similarity

## Objective
Compute semantic similarity between policies using Sentence-BERT embeddings and cosine similarity.

## Input / Output
- **Input (Stage 6 canonical):** `outputs\outputs_stage6_20260115_220949\policies_stage6_with_clean_text.csv`

## Method
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Text field: `policy_text_clean`
- Embeddings are L2-normalized; cosine similarity computed via cosine_similarity.
- Top-K similar policies per policy: K=5 (excluding self-match).

## Dataset
- Number of policies embedded: 153
- Embedding dimensionality: 384

## Outputs
- Embeddings: `stage8_embeddings.npy`
- Cosine similarity matrix: `stage8_cosine_similarity_matrix.npy`
- Top-5 similar policies: `stage8_top5_similar_policies.csv`
- Embedding row mapping: `stage8_embedding_row_mapping.csv`

## Notes / Limitations
- Similarity quality depends on text quality and model generalization.
- Similarity scores are not causal; they provide a retrieval-based signal for later stages.
