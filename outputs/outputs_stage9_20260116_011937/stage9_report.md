# Stage 9 Report — Clustering (KMeans baseline)

## Objective
Cluster policies using KMeans on Sentence-BERT embeddings and document cluster selection via silhouette score.

## Input
- Stage 8 embeddings: `outputs\outputs_stage8_20260116_010616\stage8_embeddings.npy`
- Stage 8 mapping: `outputs\outputs_stage8_20260116_010616\stage8_embedding_row_mapping.csv`

## Method
- Algorithm: KMeans
- k range tested: 3–12
- Silhouette metric: cosine
- random_state: 42

## Results
- Best k (by silhouette): **3**
- Best silhouette (cosine): **0.1763**

## Outputs
- Silhouette scores: `stage9_kmeans_silhouette_scores.csv`
- Dataset with cluster labels: `policies_stage9_with_clusters.csv`
- Cluster sizes: `stage9_cluster_sizes.csv`

## Notes / Limitations
- KMeans imposes spherical clusters; results are a baseline.
- Silhouette is a heuristic; interpretability and stability will be assessed later (Stage 18).
