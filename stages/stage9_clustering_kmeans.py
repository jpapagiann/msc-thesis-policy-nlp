import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans # type: ignore
from sklearn.metrics import silhouette_score # type: ignore

# -----------------------------
# Stage 9: Clustering (unsupervised)
# - KMeans baseline on Stage 8 embeddings
# - Try k = 3..12
# - Silhouette score (cosine)
# - Select k with documentation (best silhouette)
# -----------------------------
STAGE = 9
RANDOM_STATE = 42

K_MIN = 3
K_MAX = 12


def make_output_dir(stage: int) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("outputs", f"outputs_stage{stage}_{ts}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def find_latest_stage_dir(stage: int) -> str | None:
    base = "outputs"
    if not os.path.exists(base):
        return None

    prefix = f"outputs_stage{stage}_"
    candidates = [d for d in os.listdir(base) if d.startswith(prefix)]
    if not candidates:
        return None

    candidates.sort()
    return os.path.join(base, candidates[-1])


def main():
    out_dir = make_output_dir(STAGE)
    print(f"[INFO] Stage {STAGE} started.")
    print(f"[INFO] Output directory: {out_dir}")

    # ---- Load Stage 8 artifacts ----
    stage8_dir = find_latest_stage_dir(stage=8)
    if stage8_dir is None:
        raise FileNotFoundError(
            "[ERROR] No Stage 8 output directory found under outputs/.\n"
            "Run: python stages/stage8_semantic_similarity.py"
        )

    emb_path = os.path.join(stage8_dir, "stage8_embeddings.npy")
    map_path = os.path.join(stage8_dir, "stage8_embedding_row_mapping.csv")

    if not os.path.exists(emb_path):
        raise FileNotFoundError(f"[ERROR] Embeddings not found at:\n{emb_path}")
    if not os.path.exists(map_path):
        raise FileNotFoundError(f"[ERROR] Mapping not found at:\n{map_path}")

    print(f"[INFO] Using Stage 8 embeddings: {emb_path}")
    print(f"[INFO] Using Stage 8 mapping: {map_path}")

    X = np.load(emb_path)
    mapping = pd.read_csv(map_path)

    if X.shape[0] != len(mapping):
        raise ValueError("[ERROR] Embeddings rows do not match mapping rows.")

    n = int(X.shape[0])
    print(f"[INFO] Embedding matrix shape: {X.shape}")

    # ---- Try multiple k values ----
    rows = []
    best_k = None
    best_score = -1.0

    for k in range(K_MIN, K_MAX + 1):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X)

        # Silhouette on embeddings using cosine distance
        score = silhouette_score(X, labels, metric="cosine")
        rows.append({"k": k, "silhouette_cosine": float(score)})

        print(f"[INFO] k={k:02d} silhouette_cosine={score:.4f}")

        if score > best_score:
            best_score = float(score)
            best_k = int(k)

    scores_df = pd.DataFrame(rows).sort_values("k")
    scores_path = os.path.join(out_dir, "stage9_kmeans_silhouette_scores.csv")
    scores_df.to_csv(scores_path, index=False)

    print("\n[INFO] Best k by silhouette:")
    print(f"- best_k = {best_k}")
    print(f"- best_silhouette_cosine = {best_score:.4f}")

    # ---- Fit final model with best_k ----
    final_km = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=20)
    final_labels = final_km.fit_predict(X)

    out_df = mapping.copy()
    out_df["cluster_kmeans"] = final_labels

    # ---- Cluster size table (robust) ----
    # value_counts() -> Series (index=cluster label, values=count)
    size_series = out_df["cluster_kmeans"].value_counts().sort_index()

    cluster_sizes = size_series.reset_index()
    cluster_sizes.columns = ["cluster_kmeans", "count"]
    cluster_sizes["pct"] = (cluster_sizes["count"].astype(float) / float(n) * 100.0).round(2)

    clusters_path = os.path.join(out_dir, "policies_stage9_with_clusters.csv")
    sizes_path = os.path.join(out_dir, "stage9_cluster_sizes.csv")

    out_df.to_csv(clusters_path, index=False)
    cluster_sizes.to_csv(sizes_path, index=False)

    # ---- Report ----
    report_path = os.path.join(out_dir, "stage9_report.md")
    lines = []
    lines.append("# Stage 9 Report — Clustering (KMeans baseline)")
    lines.append("")
    lines.append("## Objective")
    lines.append(
        "Cluster policies using KMeans on Sentence-BERT embeddings and document cluster selection via silhouette score."
    )
    lines.append("")
    lines.append("## Input")
    lines.append(f"- Stage 8 embeddings: `{emb_path}`")
    lines.append(f"- Stage 8 mapping: `{map_path}`")
    lines.append("")
    lines.append("## Method")
    lines.append("- Algorithm: KMeans")
    lines.append(f"- k range tested: {K_MIN}–{K_MAX}")
    lines.append("- Silhouette metric: cosine")
    lines.append(f"- random_state: {RANDOM_STATE}")
    lines.append("")
    lines.append("## Results")
    lines.append(f"- Best k (by silhouette): **{best_k}**")
    lines.append(f"- Best silhouette (cosine): **{best_score:.4f}**")
    lines.append("")
    lines.append("## Outputs")
    lines.append(f"- Silhouette scores: `{os.path.basename(scores_path)}`")
    lines.append(f"- Dataset with cluster labels: `{os.path.basename(clusters_path)}`")
    lines.append(f"- Cluster sizes: `{os.path.basename(sizes_path)}`")
    lines.append("")
    lines.append("## Notes / Limitations")
    lines.append("- KMeans imposes spherical clusters; results are a baseline.")
    lines.append("- Silhouette is a heuristic; interpretability and stability will be assessed later (Stage 18).")
    lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n[INFO] Stage 9 artifacts saved:")
    print(f"- Silhouette scores: {scores_path}")
    print(f"- Dataset with clusters: {clusters_path}")
    print(f"- Cluster sizes: {sizes_path}")
    print(f"- Report: {report_path}")


if __name__ == "__main__":
    main()
