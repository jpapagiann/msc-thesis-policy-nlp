import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ----------------------------
# Helpers
# ----------------------------
def find_latest_outputs_dir(prefix: str) -> str:
    """
    Finds the latest folder by lexicographic order (works with your timestamped naming).
    Example: outputs/outputs_stage9_20260116_011937
    """
    candidates = sorted(glob.glob(os.path.join("outputs", f"{prefix}_*")))
    if not candidates:
        raise FileNotFoundError(f"No folders found for: outputs/{prefix}_*")
    return candidates[-1]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# ----------------------------
# Paths (auto-detect latest)
# ----------------------------
STAGE9_DIR = find_latest_outputs_dir("outputs_stage9")
STAGE6_DIR = find_latest_outputs_dir("outputs_stage6")  # used for policy_text_clean (Option 1)

FIG_DIR = os.path.join("analysis", "visuals", "figures", "stage9")
ensure_dir(FIG_DIR)

# Stage 9 outputs
CLUSTER_SIZES_PATH = os.path.join(STAGE9_DIR, "stage9_cluster_sizes.csv")
POLICIES_WITH_CLUSTERS_PATH = os.path.join(STAGE9_DIR, "policies_stage9_with_clusters.csv")

# Stage 6 output (clean text lives here)
STAGE6_CLEAN_TEXT_PATH = os.path.join(STAGE6_DIR, "policies_stage6_with_clean_text.csv")


# ----------------------------
# Visual A — Cluster size bar chart
# ----------------------------
def visualA_cluster_sizes():
    if not os.path.exists(CLUSTER_SIZES_PATH):
        raise FileNotFoundError(f"Missing: {CLUSTER_SIZES_PATH}")

    df = pd.read_csv(CLUSTER_SIZES_PATH)

    # Expected columns: cluster_kmeans,count,pct
    # Make sure types are OK
    df["cluster_kmeans"] = df["cluster_kmeans"].astype(int)
    df = df.sort_values("cluster_kmeans")

    plt.figure(figsize=(8, 5))
    plt.bar(df["cluster_kmeans"].astype(str), df["count"])
    plt.title("Figure 4.3 — Cluster sizes (KMeans, k=3)")
    plt.xlabel("Cluster ID")
    plt.ylabel("Number of policies")
    plt.tight_layout()

    out_path = os.path.join(FIG_DIR, "fig_4_3_cluster_sizes_kmeans_k3.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[OK] Saved: {out_path}")


# ----------------------------
# Visual B — Top terms per cluster (clean, no-overlap)
# Option 1: Compute TF-IDF terms per cluster using policy_text_clean from Stage 6
# ----------------------------
def compute_top_terms_per_cluster(
    df_joined: pd.DataFrame,
    text_col: str = "policy_text_clean",
    cluster_col: str = "cluster_kmeans",
    top_n: int = 10
) -> pd.DataFrame:
    """
    Computes TF-IDF top terms per cluster (one vocabulary across all docs).
    Returns a dataframe:
      cluster_kmeans | term | score
    """
    from sklearn.feature_extraction.text import TfidfVectorizer # type: ignore

    # Basic safety
    df = df_joined.dropna(subset=[text_col, cluster_col]).copy()
    df[text_col] = df[text_col].astype(str)

    # Vectorize globally
    vectorizer = TfidfVectorizer(
        max_features=20000,
        stop_words="english",   # If your corpus is mostly EN; otherwise remove/adjust
        ngram_range=(1, 1)
    )
    X = vectorizer.fit_transform(df[text_col].values)
    terms = np.array(vectorizer.get_feature_names_out())

    # For each cluster: mean TF-IDF scores across docs in that cluster
    results = []
    for c in sorted(df[cluster_col].unique()):
        idx = (df[cluster_col] == c).values
        if idx.sum() == 0:
            continue
        X_c = X[idx]
        mean_scores = np.asarray(X_c.mean(axis=0)).ravel()

        top_idx = mean_scores.argsort()[::-1][:top_n]
        for ti in top_idx:
            results.append({
                "cluster_kmeans": int(c),
                "term": terms[ti],
                "score": float(mean_scores[ti])
            })

    return pd.DataFrame(results)


def visualB_top_terms_barplots(top_n: int = 10):
    # Load Stage 9 clusters
    if not os.path.exists(POLICIES_WITH_CLUSTERS_PATH):
        raise FileNotFoundError(f"Missing: {POLICIES_WITH_CLUSTERS_PATH}")
    df_clusters = pd.read_csv(POLICIES_WITH_CLUSTERS_PATH)

    # Load Stage 6 clean text
    if not os.path.exists(STAGE6_CLEAN_TEXT_PATH):
        raise FileNotFoundError(
            f"Missing: {STAGE6_CLEAN_TEXT_PATH}\n"
            f"Tip: This should be in your Stage 6 outputs folder."
        )
    df_text = pd.read_csv(STAGE6_CLEAN_TEXT_PATH)

    # Join on policy_id
    # Stage 9 has: policy_id,policy_name,country,admin_level,row_index_in_embeddings,cluster_kmeans
    # Stage 6 has: policy_id + policy_text_clean
    needed_cols = ["policy_id", "policy_text_clean"]
    for col in needed_cols:
        if col not in df_text.columns:
            raise ValueError(f"Stage 6 file missing column: {col}")

    df_joined = df_clusters.merge(
        df_text[["policy_id", "policy_text_clean"]],
        on="policy_id",
        how="left"
    )

    # Compute top terms
    top_terms_df = compute_top_terms_per_cluster(
        df_joined=df_joined,
        text_col="policy_text_clean",
        cluster_col="cluster_kmeans",
        top_n=top_n
    )

    # Save the table as a CSV too (useful for reporting)
    out_csv = os.path.join(STAGE9_DIR, "stage9_top_terms_tfidf_per_cluster.csv")
    top_terms_df.to_csv(out_csv, index=False)
    print(f"[OK] Saved: {out_csv}")

    # Plot one horizontal bar chart per cluster
    for c in sorted(top_terms_df["cluster_kmeans"].unique()):
        d = top_terms_df[top_terms_df["cluster_kmeans"] == c].copy()
        d = d.sort_values("score", ascending=True)  # ascending for nicer horizontal plot

        plt.figure(figsize=(8, 5))
        plt.barh(d["term"], d["score"])
        plt.title(f"Figure 4.{4 + int(c)} — Top TF-IDF terms (Cluster {int(c)})")
        plt.xlabel("Mean TF-IDF score (within cluster)")
        plt.ylabel("Term")
        plt.tight_layout()

        fig_name = f"fig_4_{4 + int(c)}_top_terms_cluster{int(c)}.png"
        out_path = os.path.join(FIG_DIR, fig_name)
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"[OK] Saved: {out_path}")


# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    visualA_cluster_sizes()
    visualB_top_terms_barplots(top_n=10)
