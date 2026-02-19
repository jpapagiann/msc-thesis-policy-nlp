import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# CONFIG (edit ONLY these)
# -----------------------------
STAGE9_OUTPUT_DIR = r"outputs/outputs_stage9_20260116_011937"  # <-- άλλαξέ το στο δικό σου folder
INPUT_CSV = os.path.join(STAGE9_OUTPUT_DIR, "policies_stage9_with_clusters.csv")

FIG_DIR = r"analysis/visuals/figures/stage9"
os.makedirs(FIG_DIR, exist_ok=True)

OUT_FIG_COUNTS = os.path.join(FIG_DIR, "fig_4_7_cluster_x_country_counts.png")
OUT_FIG_PCTS = os.path.join(FIG_DIR, "fig_4_8_cluster_x_country_percent.png")


def plot_cluster_x_country_heatmap(df: pd.DataFrame, normalize: bool = False, outpath: str = ""):
    """
    Heatmap of Cluster x Country.
    normalize=False -> counts
    normalize=True  -> row-wise percentages (each country sums to 100%)
    """
    # Pivot: rows=countries, cols=clusters
    pivot = pd.pivot_table(
        df,
        index="country",
        columns="cluster_kmeans",
        values="policy_id" if "policy_id" in df.columns else "cluster_kmeans",
        aggfunc="count",
        fill_value=0
    )

    # Ensure cluster columns are sorted 0..K-1
    pivot = pivot.reindex(sorted(pivot.columns), axis=1)

    # Normalize to row-wise %
    if normalize:
        pivot_plot = pivot.div(pivot.sum(axis=1), axis=0) * 100.0
        title = "Figure 4.8 — Cluster × Country distribution (row-normalized %)"
        cbar_label = "Share of policies within country (%)"
        fmt = "{:.1f}%"
    else:
        pivot_plot = pivot.copy()
        title = "Figure 4.7 — Cluster × Country distribution (counts)"
        cbar_label = "Number of policies"
        fmt = "{:d}"

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot_plot.values, aspect="auto")

    ax.set_title(title)
    ax.set_xlabel("Cluster ID (KMeans, k=3)")
    ax.set_ylabel("Country")

    ax.set_xticks(range(pivot_plot.shape[1]))
    ax.set_xticklabels([str(c) for c in pivot_plot.columns])

    ax.set_yticks(range(pivot_plot.shape[0]))
    ax.set_yticklabels(pivot_plot.index)

    # Annotate cells
    for i in range(pivot_plot.shape[0]):
        for j in range(pivot_plot.shape[1]):
            val = pivot_plot.iat[i, j]
            if normalize:
                text = fmt.format(val)
            else:
                text = fmt.format(int(val))
            ax.text(j, i, text, ha="center", va="center", fontsize=10)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)

    fig.tight_layout()
    fig.savefig(outpath, dpi=300)
    plt.close(fig)


def main():
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"Missing: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)

    required_cols = {"country", "cluster_kmeans"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    # Clean country labels (optional but useful)
    df["country"] = df["country"].astype(str).str.strip()
    
    # Harmonization for pilot-level comparability
    df["country"] = df["country"].replace({
    "European Union / Spain": "Spain" })
    
    # --- Visual 4.5 support: counts heatmap ---
    plot_cluster_x_country_heatmap(df, normalize=False, outpath=OUT_FIG_COUNTS)

    # --- Optional: row-normalized % heatmap ---
    plot_cluster_x_country_heatmap(df, normalize=True, outpath=OUT_FIG_PCTS)

    print("Saved:")
    print(" -", OUT_FIG_COUNTS)
    print(" -", OUT_FIG_PCTS)


if __name__ == "__main__":
    main()
