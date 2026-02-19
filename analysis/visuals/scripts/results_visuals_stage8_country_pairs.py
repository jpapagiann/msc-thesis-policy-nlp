# analysis/visuals/scripts/results_visuals_stage8_country_pairs.py
# Visual 2 (Option A): Aggregated mean cosine similarity by country-pair (NATIONAL only) + heatmap

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------
# CONFIG: set your Stage 8 output folder here
# -----------------------------
STAGE8_DIR = r"outputs\outputs_stage8_20260116_010616"
SIM_MATRIX_PATH = os.path.join(STAGE8_DIR, "stage8_cosine_similarity_matrix.npy")
ROW_MAPPING_PATH = os.path.join(STAGE8_DIR, "stage8_embedding_row_mapping.csv")

# Output locations (keep your structure)
FIG_DIR = r"analysis\visuals\figures\stage8"
os.makedirs(FIG_DIR, exist_ok=True)

OUT_FIG = os.path.join(FIG_DIR, "fig_4_2_country_pair_similarity_heatmap_national.png")
OUT_CSV = os.path.join(STAGE8_DIR, "vis_4_2_country_pair_similarity_national.csv")


def visual2_country_pair_heatmap_national():
    # -----------------------------
    # Load artifacts
    # -----------------------------
    if not os.path.exists(SIM_MATRIX_PATH):
        raise FileNotFoundError(f"Missing: {SIM_MATRIX_PATH}")
    if not os.path.exists(ROW_MAPPING_PATH):
        raise FileNotFoundError(f"Missing: {ROW_MAPPING_PATH}")

    S = np.load(SIM_MATRIX_PATH)
    df_map = pd.read_csv(ROW_MAPPING_PATH)

    # --------------------------------------------------
    # Harmonisation of country labels for pilot comparability
    # EU-framed measures implemented in Spain are grouped under Spain
    # --------------------------------------------------
    df_map["country"] = df_map["country"].replace({
    "European Union / Spain": "Spain"
    })

    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError(f"Similarity matrix must be square 2D. Got shape: {S.shape}")

    N = S.shape[0]
    if len(df_map) != N:
        raise ValueError(f"Mapping length ({len(df_map)}) must match matrix size ({N}).")

    # Ensure row i aligns with similarity matrix row i
    df_map = df_map.sort_values("row_index_in_embeddings").reset_index(drop=True)
    expected = np.arange(N)
    if not np.array_equal(df_map["row_index_in_embeddings"].values, expected):
        raise ValueError(
            "row_index_in_embeddings is not 0..N-1 after sorting. "
            "Check mapping consistency."
        )

    # -----------------------------
    # Filter: NATIONAL only
    # -----------------------------
    admin_norm = df_map["admin_level"].astype(str).str.strip().str.lower()
    df_nat = df_map[admin_norm == "national"].copy()

    if len(df_nat) < 2:
        raise ValueError("Not enough NATIONAL policies to compute country-pair similarity.")

    nat_idx = df_nat["row_index_in_embeddings"].tolist()
    S_nat = S[np.ix_(nat_idx, nat_idx)]

    # Re-index df_nat to match S_nat indexing (0..n_nat-1)
    df_nat = df_nat.reset_index(drop=True)

    # Countries in NATIONAL subset
    countries = sorted(df_nat["country"].dropna().unique().tolist())
    if len(countries) < 2:
        raise ValueError("Need at least 2 countries in NATIONAL subset for country-pair comparison.")

    country_to_indices = {
        c: df_nat.index[df_nat["country"] == c].tolist()
        for c in countries
    }

    # -----------------------------
    # Compute mean similarity per country-pair
    # - Diagonal: within-country mean excluding self-similarity (diagonal)
    # - Off-diagonal: mean of all cross-country pairs
    # -----------------------------
    def within_country_mean(sub):
        n = sub.shape[0]
        if n <= 1:
            return np.nan, 0
        mask = ~np.eye(n, dtype=bool)
        vals = sub[mask]
        return float(vals.mean()), int(vals.size)

    M = len(countries)
    mat = np.full((M, M), np.nan, dtype=float)
    counts = np.zeros((M, M), dtype=int)

    rows = []

    for i, cA in enumerate(countries):
        idxA = country_to_indices[cA]
        for j, cB in enumerate(countries):
            idxB = country_to_indices[cB]

            if i == j:
                sub = S_nat[np.ix_(idxA, idxA)]
                mean_sim, n_pairs = within_country_mean(sub)
            else:
                sub = S_nat[np.ix_(idxA, idxB)]
                mean_sim = float(sub.mean()) if sub.size > 0 else np.nan
                n_pairs = int(sub.size)

            mat[i, j] = mean_sim
            counts[i, j] = n_pairs

            # store only upper triangle (including diagonal) to avoid duplicates
            if j >= i:
                rows.append({
                    "country_A": cA,
                    "country_B": cB,
                    "mean_similarity": mean_sim,
                    "n_pairs": n_pairs
                })

    df_pairs = pd.DataFrame(rows).sort_values(["mean_similarity"], ascending=False)
    df_pairs.to_csv(OUT_CSV, index=False)

    # -----------------------------
    # Plot heatmap
    # -----------------------------
    plt.figure(figsize=(10, 8))
    im = plt.imshow(mat, aspect="auto")
    plt.colorbar(im, fraction=0.046, pad=0.04, label="Mean cosine similarity")

    plt.xticks(range(M), countries, rotation=45, ha="right")
    plt.yticks(range(M), countries)

    plt.title(
        "Figure 4.2 — Aggregated semantic similarity by country-pair\n"
        "National policies only (mean cosine similarity)"
    )

    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=300)
    plt.close()

    print("✅ Visual 2 (country-pair heatmap, NATIONAL only) completed.")
    print("Saved figure:", OUT_FIG)
    print("Saved table :", OUT_CSV)


if __name__ == "__main__":
    visual2_country_pair_heatmap_national()
