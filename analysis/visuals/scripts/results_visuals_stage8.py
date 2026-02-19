import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def find_latest_stage8_folder(outputs_root: str = "outputs") -> str:
    """
    Finds the latest outputs_stage8_* folder based on lexicographic order.
    Assumes folder names like outputs_stage8_YYYYMMDD_HHMMSS.
    """
    pattern = os.path.join(outputs_root, "outputs_stage8_*")
    candidates = sorted(glob.glob(pattern))
    if not candidates:
        raise FileNotFoundError(f"No Stage 8 outputs folder found with pattern: {pattern}")
    return candidates[-1]


def pick_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None


def main():
    # -------------------------
    # 0) Paths
    # -------------------------
    project_root = os.getcwd()  # run from repo root
    outputs_root = os.path.join(project_root, "outputs")
    stage8_dir = find_latest_stage8_folder(outputs_root)

    sim_path = os.path.join(stage8_dir, "stage8_cosine_similarity_matrix.npy")
    map_path = os.path.join(stage8_dir, "stage8_embedding_row_mapping.csv")

    out_dir = os.path.join(project_root, "analysis", "visuals", "figures", "stage8")
    os.makedirs(out_dir, exist_ok=True)

    out_path = os.path.join(out_dir, "fig_4_2_semantic_similarity_heatmap.png")

    # -------------------------
    # 1) Load inputs
    # -------------------------
    if not os.path.exists(sim_path):
        raise FileNotFoundError(f"Missing file: {sim_path}")
    if not os.path.exists(map_path):
        raise FileNotFoundError(f"Missing file: {map_path}")

    sim = np.load(sim_path)  # (N_total, N_total)
    df_map = pd.read_csv(map_path)

    # -------------------------
    # 2) Identify key columns
    # -------------------------
    admin_col = pick_column(df_map, ["admin_level", "adminlevel", "admin level"])
    if admin_col is None:
        raise ValueError(
            "Could not find admin_level column in mapping CSV. "
            "Expected something like: admin_level"
        )

    # Row index column (preferred). If not found, fallback to df_map.index
    row_col = pick_column(df_map, ["row_index", "embedding_row", "matrix_row", "idx", "index"])
    # Label column (optional)
    label_col = pick_column(df_map, ["policy_id", "policyid", "id", "policy_name", "title", "name"])

    # -------------------------
    # 3) Filter National
    # -------------------------
    admin_norm = df_map[admin_col].astype(str).str.strip().str.lower()
    df_nat = df_map[admin_norm == "national"].copy()

    if df_nat.empty:
        # Show unique values to help debug quickly
        uniques = sorted(df_map[admin_col].astype(str).str.strip().unique().tolist())
        raise ValueError(
            f"No rows matched admin_level == 'National'.\n"
            f"Column '{admin_col}' unique values include: {uniques}\n"
            f"Fix the filter to match your dataset's exact value."
        )

    # Get row indices
    if row_col is not None:
        nat_indices = df_nat[row_col].astype(int).to_numpy()
    else:
        # fallback: assume mapping row order corresponds to matrix order
        nat_indices = df_nat.index.to_numpy()

    # Safety checks
    n_total = sim.shape[0]
    if sim.ndim != 2 or sim.shape[0] != sim.shape[1]:
        raise ValueError(f"Similarity matrix must be square. Got shape: {sim.shape}")

    if nat_indices.max() >= n_total or nat_indices.min() < 0:
        raise ValueError(
            f"National indices out of bounds for matrix size {sim.shape}. "
            f"Index range: [{nat_indices.min()}, {nat_indices.max()}]"
        )

    # -------------------------
    # 4) Extract National submatrix
    # -------------------------
    nat_sim = sim[np.ix_(nat_indices, nat_indices)]  # (N_nat, N_nat)
    n_nat = nat_sim.shape[0]

    # -------------------------
    # 5) Select Top-30 "central" by mean similarity (excluding self)
    # -------------------------
    # Exclude diagonal (self-similarity ~ 1.0)
    diag = np.diag(nat_sim)
    row_sums = nat_sim.sum(axis=1)
    mean_excl_self = (row_sums - diag) / np.maximum(n_nat - 1, 1)

    k = 30
    if n_nat < k:
        k = n_nat  # if fewer than 30 national policies, use all

    topk_local = np.argsort(mean_excl_self)[-k:][::-1]  # indices within nat_sim
    topk_nat_indices = nat_indices[topk_local]          # indices within original matrix
    topk_sim = sim[np.ix_(topk_nat_indices, topk_nat_indices)]

    # Labels
    if label_col is not None:
        # align labels using the same ordering as topk_local
        topk_labels = df_nat.iloc[topk_local][label_col].astype(str).tolist()
    else:
        # fallback labels
        topk_labels = [f"row_{i}" for i in topk_nat_indices.tolist()]

    # Optional: shorten labels a bit for readability
    def shorten(s: str, max_len: int = 18) -> str:
        s = s.strip()
        return s if len(s) <= max_len else s[:max_len - 1] + "…"

    topk_labels = [shorten(x) for x in topk_labels]

    # -------------------------
    # 6) Plot heatmap
    # -------------------------
    plt.figure(figsize=(10, 8))
    im = plt.imshow(topk_sim, aspect="auto")
    plt.colorbar(im, fraction=0.046, pad=0.04)

    plt.title("Semantic Similarity Heatmap (Top-30 National Policies)")
    plt.xticks(range(k), topk_labels, rotation=90, fontsize=7)
    plt.yticks(range(k), topk_labels, fontsize=7)

    # No cell annotations (as requested)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    # -------------------------
    # 7) Print summary
    # -------------------------
    print("Stage 8 Heatmap created successfully.")
    print(f"Stage 8 folder used: {stage8_dir}")
    print(f"National policies found: {n_nat}")
    print(f"Top-K selected: {k}")
    print(f"Saved figure to: {out_path}")


if __name__ == "__main__":
    main()
