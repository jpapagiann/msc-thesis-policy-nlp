print("[DEBUG] stage8 script file:", __file__)
print("[DEBUG] stage8 starting imports...")
import os
from datetime import datetime
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer # type: ignore
from sklearn.metrics.pairwise import cosine_similarity # type: ignore

# -----------------------------
# Stage 8: Semantic similarity
# - Sentence embeddings (Sentence-BERT baseline)
# - Cosine similarity
# - Top-5 similar policies per policy
# - Save embeddings + similarity results
# -----------------------------
STAGE = 8
RANDOM_STATE = 42  # not used here; kept for consistency

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5
BATCH_SIZE = 32  # safe baseline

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

    # ---- Load Stage 6 canonical dataset (clean text lives here) ----
    stage6_dir = find_latest_stage_dir(stage=6)
    if stage6_dir is None:
        raise FileNotFoundError(
            "[ERROR] No Stage 6 output directory found under outputs/.\n"
            "Run: python stages/stage6_preprocess_light.py"
        )

    input_path = os.path.join(stage6_dir, "policies_stage6_with_clean_text.csv")
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"[ERROR] Stage 6 canonical dataset not found at:\n{input_path}")

    print(f"[INFO] Using Stage 6 input: {input_path}")

    df = pd.read_csv(input_path)
    required = ["policy_id", "policy_name", "policy_text_clean"]
    missing_required = [c for c in required if c not in df.columns]
    if missing_required:
        raise ValueError(f"[ERROR] Missing required columns: {missing_required}")

    # Ensure stable ordering
    df = df.sort_values("policy_id").reset_index(drop=True)

    texts = df["policy_text_clean"].astype(str).tolist()
    n = len(texts)

    if n == 0:
        raise ValueError("[ERROR] No texts found for embedding.")
    if any(t.strip() == "" for t in texts):
        raise ValueError("[ERROR] Empty text detected. Stage 7 reported none; please re-check inputs.")

    print(f"[INFO] Policies to embed: {n}")
    print(f"[INFO] Embedding model: {MODEL_NAME}")
    print(f"[INFO] Batch size: {BATCH_SIZE}")

    # ---- Build embeddings ----
    # NOTE: First run may download the model (normal behavior).
    model = SentenceTransformer(MODEL_NAME)

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True  # cosine similarity becomes dot product
    )

    if embeddings.shape[0] != n:
        raise RuntimeError("[ERROR] Embedding count mismatch.")

    print(f"[INFO] Embeddings shape: {embeddings.shape}")

    # ---- Cosine similarity ----
    # Since embeddings are normalized, cosine sim = dot product
    sim_matrix = cosine_similarity(embeddings, embeddings)
    # numerical safety
    sim_matrix = np.clip(sim_matrix, -1.0, 1.0)

    # ---- Top-K similar (excluding self) ----
    results = []
    policy_ids = df["policy_id"].tolist()
    policy_names = df["policy_name"].tolist()

    for i in range(n):
        sims = sim_matrix[i].copy()
        sims[i] = -np.inf  # exclude self

        # Get top K indices
        top_idx = np.argsort(sims)[::-1][:TOP_K]

        for rank, j in enumerate(top_idx, start=1):
            results.append({
                "policy_id": policy_ids[i],
                "policy_name": policy_names[i],
                "similar_policy_id": policy_ids[j],
                "similar_policy_name": policy_names[j],
                "rank": rank,
                "cosine_similarity": float(sims[j]),
            })

    topk_df = pd.DataFrame(results)

    # ---- Save artifacts ----
    embeddings_path = os.path.join(out_dir, "stage8_embeddings.npy")
    sim_matrix_path = os.path.join(out_dir, "stage8_cosine_similarity_matrix.npy")
    topk_path = os.path.join(out_dir, "stage8_top5_similar_policies.csv")

    np.save(embeddings_path, embeddings)
    np.save(sim_matrix_path, sim_matrix)
    topk_df.to_csv(topk_path, index=False)

    # Also save an index mapping for reproducibility
    mapping_df = df[["policy_id", "policy_name", "country", "admin_level"]].copy()
    mapping_df["row_index_in_embeddings"] = np.arange(n)
    mapping_path = os.path.join(out_dir, "stage8_embedding_row_mapping.csv")
    mapping_df.to_csv(mapping_path, index=False)

    # ---- Quick sanity checks ----
    print("\n[INFO] Similarity sanity checks:")
    print(f"- sim_matrix shape: {sim_matrix.shape}")
    print(f"- diag min/max (should be ~1): {np.min(np.diag(sim_matrix)):.6f} / {np.max(np.diag(sim_matrix)):.6f}")
    print(f"- top5 rows saved: {topk_df.shape[0]} (expected {n * TOP_K})")

    # Show a small preview
    print("\n[INFO] Preview top-5 similar policies for first 2 policies (by policy_id order):")
    for pid in policy_ids[:2]:
        preview = topk_df[topk_df["policy_id"] == pid].sort_values("rank").head(TOP_K)
        print(f"\nPolicy {pid}: {preview['policy_name'].iloc[0]}")
        print(preview[["rank", "similar_policy_id", "cosine_similarity", "similar_policy_name"]].to_string(index=False))

    # ---- Markdown report ----
    report_path = os.path.join(out_dir, "stage8_report.md")
    lines = []
    lines.append("# Stage 8 Report — Semantic similarity")
    lines.append("")
    lines.append("## Objective")
    lines.append("Compute semantic similarity between policies using Sentence-BERT embeddings and cosine similarity.")
    lines.append("")
    lines.append("## Input / Output")
    lines.append(f"- **Input (Stage 6 canonical):** `{input_path}`")
    lines.append("")
    lines.append("## Method")
    lines.append(f"- Embedding model: `{MODEL_NAME}`")
    lines.append("- Text field: `policy_text_clean`")
    lines.append("- Embeddings are L2-normalized; cosine similarity computed via cosine_similarity.")
    lines.append(f"- Top-K similar policies per policy: K={TOP_K} (excluding self-match).")
    lines.append("")
    lines.append("## Dataset")
    lines.append(f"- Number of policies embedded: {n}")
    lines.append(f"- Embedding dimensionality: {embeddings.shape[1]}")
    lines.append("")
    lines.append("## Outputs")
    lines.append(f"- Embeddings: `{os.path.basename(embeddings_path)}`")
    lines.append(f"- Cosine similarity matrix: `{os.path.basename(sim_matrix_path)}`")
    lines.append(f"- Top-5 similar policies: `{os.path.basename(topk_path)}`")
    lines.append(f"- Embedding row mapping: `{os.path.basename(mapping_path)}`")
    lines.append("")
    lines.append("## Notes / Limitations")
    lines.append("- Similarity quality depends on text quality and model generalization.")
    lines.append("- Similarity scores are not causal; they provide a retrieval-based signal for later stages.")
    lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n[INFO] Stage 8 artifacts saved:")
    print(f"- Embeddings: {embeddings_path}")
    print(f"- Similarity matrix: {sim_matrix_path}")
    print(f"- Top-5 similar policies: {topk_path}")
    print(f"- Mapping: {mapping_path}")
    print(f"- Report: {report_path}")

if __name__ == "__main__":
    print("[DEBUG] __name__ =", __name__)
    main()
