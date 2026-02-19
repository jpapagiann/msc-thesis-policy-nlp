import os
from datetime import datetime
import pandas as pd
import difflib

# -----------------------------
# Stage 3: Uniqueness & duplicates (diagnostic only)
# - Check uniqueness of policy_id
# - Identify exact duplicates (policy_name, case-insensitive)
# - Identify near-duplicate title candidates (difflib heuristic)
# - No automatic deletions
# -----------------------------
STAGE = 3
RANDOM_STATE = 42  # consistent seed across stages where relevant (not used here)

SIM_THRESHOLD = 0.92  # conservative threshold for near-duplicate titles
MAX_COMPARISONS = 30000  # safety cap (n=153, so this is plenty)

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

    # ---- Locate Stage 2 canonical dataset ----
    stage2_dir = find_latest_stage_dir(stage=2)
    if stage2_dir is None:
        raise FileNotFoundError(
            "[ERROR] No Stage 2 output directory found under outputs/.\n"
            "Run: python stages/stage2_missing.py"
        )

    input_path = os.path.join(stage2_dir, "policies_stage2_missing_handled.csv")
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"[ERROR] Stage 2 canonical dataset not found at:\n{input_path}"
        )

    print(f"[INFO] Using Stage 2 input: {input_path}")

    df = pd.read_csv(input_path)
    print(f"[INFO] Loaded dataset shape: {df.shape}")
    print(f"[INFO] Columns ({len(df.columns)}): {list(df.columns)}")

    # ---- Basic required columns ----
    required_cols = ["policy_id", "policy_name"]
    missing_required = [c for c in required_cols if c not in df.columns]
    if missing_required:
        raise ValueError(f"[ERROR] Missing required columns: {missing_required}")

    n_rows = len(df)

    # -----------------------------
    # 1) policy_id uniqueness
    # -----------------------------
    n_unique_ids = df["policy_id"].nunique(dropna=False)
    dup_id_mask = df["policy_id"].duplicated(keep=False)  # flag all duplicates
    dup_ids_df = df.loc[dup_id_mask].sort_values("policy_id").copy()

    print("\n[INFO] policy_id uniqueness check:")
    print(f"- Rows: {n_rows}")
    print(f"- Unique policy_id: {n_unique_ids}")
    print(f"- Duplicate policy_id rows: {dup_ids_df.shape[0]}")

    dup_ids_path = os.path.join(out_dir, "stage3_duplicates_by_policy_id.csv")
    dup_ids_df.to_csv(dup_ids_path, index=False)
    print(f"[INFO] Saved: {dup_ids_path}")

    # -----------------------------
    # 2) Exact duplicates by policy_name (case-insensitive)
    # -----------------------------
    name_norm = (
        df["policy_name"].astype(str)
          .fillna("")
          .str.strip()
          .str.lower()
    )

    dup_name_mask = name_norm.duplicated(keep=False) & (name_norm != "")
    dup_names_df = df.loc[dup_name_mask].copy()
    dup_names_df["policy_name_normalized"] = name_norm.loc[dup_name_mask].values
    dup_names_df = dup_names_df.sort_values("policy_name_normalized")

    print("\n[INFO] Exact duplicate policy_name (case-insensitive) check:")
    print(f"- Duplicate name rows: {dup_names_df.shape[0]}")

    dup_names_path = os.path.join(out_dir, "stage3_duplicates_by_policy_name_exact.csv")
    dup_names_df.to_csv(dup_names_path, index=False)
    print(f"[INFO] Saved: {dup_names_path}")

    # -----------------------------
    # 3) Near-duplicate title candidates (heuristic)
    # -----------------------------
    names = df["policy_name"].astype(str).fillna("").tolist()
    ids = df["policy_id"].tolist()

    pairs = []
    comparisons = 0
    n = len(names)

    for i in range(n):
        for j in range(i + 1, n):
            comparisons += 1
            if comparisons > MAX_COMPARISONS:
                break

            a = names[i].strip().lower()
            b = names[j].strip().lower()
            if not a or not b:
                continue

            ratio = difflib.SequenceMatcher(None, a, b).ratio()
            if ratio >= SIM_THRESHOLD:
                pairs.append({
                    "policy_id_a": ids[i],
                    "policy_id_b": ids[j],
                    "policy_name_a": names[i],
                    "policy_name_b": names[j],
                    "title_similarity_ratio": round(ratio, 4),
                })

    near_dups_df = pd.DataFrame(pairs).sort_values("title_similarity_ratio", ascending=False)

    print("\n[INFO] Near-duplicate title candidates:")
    print(f"- Similarity threshold: {SIM_THRESHOLD}")
    print(f"- Candidates found: {near_dups_df.shape[0]}")

    near_dups_path = os.path.join(out_dir, "stage3_near_duplicate_title_candidates.csv")
    near_dups_df.to_csv(near_dups_path, index=False)
    print(f"[INFO] Saved: {near_dups_path}")

    # -----------------------------
    # Report (Markdown)
    # -----------------------------
    report_path = os.path.join(out_dir, "stage3_report.md")
    lines = []
    lines.append("# Stage 3 Report — Uniqueness & duplicates")
    lines.append("")
    lines.append("## Input / Output")
    lines.append(f"- **Input (Stage 2 canonical):** `{input_path}`")
    lines.append("")
    lines.append("## policy_id uniqueness")
    lines.append(f"- Rows: {n_rows}")
    lines.append(f"- Unique policy_id: {n_unique_ids}")
    lines.append(f"- Duplicate policy_id rows: {dup_ids_df.shape[0]}")
    lines.append(f"- File: `{os.path.basename(dup_ids_path)}`")
    lines.append("")
    lines.append("## Exact duplicates by policy_name (case-insensitive)")
    lines.append(f"- Duplicate name rows: {dup_names_df.shape[0]}")
    lines.append(f"- File: `{os.path.basename(dup_names_path)}`")
    lines.append("")
    lines.append("## Near-duplicate title candidates (heuristic)")
    lines.append("- Method: difflib.SequenceMatcher on lowercased, stripped policy_name.")
    lines.append(f"- Similarity threshold: {SIM_THRESHOLD}")
    lines.append(f"- Candidate pairs: {near_dups_df.shape[0]}")
    lines.append(f"- File: `{os.path.basename(near_dups_path)}`")
    lines.append("")
    lines.append("## Notes")
    lines.append("- No rows were removed or modified in Stage 3 (diagnostic stage).")
    lines.append("- Semantic similarity across full texts is handled later in Stage 8.")
    lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n[INFO] Report saved: {report_path}")

    print("\n[INFO] Stage 3 artifacts saved:")
    print(f"- Duplicates by policy_id: {dup_ids_path}")
    print(f"- Duplicates by policy_name: {dup_names_path}")
    print(f"- Near-duplicate candidates: {near_dups_path}")
    print(f"- Report: {report_path}")

if __name__ == "__main__":
    main()
