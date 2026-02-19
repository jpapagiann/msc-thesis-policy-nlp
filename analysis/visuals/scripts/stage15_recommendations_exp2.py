import re
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from tabulate import tabulate  # type: ignore


# -----------------------------
# Helper: find latest stage dir
# -----------------------------
def find_latest_stage_dir(outputs_root: Path, stage: int) -> Path:
    pattern = re.compile(rf"^outputs_stage{stage}_(\d{{8}}_\d{{6}})$")
    candidates = []
    if not outputs_root.exists():
        raise FileNotFoundError(f"[ERROR] outputs folder not found: {outputs_root}")

    for p in outputs_root.iterdir():
        if p.is_dir():
            m = pattern.match(p.name)
            if m:
                candidates.append((m.group(1), p))

    if not candidates:
        raise FileNotFoundError(
            f"[ERROR] No outputs directories found for stage {stage} under: {outputs_root}\n"
            f"Expected pattern: outputs_stage{stage}_YYYYMMDD_HHMMSS"
        )

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def make_output_dir(outputs_root: Path, stage: int) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = outputs_root / f"outputs_stage{stage}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=False)
    return out_dir


def safe_int(x):
    try:
        return int(x)
    except Exception:
        return None


def load_row_mapping(mapping_csv: Path) -> pd.DataFrame:
    """
    Loads Stage 8 mapping file and returns a dataframe with:
      - row_index (int)
      - policy_id (int)
    Accepts multiple possible row-index column names, including:
      row_index_in_embeddings
    """
    df = pd.read_csv(mapping_csv)

    # normalize names
    df.columns = [c.strip().lower() for c in df.columns]

    if "policy_id" not in df.columns:
        raise KeyError(f"[ERROR] mapping file missing 'policy_id'. Columns: {df.columns.tolist()}")

    # detect row index column
    if "row_index" in df.columns:
        row_col = "row_index"
    elif "row_index_in_embeddings" in df.columns:
        row_col = "row_index_in_embeddings"
    elif "row" in df.columns:
        row_col = "row"
    elif "idx" in df.columns:
        row_col = "idx"
    elif "index" in df.columns:
        row_col = "index"
    else:
        raise KeyError(
            f"[ERROR] mapping file missing row index column. Columns: {df.columns.tolist()}\n"
            "Expected one of: row_index, row_index_in_embeddings, row, idx, index"
        )

    df = df.rename(columns={row_col: "row_index"})

    # cast
    df["row_index"] = df["row_index"].apply(safe_int)
    df["policy_id"] = df["policy_id"].apply(safe_int)

    if df["row_index"].isna().any():
        raise ValueError("[ERROR] mapping row_index has non-integer values.")
    if df["policy_id"].isna().any():
        raise ValueError("[ERROR] mapping policy_id has non-integer values.")

    return df[["row_index", "policy_id"]]


def main():
    # -----------------------------
    # USER CONFIG (edit only here if you want)
    # -----------------------------
    QUERY_POLICY_ID = 12
    TOP_N = 10

    FILTER_MUNICIPAL_ONLY = True
    EXCLUDE_SAME_COUNTRY = True
    TARGET_COUNTRY = ""  # e.g. "Greece" (leave "" to ignore)

    # -----------------------------
    # Paths & load latest inputs
    # -----------------------------
    project_root = Path(__file__).resolve().parents[3]
    outputs_root = project_root / "outputs"

    print("[INFO] Project root:", project_root)
    print("[INFO] Outputs root:", outputs_root)

    stage8_dir = find_latest_stage_dir(outputs_root, stage=8)
    stage6_dir = find_latest_stage_dir(outputs_root, stage=6)

    print("[INFO] Latest Stage 8 dir:", stage8_dir)
    print("[INFO] Latest Stage 6 dir:", stage6_dir)

    sim_path = stage8_dir / "stage8_cosine_similarity_matrix.npy"
    mapping_path = stage8_dir / "stage8_embedding_row_mapping.csv"
    if not sim_path.exists():
        raise FileNotFoundError(f"[ERROR] Missing: {sim_path}")
    if not mapping_path.exists():
        raise FileNotFoundError(f"[ERROR] Missing: {mapping_path}")

    stage6_csv = stage6_dir / "policies_stage6_with_clean_text.csv"
    if not stage6_csv.exists():
        raise FileNotFoundError(f"[ERROR] Missing: {stage6_csv}")

    # -----------------------------
    # Load data
    # -----------------------------
    sim = np.load(sim_path)
    mapping = load_row_mapping(mapping_path)
    df_meta = pd.read_csv(stage6_csv)

    required_cols = ["policy_id", "policy_name", "country", "admin_level", "Municipality", "Policy_type", "Link"]
    missing = [c for c in required_cols if c not in df_meta.columns]
    if missing:
        raise KeyError(f"[ERROR] Stage 6 file missing columns: {missing}\nAvailable: {df_meta.columns.tolist()}")

    # cast policy_id to int
    df_meta["policy_id"] = df_meta["policy_id"].apply(safe_int)
    if df_meta["policy_id"].isna().any():
        raise ValueError("[ERROR] Stage 6 policy_id contains non-integer values.")

    # -----------------------------
    # Find query row index
    # -----------------------------
    query_id = int(QUERY_POLICY_ID)

    row_match = mapping[mapping["policy_id"] == query_id]
    if row_match.empty:
        raise ValueError(f"[ERROR] QUERY_POLICY_ID={query_id} not found in Stage 8 mapping.")

    query_row = int(row_match["row_index"].iloc[0])

    qmeta_df = df_meta[df_meta["policy_id"] == query_id]
    if qmeta_df.empty:
        raise ValueError(f"[ERROR] QUERY_POLICY_ID={query_id} not found in Stage 6 metadata.")
    qmeta = qmeta_df.iloc[0].to_dict()

    print(f"[INFO] Query policy_id: {query_id}")
    print(f"[INFO] Query policy_name: {qmeta.get('policy_name')}")
    print(f"[INFO] Query country: {qmeta.get('country')}")
    print(f"[INFO] Query admin_level: {qmeta.get('admin_level')}")

    # -----------------------------
    # Similarity retrieval
    # -----------------------------
    if query_row < 0 or query_row >= sim.shape[0]:
        raise IndexError(f"[ERROR] query_row {query_row} out of bounds for similarity matrix shape {sim.shape}")

    sims = sim[query_row].copy()

    candidates = mapping.copy()
    candidates["similarity"] = sims[candidates["row_index"].values]

    # remove self
    candidates = candidates[candidates["policy_id"] != query_id]

    # merge metadata
    recs = candidates.merge(
        df_meta[required_cols],
        on="policy_id",
        how="left",
        validate="many_to_one"
    )

    # -----------------------------
    # Filters
    # -----------------------------
    if FILTER_MUNICIPAL_ONLY:
        recs = recs[recs["admin_level"].astype(str).str.strip().str.lower().isin(["municipal", "municipality"])]

    if EXCLUDE_SAME_COUNTRY:
        recs = recs[recs["country"] != qmeta.get("country")]

    if TARGET_COUNTRY.strip():
        recs = recs[recs["country"] == TARGET_COUNTRY.strip()]

    recs = recs.sort_values("similarity", ascending=False).head(TOP_N)
    
        # -----------------------------
    # Safety fallback: avoid empty results
    # -----------------------------
    if recs.empty:
        print("[WARN] No results after filters. Relaxing EXCLUDE_SAME_COUNTRY...")
        recs = candidates.merge(
            df_meta[required_cols],
            on="policy_id",
            how="left",
            validate="many_to_one"
        )

        # re-apply filters but allow same country
        if FILTER_MUNICIPAL_ONLY:
            recs = recs[recs["admin_level"].astype(str).str.strip().str.lower().isin(["municipal", "municipality"])]

        if TARGET_COUNTRY.strip():
            recs = recs[recs["country"] == TARGET_COUNTRY.strip()]

    # query context
    recs.insert(0, "query_policy_id", query_id)
    recs.insert(1, "query_policy_name", qmeta.get("policy_name"))
    recs.insert(2, "query_country", qmeta.get("country"))
    recs.insert(3, "query_admin_level", qmeta.get("admin_level"))

    # -----------------------------
    # Save outputs
    # -----------------------------
    out_dir = make_output_dir(outputs_root, stage=15)
    print("[INFO] Output dir:", out_dir)

    csv_out = out_dir / f"stage15_recommendations_for_policy_{query_id}.csv"
    md_out = out_dir / f"stage15_recommendations_for_policy_{query_id}.md"
    report_out = out_dir / "stage15_report.md"

    recs.to_csv(csv_out, index=False, encoding="utf-8-sig")

    # markdown recommendations
    md_lines = []
    md_lines.append(f"# Stage 15 — Recommendations for policy_id={query_id}\n")
    md_lines.append("## Query policy\n")
    md_lines.append(f"- policy_id: **{query_id}**")
    md_lines.append(f"- policy_name: **{qmeta.get('policy_name')}**")
    md_lines.append(f"- country: **{qmeta.get('country')}**")
    md_lines.append(f"- admin_level: **{qmeta.get('admin_level')}**\n")

    md_lines.append("## Filters\n")
    md_lines.append(f"- FILTER_MUNICIPAL_ONLY: `{FILTER_MUNICIPAL_ONLY}`")
    md_lines.append(f"- EXCLUDE_SAME_COUNTRY: `{EXCLUDE_SAME_COUNTRY}`")
    md_lines.append(f"- TARGET_COUNTRY: `{TARGET_COUNTRY}`\n")

    show_cols = ["policy_id", "policy_name", "country", "admin_level", "Municipality", "Policy_type", "similarity", "Link"]
    recs_show = recs[show_cols].copy()
    recs_show["similarity"] = recs_show["similarity"].round(4)

    md_lines.append("## Top recommendations\n")
    md_lines.append(tabulate(recs_show, headers="keys", tablefmt="github", showindex=False))
    md_lines.append("")
    md_out.write_text("\n".join(md_lines), encoding="utf-8")

    # report
    report = []
    report.append("# Stage 15 — Policy recommendation prototype (case-based retrieval)\n")
    report.append("## Inputs (latest auto-detected)\n")
    report.append(f"- Stage 8 dir: `{stage8_dir}`")
    report.append(f"- Stage 6 dir: `{stage6_dir}`\n")

    report.append("## Configuration\n")
    report.append(f"- QUERY_POLICY_ID: {query_id}")
    report.append(f"- TOP_N: {TOP_N}")
    report.append(f"- FILTER_MUNICIPAL_ONLY: {FILTER_MUNICIPAL_ONLY}")
    report.append(f"- EXCLUDE_SAME_COUNTRY: {EXCLUDE_SAME_COUNTRY}")
    report.append(f"- TARGET_COUNTRY: {TARGET_COUNTRY}\n")

    report.append("## Notes / Limitations\n")
    report.append(
        "- Retrieval baseline using Sentence-BERT embeddings + cosine similarity.\n"
        "- Similarity suggests textual similarity, not feasibility/eligibility/legal compatibility.\n"
        "- Explainability is addressed in Stage 16.\n"
    )

    report_out.write_text("\n".join(report), encoding="utf-8")

    print("\n[OK] Stage 15 completed.")
    print("[OK] Saved CSV:", csv_out)
    print("[OK] Saved MD:", md_out)
    print("[OK] Report:", report_out)
    print("\n[INFO] Tip: Edit QUERY_POLICY_ID at top of the script to test different queries.")


if __name__ == "__main__":
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 80)
    main()
