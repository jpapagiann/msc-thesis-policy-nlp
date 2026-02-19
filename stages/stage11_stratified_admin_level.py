import os
from pathlib import Path
from datetime import datetime
import re

import pandas as pd
from tabulate import tabulate # type: ignore


# -----------------------------
# Helper: find latest stage dir
# -----------------------------
def find_latest_stage_dir(outputs_root: Path, stage: int) -> Path:
    """
    Finds the latest outputs directory for a given stage:
      outputs/outputs_stage{stage}_YYYYMMDD_HHMMSS/

    Returns:
      Path to latest matching directory.

    Raises:
      FileNotFoundError if none found.
    """
    pattern = re.compile(rf"^outputs_stage{stage}_(\d{{8}}_\d{{6}})$")

    candidates = []
    if not outputs_root.exists():
        raise FileNotFoundError(f"[ERROR] outputs folder not found: {outputs_root}")

    for p in outputs_root.iterdir():
        if p.is_dir():
            m = pattern.match(p.name)
            if m:
                ts_str = m.group(1)  # YYYYMMDD_HHMMSS
                candidates.append((ts_str, p))

    if not candidates:
        raise FileNotFoundError(
            f"[ERROR] No outputs directories found for stage {stage} under: {outputs_root}\n"
            f"Expected pattern: outputs_stage{stage}_YYYYMMDD_HHMMSS"
        )

    # Sort by timestamp string (lexicographic works for YYYYMMDD_HHMMSS)
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def make_output_dir(outputs_root: Path, stage: int) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = outputs_root / f"outputs_stage{stage}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=False)
    return out_dir


def pick_column(df: pd.DataFrame, preferred: list[str], required_substrings: list[str] | None = None) -> str:
    """
    Pick a column name using:
    1) exact match from preferred list
    2) fallback: contains all required_substrings (case-insensitive)
    """
    cols = list(df.columns)

    for c in preferred:
        if c in cols:
            return c

    if required_substrings:
        lowered = {c: c.lower() for c in cols}
        for c in cols:
            lc = lowered[c]
            if all(s.lower() in lc for s in required_substrings):
                return c

    raise KeyError(
        "[ERROR] Could not find expected column.\n"
        f"Available columns: {cols}\n"
        f"Tried preferred={preferred}, required_substrings={required_substrings}"
    )


def save_table_csv_and_md(df: pd.DataFrame, csv_path: Path, md_path: Path, title: str):
    df.to_csv(csv_path, index=True, encoding="utf-8-sig")

    md = []
    md.append(f"## {title}\n")
    md.append(tabulate(df.reset_index(), headers="keys", tablefmt="github", showindex=False))
    md.append("")  # newline

    md_path.write_text("\n".join(md), encoding="utf-8")


def main():
    project_root = Path(__file__).resolve().parents[1]  # Thesis_NLP_Policies/
    outputs_root = project_root / "outputs"

    print("[INFO] Project root:", project_root)
    print("[INFO] Outputs root:", outputs_root)

    # -----------------------------
    # Locate latest inputs
    # -----------------------------
    stage9_dir = find_latest_stage_dir(outputs_root, stage=9)
    stage10_dir = find_latest_stage_dir(outputs_root, stage=10)

    print("[INFO] Latest Stage 9 dir :", stage9_dir)
    print("[INFO] Latest Stage 10 dir:", stage10_dir)

    stage9_csv = stage9_dir / "policies_stage9_with_clusters.csv"
    stage10_csv = stage10_dir / "policies_stage10_with_topics.csv"

    if not stage9_csv.exists():
        raise FileNotFoundError(f"[ERROR] Missing expected file: {stage9_csv}")
    if not stage10_csv.exists():
        raise FileNotFoundError(f"[ERROR] Missing expected file: {stage10_csv}")

    # -----------------------------
    # Load data
    # -----------------------------
    df9 = pd.read_csv(stage9_csv)
    df10 = pd.read_csv(stage10_csv)

    print(f"[INFO] Loaded Stage 9 shape : {df9.shape}")
    print(f"[INFO] Loaded Stage 10 shape: {df10.shape}")

    # -----------------------------
    # Column detection (robust)
    # -----------------------------
    policy_id_col_9 = pick_column(df9, preferred=["policy_id", "policyId", "id"], required_substrings=["policy", "id"])
    policy_id_col_10 = pick_column(df10, preferred=["policy_id", "policyId", "id"], required_substrings=["policy", "id"])

    admin_col_9 = pick_column(df9, preferred=["admin_level", "adminLevel"], required_substrings=["admin"])
    admin_col_10 = None
    if "admin_level" in df10.columns:
        admin_col_10 = "admin_level"

    cluster_col = pick_column(
        df9,
        preferred=["cluster_kmeans", "kmeans_cluster", "cluster", "cluster_id"],
        required_substrings=["cluster"]
    )

    dominant_topic_col = pick_column(
        df10,
        preferred=["dominant_topic_id", "dominant_topic", "topic_id", "dominant_topic_idx"],
        required_substrings=["dominant", "topic"]
    )

    # Normalize key column name
    if policy_id_col_9 != "policy_id":
        df9 = df9.rename(columns={policy_id_col_9: "policy_id"})
    if policy_id_col_10 != "policy_id":
        df10 = df10.rename(columns={policy_id_col_10: "policy_id"})

    # Prefer admin_level from Stage 9 (since Stage 11 is "by admin_level" + Stage 9 file surely includes it)
    if admin_col_9 != "admin_level":
        df9 = df9.rename(columns={admin_col_9: "admin_level"})
    elif admin_col_10 and admin_col_10 == "admin_level":
        pass

    # Rename cluster/topic to canonical names
    if cluster_col != "cluster_kmeans":
        df9 = df9.rename(columns={cluster_col: "cluster_kmeans"})
    if dominant_topic_col != "dominant_topic_id":
        df10 = df10.rename(columns={dominant_topic_col: "dominant_topic_id"})

    # -----------------------------
    # Merge (policy_id)
    # -----------------------------
    merged = df9.merge(
        df10[["policy_id", "dominant_topic_id"]],
        on="policy_id",
        how="left",
        validate="one_to_one"
    )

    missing_topics = int(merged["dominant_topic_id"].isna().sum())
    if missing_topics > 0:
        print(f"[WARN] Missing dominant_topic_id after merge: {missing_topics} rows")
    else:
        print("[INFO] Merge OK: dominant_topic_id present for all rows")

    # -----------------------------
    # Crosstabs: counts & percentages
    # -----------------------------
    # admin_level x cluster_kmeans
    ct_cluster_counts = pd.crosstab(merged["admin_level"], merged["cluster_kmeans"])
    ct_cluster_pct = pd.crosstab(merged["admin_level"], merged["cluster_kmeans"], normalize="index") * 100
    ct_cluster_pct = ct_cluster_pct.round(2)

    # admin_level x dominant_topic_id
    ct_topic_counts = pd.crosstab(merged["admin_level"], merged["dominant_topic_id"])
    ct_topic_pct = pd.crosstab(merged["admin_level"], merged["dominant_topic_id"], normalize="index") * 100
    ct_topic_pct = ct_topic_pct.round(2)

    # -----------------------------
    # Save outputs
    # -----------------------------
    out_dir = make_output_dir(outputs_root, stage=11)
    print("[INFO] Output dir:", out_dir)

    merged_path = out_dir / "policies_stage11_with_clusters_topics.csv"
    merged.to_csv(merged_path, index=False, encoding="utf-8-sig")

    # Save CSV + MD for each table
    save_table_csv_and_md(
        ct_cluster_counts,
        csv_path=out_dir / "stage11_admin_level_x_cluster_counts.csv",
        md_path=out_dir / "stage11_admin_level_x_cluster_counts.md",
        title="admin_level x cluster_kmeans (counts)"
    )
    save_table_csv_and_md(
        ct_cluster_pct,
        csv_path=out_dir / "stage11_admin_level_x_cluster_percentages.csv",
        md_path=out_dir / "stage11_admin_level_x_cluster_percentages.md",
        title="admin_level x cluster_kmeans (row %)"
    )
    save_table_csv_and_md(
        ct_topic_counts,
        csv_path=out_dir / "stage11_admin_level_x_topic_counts.csv",
        md_path=out_dir / "stage11_admin_level_x_topic_counts.md",
        title="admin_level x dominant_topic_id (counts)"
    )
    save_table_csv_and_md(
        ct_topic_pct,
        csv_path=out_dir / "stage11_admin_level_x_topic_percentages.csv",
        md_path=out_dir / "stage11_admin_level_x_topic_percentages.md",
        title="admin_level x dominant_topic_id (row %)"
    )

    # Report
    report_lines = []
    report_lines.append("# Stage 11 — Stratified analysis by admin_level\n")
    report_lines.append("## Inputs (latest auto-detected)\n")
    report_lines.append(f"- Stage 9 dir: `{stage9_dir}`")
    report_lines.append(f"- Stage 10 dir: `{stage10_dir}`\n")
    report_lines.append("## Key results\n")
    report_lines.append(f"- Merged rows: {len(merged)}")
    report_lines.append(f"- Unique admin_level values: {merged['admin_level'].nunique()}")
    report_lines.append(f"- Missing dominant_topic_id after merge: {missing_topics}\n")

    report_lines.append("## admin_level x cluster_kmeans (counts)\n")
    report_lines.append(tabulate(ct_cluster_counts.reset_index(), headers="keys", tablefmt="github", showindex=False))
    report_lines.append("\n## admin_level x cluster_kmeans (row %)\n")
    report_lines.append(tabulate(ct_cluster_pct.reset_index(), headers="keys", tablefmt="github", showindex=False))

    report_lines.append("\n## admin_level x dominant_topic_id (counts)\n")
    report_lines.append(tabulate(ct_topic_counts.reset_index(), headers="keys", tablefmt="github", showindex=False))
    report_lines.append("\n## admin_level x dominant_topic_id (row %)\n")
    report_lines.append(tabulate(ct_topic_pct.reset_index(), headers="keys", tablefmt="github", showindex=False))

    (out_dir / "stage11_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    # Console prints (clear)
    print("\n[OK] Stage 11 completed.")
    print("[OK] Saved merged dataset:", merged_path)
    print("[OK] Saved tables:")
    print(" -", out_dir / "stage11_admin_level_x_cluster_counts.csv")
    print(" -", out_dir / "stage11_admin_level_x_cluster_percentages.csv")
    print(" -", out_dir / "stage11_admin_level_x_topic_counts.csv")
    print(" -", out_dir / "stage11_admin_level_x_topic_percentages.csv")
    print("[OK] Report:", out_dir / "stage11_report.md")


if __name__ == "__main__":
    # Make pandas prints predictable (optional)
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 50)
    main()
