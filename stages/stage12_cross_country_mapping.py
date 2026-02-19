import re
from pathlib import Path
from datetime import datetime

import pandas as pd
from tabulate import tabulate # type: ignore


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
                ts_str = m.group(1)
                candidates.append((ts_str, p))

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


def pick_column(df: pd.DataFrame, preferred: list[str], required_substrings: list[str] | None = None) -> str:
    cols = list(df.columns)

    for c in preferred:
        if c in cols:
            return c

    if required_substrings:
        for c in cols:
            lc = c.lower()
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
    md.append("")
    md_path.write_text("\n".join(md), encoding="utf-8")


def normalize_country(series: pd.Series) -> pd.Series:
    # light normalization: strip spaces, unify empty
    s = series.astype(str).str.strip()
    s = s.replace({"": "UNKNOWN", "nan": "UNKNOWN", "None": "UNKNOWN"})
    return s


def main():
    project_root = Path(__file__).resolve().parents[1]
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
    # Load
    # -----------------------------
    df9 = pd.read_csv(stage9_csv)
    df10 = pd.read_csv(stage10_csv)

    print(f"[INFO] Loaded Stage 9 shape : {df9.shape}")
    print(f"[INFO] Loaded Stage 10 shape: {df10.shape}")

    # -----------------------------
    # Detect columns (robust)
    # -----------------------------
    pid9 = pick_column(df9, preferred=["policy_id", "policyId", "id"], required_substrings=["policy", "id"])
    pid10 = pick_column(df10, preferred=["policy_id", "policyId", "id"], required_substrings=["policy", "id"])

    country9 = pick_column(df9, preferred=["country"], required_substrings=["country"])
    cluster_col = pick_column(df9, preferred=["cluster_kmeans", "kmeans_cluster", "cluster", "cluster_id"], required_substrings=["cluster"])

    dom_topic_col = pick_column(
        df10,
        preferred=["dominant_topic_id", "dominant_topic", "topic_id", "dominant_topic_idx"],
        required_substrings=["dominant", "topic"]
    )

    # Rename to canonical
    if pid9 != "policy_id":
        df9 = df9.rename(columns={pid9: "policy_id"})
    if pid10 != "policy_id":
        df10 = df10.rename(columns={pid10: "policy_id"})
    if country9 != "country":
        df9 = df9.rename(columns={country9: "country"})
    if cluster_col != "cluster_kmeans":
        df9 = df9.rename(columns={cluster_col: "cluster_kmeans"})
    if dom_topic_col != "dominant_topic_id":
        df10 = df10.rename(columns={dom_topic_col: "dominant_topic_id"})

    df9["country"] = normalize_country(df9["country"])

    # -----------------------------
    # Merge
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
    # Tables: country x cluster/topic
    # -----------------------------
    ct_country_cluster_counts = pd.crosstab(merged["country"], merged["cluster_kmeans"])
    ct_country_cluster_pct = pd.crosstab(merged["country"], merged["cluster_kmeans"], normalize="index") * 100
    ct_country_cluster_pct = ct_country_cluster_pct.round(2)

    ct_country_topic_counts = pd.crosstab(merged["country"], merged["dominant_topic_id"])
    ct_country_topic_pct = pd.crosstab(merged["country"], merged["dominant_topic_id"], normalize="index") * 100
    ct_country_topic_pct = ct_country_topic_pct.round(2)

    # simple counts per country
    country_counts = merged["country"].value_counts().sort_index()
    country_counts_df = country_counts.to_frame(name="n_policies")

    # -----------------------------
    # Save outputs
    # -----------------------------
    out_dir = make_output_dir(outputs_root, stage=12)
    print("[INFO] Output dir:", out_dir)

    merged_path = out_dir / "policies_stage12_with_clusters_topics_country.csv"
    merged.to_csv(merged_path, index=False, encoding="utf-8-sig")

    # Save tables
    country_counts_df.to_csv(out_dir / "stage12_country_counts.csv", encoding="utf-8-sig")
    (out_dir / "stage12_country_counts.md").write_text(
        "## Policies per country (counts)\n\n"
        + tabulate(country_counts_df.reset_index().rename(columns={"index": "country"}),
                   headers="keys", tablefmt="github", showindex=False)
        + "\n",
        encoding="utf-8"
    )

    save_table_csv_and_md(
        ct_country_cluster_counts,
        csv_path=out_dir / "stage12_country_x_cluster_counts.csv",
        md_path=out_dir / "stage12_country_x_cluster_counts.md",
        title="country x cluster_kmeans (counts)"
    )
    save_table_csv_and_md(
        ct_country_cluster_pct,
        csv_path=out_dir / "stage12_country_x_cluster_percentages.csv",
        md_path=out_dir / "stage12_country_x_cluster_percentages.md",
        title="country x cluster_kmeans (row %)"
    )
    save_table_csv_and_md(
        ct_country_topic_counts,
        csv_path=out_dir / "stage12_country_x_topic_counts.csv",
        md_path=out_dir / "stage12_country_x_topic_counts.md",
        title="country x dominant_topic_id (counts)"
    )
    save_table_csv_and_md(
        ct_country_topic_pct,
        csv_path=out_dir / "stage12_country_x_topic_percentages.csv",
        md_path=out_dir / "stage12_country_x_topic_percentages.md",
        title="country x dominant_topic_id (row %)"
    )

    # -----------------------------
    # Report
    # -----------------------------
    report = []
    report.append("# Stage 12 — Cross-country mapping\n")
    report.append("## Inputs (latest auto-detected)\n")
    report.append(f"- Stage 9 dir: `{stage9_dir}`")
    report.append(f"- Stage 10 dir: `{stage10_dir}`\n")

    report.append("## Dataset summary\n")
    report.append(f"- Rows: {len(merged)}")
    report.append(f"- Countries: {merged['country'].nunique()}")
    report.append(f"- Missing dominant_topic_id after merge: {missing_topics}\n")

    report.append("## Policies per country (counts)\n")
    report.append(tabulate(country_counts_df.reset_index().rename(columns={"index": "country"}),
                           headers="keys", tablefmt="github", showindex=False))

    report.append("\n## country x cluster_kmeans (counts)\n")
    report.append(tabulate(ct_country_cluster_counts.reset_index(), headers="keys", tablefmt="github", showindex=False))
    report.append("\n## country x cluster_kmeans (row %)\n")
    report.append(tabulate(ct_country_cluster_pct.reset_index(), headers="keys", tablefmt="github", showindex=False))

    report.append("\n## country x dominant_topic_id (counts)\n")
    report.append(tabulate(ct_country_topic_counts.reset_index(), headers="keys", tablefmt="github", showindex=False))
    report.append("\n## country x dominant_topic_id (row %)\n")
    report.append(tabulate(ct_country_topic_pct.reset_index(), headers="keys", tablefmt="github", showindex=False))

    report.append("\n## Notes / Limitations\n")
    report.append("- This is descriptive mapping (counts/percentages). It does not prove causal differences between countries.\n"
                  "- Topic IDs are model-dependent (NMF) and may change if preprocessing or number of topics changes.\n"
                  "- Cluster IDs are KMeans labels; interpret with representative policies (Stage 16).\n")

    (out_dir / "stage12_report.md").write_text("\n".join(report), encoding="utf-8")

    # Console
    print("\n[OK] Stage 12 completed.")
    print("[OK] Saved merged dataset:", merged_path)
    print("[OK] Saved tables:")
    print(" -", out_dir / "stage12_country_counts.csv")
    print(" -", out_dir / "stage12_country_x_cluster_counts.csv")
    print(" -", out_dir / "stage12_country_x_cluster_percentages.csv")
    print(" -", out_dir / "stage12_country_x_topic_counts.csv")
    print(" -", out_dir / "stage12_country_x_topic_percentages.csv")
    print("[OK] Report:", out_dir / "stage12_report.md")


if __name__ == "__main__":
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 80)
    main()
