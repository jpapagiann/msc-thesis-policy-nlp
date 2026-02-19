import os
from datetime import datetime
import pandas as pd

# -----------------------------
# Stage 1: Data loading & initial profiling
# -----------------------------
STAGE = 1
RANDOM_STATE = 42  # consistent seed across stages where relevant (not used here)

DATA_PATH = "data/policies.csv"
CSV_ENCODING = "utf-8-sig"
CSV_SEP = ";"          # matches your current export
CSV_ENGINE = "python"  # tolerant for Excel-style CSV

def make_output_dir(stage: int) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("outputs", f"outputs_stage{stage}_{ts}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

def md_table(df_small: pd.DataFrame, max_rows: int = 30) -> str:
    if df_small.shape[0] > max_rows:
        df_small = df_small.head(max_rows).copy()
    return df_small.to_markdown(index=False)

def main():
    out_dir = make_output_dir(STAGE)
    print(f"[INFO] Stage {STAGE} started.")
    print(f"[INFO] Output directory: {out_dir}")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"[ERROR] '{DATA_PATH}' not found. "
            "Ensure policies.csv exists in the data/ folder."
        )

    # ---- Load dataset ----
    df = pd.read_csv(
        DATA_PATH,
        encoding=CSV_ENCODING,
        sep=CSV_SEP,
        engine=CSV_ENGINE
    )

    print(f"[INFO] Loaded dataset shape: {df.shape}")
    print(f"[INFO] Columns ({len(df.columns)}): {list(df.columns)}")

    n_rows, n_cols = df.shape

    # ---- Dtypes ----
    dtypes_df = (
        df.dtypes.astype(str)
          .reset_index()
          .rename(columns={"index": "column", 0: "dtype"})
    )

    # ---- Missingness ----
    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / max(n_rows, 1) * 100).round(2)
    missing_df = (
        pd.DataFrame({"missing_count": missing_counts, "missing_pct": missing_pct})
          .reset_index()
          .rename(columns={"index": "column"})
          .sort_values(["missing_count", "column"], ascending=[False, True])
    )

    print("\n[INFO] Top columns by missing values:")
    print(missing_df.head(15).to_string(index=False))

    # ---- Save artifacts ----
    dtypes_path = os.path.join(out_dir, "stage1_dtypes.csv")
    missing_path = os.path.join(out_dir, "stage1_missingness.csv")
    report_path = os.path.join(out_dir, "stage1_report.md")

    dtypes_df.to_csv(dtypes_path, index=False)
    missing_df.to_csv(missing_path, index=False)

    # ---- Save canonical dataset for downstream stages ----
    stage1_dataset_path = os.path.join(out_dir, "policies_stage1_loaded.csv")
    df.to_csv(stage1_dataset_path, index=False)

    if not os.path.exists(stage1_dataset_path) or os.path.getsize(stage1_dataset_path) == 0:
        raise RuntimeError(f"[ERROR] Failed to write Stage 1 dataset: {stage1_dataset_path}")

    # ---- Markdown report ----
    lines = []
    lines.append(f"# Stage {STAGE} Report — Data loading & initial profiling")
    lines.append("")
    lines.append("## Dataset")
    lines.append(f"- **Input file:** `{DATA_PATH}`")
    lines.append(f"- **Rows:** {n_rows}")
    lines.append(f"- **Columns:** {n_cols}")
    lines.append("")
    lines.append("## Columns")
    lines.append("```text")
    lines.append(", ".join(list(df.columns)))
    lines.append("```")
    lines.append("")
    lines.append("## Data types (per column)")
    lines.append(f"- Saved as: `{os.path.basename(dtypes_path)}`")
    lines.append("")
    lines.append(md_table(dtypes_df, max_rows=60))
    lines.append("")
    lines.append("## Missing values")
    lines.append(f"- Saved as: `{os.path.basename(missing_path)}`")
    lines.append("")
    lines.append("Top columns by missingness:")
    lines.append("")
    lines.append(md_table(missing_df, max_rows=30))
    lines.append("")
    lines.append("## Canonical export for downstream stages")
    lines.append("- Downstream stages must load the Stage 1 exported dataset to avoid CSV parsing inconsistencies.")
    lines.append(f"- Saved as: `{os.path.basename(stage1_dataset_path)}`")
    lines.append("")
    lines.append("## Notes")
    lines.append("- No data cleaning is performed in Stage 1; this stage is diagnostic only.")
    lines.append("- Missing value handling will be performed in Stage 2 under the rule: NaN → '' for text fields only.")
    lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n[INFO] Stage 1 artifacts saved:")
    print(f"- Dtypes: {dtypes_path}")
    print(f"- Missingness: {missing_path}")
    print(f"- Report: {report_path}")
    print(f"- Stage 1 dataset (canonical): {stage1_dataset_path}")

if __name__ == "__main__":
    main()
