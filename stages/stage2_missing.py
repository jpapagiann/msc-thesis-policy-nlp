import os
from datetime import datetime
import pandas as pd

# -----------------------------
# Stage 2: Missing values handling
# Rules:
# - No artificial imputation
# - NaN -> '' ONLY for text fields (object dtype)
# - Produce missingness tables (before/after)
# - Save canonical dataset for downstream stages
# -----------------------------
STAGE = 2
RANDOM_STATE = 42  # consistent seed across stages where relevant (not used here)

def make_output_dir(stage: int) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("outputs", f"outputs_stage{stage}_{ts}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

def find_latest_stage_dir(stage: int) -> str | None:
    """
    Return the latest outputs_stage{stage}_* directory inside outputs/.
    Assumes lexicographic order matches chronological order (YYYYMMDD_HHMMSS).
    """
    base = "outputs"
    if not os.path.exists(base):
        return None

    prefix = f"outputs_stage{stage}_"
    candidates = [d for d in os.listdir(base) if d.startswith(prefix)]
    if not candidates:
        return None

    candidates.sort()  # oldest -> newest
    return os.path.join(base, candidates[-1])

def missingness_table(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    miss = df.isna().sum()
    pct = (miss / max(n, 1) * 100).round(2)
    out = (
        pd.DataFrame({"missing_count": miss, "missing_pct": pct})
          .reset_index()
          .rename(columns={"index": "column"})
          .sort_values(["missing_count", "column"], ascending=[False, True])
    )
    return out

def main():
    out_dir = make_output_dir(STAGE)
    print(f"[INFO] Stage {STAGE} started.")
    print(f"[INFO] Output directory: {out_dir}")

    # ---- Locate Stage 1 canonical dataset ----
    stage1_dir = find_latest_stage_dir(stage=1)
    if stage1_dir is None:
        raise FileNotFoundError(
            "[ERROR] No Stage 1 output directory found under outputs/.\n"
            "Run: python stages/stage1_profiling.py"
        )

    input_path = os.path.join(stage1_dir, "policies_stage1_loaded.csv")
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"[ERROR] Stage 1 canonical dataset not found at:\n{input_path}\n"
            "Ensure Stage 1 completed successfully and produced policies_stage1_loaded.csv."
        )

    print(f"[INFO] Using Stage 1 input: {input_path}")

    # ---- Load dataset ----
    df = pd.read_csv(input_path)
    print(f"[INFO] Loaded dataset shape: {df.shape}")
    print(f"[INFO] Columns ({len(df.columns)}): {list(df.columns)}")

    # ---- Identify text fields ----
    text_fields = [c for c in df.columns if df[c].dtype == "object"]
    print(f"[INFO] Text fields detected ({len(text_fields)}): {text_fields}")

    # ---- Missingness BEFORE ----
    miss_before = missingness_table(df)
    print("\n[INFO] Top columns by missingness BEFORE:")
    print(miss_before.head(15).to_string(index=False))

    # ---- Apply rule: NaN -> '' for text only ----
    df_stage2 = df.copy()
    df_stage2[text_fields] = df_stage2[text_fields].fillna("")

    # ---- Missingness AFTER ----
    miss_after = missingness_table(df_stage2)
    print("\n[INFO] Top columns by missingness AFTER:")
    print(miss_after.head(15).to_string(index=False))

    # ---- Replacement summary (audit trail) ----
    changed_cols = []
    for c in text_fields:
        before_nan = int(df[c].isna().sum())
        after_nan = int(df_stage2[c].isna().sum())
        if before_nan != after_nan:
            changed_cols.append((c, before_nan, after_nan))

    changes_df = pd.DataFrame(changed_cols, columns=["column", "missing_before", "missing_after"])

    if len(changes_df) == 0:
        print("\n[INFO] No NaNs detected in text fields — no replacements needed.")
    else:
        print("\n[INFO] NaN->'' replacements applied to these text columns:")
        print(changes_df.to_string(index=False))

    # ---- Save artifacts ----
    dataset_out = os.path.join(out_dir, "policies_stage2_missing_handled.csv")
    miss_before_path = os.path.join(out_dir, "stage2_missingness_before.csv")
    miss_after_path = os.path.join(out_dir, "stage2_missingness_after.csv")
    changes_path = os.path.join(out_dir, "stage2_text_nan_replaced_summary.csv")
    report_path = os.path.join(out_dir, "stage2_report.md")

    df_stage2.to_csv(dataset_out, index=False)
    miss_before.to_csv(miss_before_path, index=False)
    miss_after.to_csv(miss_after_path, index=False)
    changes_df.to_csv(changes_path, index=False)

    # ---- Markdown report ----
    lines = []
    lines.append("# Stage 2 Report — Missing values handling")
    lines.append("")
    lines.append("## Rule applied")
    lines.append("- No artificial imputation was performed.")
    lines.append("- For **text fields only** (object dtype), missing values were converted: **NaN → ''**.")
    lines.append("")
    lines.append("## Input / Output")
    lines.append(f"- **Input (Stage 1 canonical):** `{input_path}`")
    lines.append(f"- **Output dataset:** `policies_stage2_missing_handled.csv`")
    lines.append("")
    lines.append("## Text fields detected")
    lines.append("```text")
    lines.append(", ".join(text_fields))
    lines.append("```")
    lines.append("")
    lines.append("## Missingness (before)")
    lines.append(miss_before.head(30).to_markdown(index=False))
    lines.append("")
    lines.append("## Missingness (after)")
    lines.append(miss_after.head(30).to_markdown(index=False))
    lines.append("")
    lines.append("## Columns affected by NaN→''")
    if len(changes_df) == 0:
        lines.append("_No text columns contained NaN values in the Stage 1 canonical export._")
    else:
        lines.append(changes_df.to_markdown(index=False))
    lines.append("")
    lines.append("## Notes")
    lines.append("- Stage 2 standardizes missing-text handling for downstream NLP steps.")
    lines.append("- No columns were removed in this stage.")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n[INFO] Stage 2 artifacts saved:")
    print(f"- Dataset (canonical): {dataset_out}")
    print(f"- Missingness BEFORE: {miss_before_path}")
    print(f"- Missingness AFTER: {miss_after_path}")
    print(f"- Replacement summary: {changes_path}")
    print(f"- Report: {report_path}")

if __name__ == "__main__":
    main()
