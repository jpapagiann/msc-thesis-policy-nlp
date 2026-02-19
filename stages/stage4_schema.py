import os
from datetime import datetime
import pandas as pd

# -----------------------------
# Stage 4: Metadata vs text separation
# - Explicitly define metadata_columns and textual_columns
# - Validate existence, non-overlap, and full coverage
# - Save schema snapshot + report
# -----------------------------
STAGE = 4
RANDOM_STATE = 42  # not used here; kept for consistency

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

    # ---- Load Stage 2 canonical dataset (Stage 3 is diagnostic-only) ----
    stage2_dir = find_latest_stage_dir(stage=2)
    if stage2_dir is None:
        raise FileNotFoundError(
            "[ERROR] No Stage 2 output directory found under outputs/.\n"
            "Run: python stages/stage2_missing.py"
        )

    input_path = os.path.join(stage2_dir, "policies_stage2_missing_handled.csv")
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"[ERROR] Stage 2 canonical dataset not found at:\n{input_path}")

    print(f"[INFO] Using Stage 2 input: {input_path}")

    df = pd.read_csv(input_path)
    print(f"[INFO] Loaded dataset shape: {df.shape}")
    print(f"[INFO] Columns ({len(df.columns)}): {list(df.columns)}")

    # -----------------------------
    # Explicit schema definition
    # -----------------------------
    metadata_columns = [
        "policy_id",
        "policy_name",
        "country",
        "admin_level",
        "Municipality",
        "Policy_type",
        "Link",
    ]

    textual_columns = [
        "Description",
        "Program_Overview",
        "Benefits_Included",
        "Eligibility",
        "detailed_eligibility_requirements",
        "Beneficiaries",
        "Required_documents",
        "how_to_apply",
    ]

    print(f"\n[INFO] Metadata columns ({len(metadata_columns)}): {metadata_columns}")
    print(f"[INFO] Textual columns ({len(textual_columns)}): {textual_columns}")

    # -----------------------------
    # Validation checks
    # -----------------------------
    missing_meta = [c for c in metadata_columns if c not in df.columns]
    missing_text = [c for c in textual_columns if c not in df.columns]
    if missing_meta or missing_text:
        raise ValueError(
            "[ERROR] Missing columns detected.\n"
            f"- Missing metadata columns: {missing_meta}\n"
            f"- Missing textual columns: {missing_text}"
        )

    overlap = set(metadata_columns).intersection(set(textual_columns))
    if overlap:
        raise ValueError(f"[ERROR] Overlap between metadata and textual columns: {sorted(list(overlap))}")

    covered = set(metadata_columns).union(set(textual_columns))
    unassigned = [c for c in df.columns if c not in covered]
    if unassigned:
        raise ValueError(f"[ERROR] Unassigned columns detected: {unassigned}")

    print("[INFO] Column separation validation PASSED.")

    # -----------------------------
    # Save schema snapshot
    # -----------------------------
    schema_df = pd.DataFrame(
        [("metadata", c) for c in metadata_columns] +
        [("textual", c) for c in textual_columns],
        columns=["column_type", "column_name"]
    )

    schema_path = os.path.join(out_dir, "stage4_column_schema.csv")
    schema_df.to_csv(schema_path, index=False)

    # -----------------------------
    # Markdown report
    # -----------------------------
    report_path = os.path.join(out_dir, "stage4_report.md")

    lines = []
    lines.append("# Stage 4 Report — Metadata vs Text Separation")
    lines.append("")
    lines.append("## Objective")
    lines.append(
        "This stage explicitly separates policy metadata from textual content "
        "to support downstream NLP and ML analysis with full transparency."
    )
    lines.append("")
    lines.append("## Input")
    lines.append(f"- `{input_path}` (Stage 2 canonical dataset)")
    lines.append("")
    lines.append("## Metadata columns")
    lines.append("```text")
    lines.append(", ".join(metadata_columns))
    lines.append("```")
    lines.append("")
    lines.append("## Textual columns")
    lines.append("```text")
    lines.append(", ".join(textual_columns))
    lines.append("```")
    lines.append("")
    lines.append("## Validation checks")
    lines.append("- All defined columns exist in the dataset.")
    lines.append("- No overlap between metadata and textual columns.")
    lines.append("- All dataset columns are assigned to exactly one group.")
    lines.append("")
    lines.append("## Outputs")
    lines.append(f"- Column schema snapshot: `{os.path.basename(schema_path)}`")
    lines.append("")
    lines.append("## Notes")
    lines.append("- This explicit schema ensures interpretability and reproducibility.")
    lines.append("- Any future column additions must be reflected in this stage.")
    lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n[INFO] Stage 4 artifacts saved:")
    print(f"- Column schema: {schema_path}")
    print(f"- Report: {report_path}")

if __name__ == "__main__":
    main()
