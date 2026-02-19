import os
from datetime import datetime
import pandas as pd

# -----------------------------
# Stage 5: Unified policy text
# - Create policy_text by concatenating textual fields with labels
# - Skip empty / placeholder values
# - Save canonical dataset for downstream stages
# -----------------------------
STAGE = 5
RANDOM_STATE = 42  # not used here; kept for consistency

PLACEHOLDER_TOKENS = {"", "-", "–", "—", "na", "n/a", "none", "null"}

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

def is_effectively_empty(x) -> bool:
    """Return True if value is empty/placeholder after normalization."""
    if x is None:
        return True
    s = str(x).strip()
    if s == "":
        return True
    if s.lower() in PLACEHOLDER_TOKENS:
        return True
    return False

def build_policy_text(row: pd.Series, fields_with_labels: list[tuple[str, str]]) -> str:
    """
    Concatenate labeled text fields, skipping empty placeholders.
    Output format (example):
      Description: ...
      Eligibility: ...
    """
    parts = []
    for col, label in fields_with_labels:
        val = row.get(col, "")
        if is_effectively_empty(val):
            continue
        # normalize whitespace minimally (deep cleaning in Stage 6)
        text = " ".join(str(val).split())
        parts.append(f"{label}: {text}")
    return "\n".join(parts)

def main():
    out_dir = make_output_dir(STAGE)
    print(f"[INFO] Stage {STAGE} started.")
    print(f"[INFO] Output directory: {out_dir}")

    # ---- Load Stage 2 canonical dataset (Stage 4 defines schema; data unchanged) ----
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

    # ---- Define textual fields with labels (explicit and thesis-friendly) ----
    fields_with_labels = [
        ("Description", "Description"),
        ("Program_Overview", "Program Overview"),
        ("Benefits_Included", "Benefits Included"),
        ("Eligibility", "Eligibility"),
        ("detailed_eligibility_requirements", "Detailed Eligibility Requirements"),
        ("Beneficiaries", "Beneficiaries"),
        ("Required_documents", "Required Documents"),
        ("how_to_apply", "How to apply"),
    ]

    # Validate columns exist
    missing_cols = [c for c, _ in fields_with_labels if c not in df.columns]
    if missing_cols:
        raise ValueError(f"[ERROR] Missing required textual columns for policy_text: {missing_cols}")

    # ---- Create policy_text ----
    df_stage5 = df.copy()
    df_stage5["policy_text"] = df_stage5.apply(
        lambda r: build_policy_text(r, fields_with_labels),
        axis=1
    )

    # ---- Basic QC on policy_text ----
    empty_policy_text = (df_stage5["policy_text"].astype(str).str.strip() == "").sum()
    avg_chars = df_stage5["policy_text"].astype(str).str.len().mean()

    print("\n[INFO] policy_text QC:")
    print(f"- Empty policy_text rows: {empty_policy_text}")
    print(f"- Average characters in policy_text: {avg_chars:.1f}")

    # ---- Save canonical dataset ----
    dataset_out = os.path.join(out_dir, "policies_stage5_with_policy_text.csv")
    df_stage5.to_csv(dataset_out, index=False)

    # ---- Save small sample for manual inspection ----
    sample_cols = ["policy_id", "policy_name", "country", "admin_level", "policy_text"]
    sample_path = os.path.join(out_dir, "stage5_policy_text_samples.csv")
    df_stage5[sample_cols].head(10).to_csv(sample_path, index=False)

    # ---- Markdown report ----
    report_path = os.path.join(out_dir, "stage5_report.md")
    lines = []
    lines.append("# Stage 5 Report — Unified policy text")
    lines.append("")
    lines.append("## Objective")
    lines.append("Create a unified `policy_text` field by concatenating available textual policy fields with explicit labels.")
    lines.append("")
    lines.append("## Input / Output")
    lines.append(f"- **Input (Stage 2 canonical):** `{input_path}`")
    lines.append(f"- **Output dataset:** `policies_stage5_with_policy_text.csv`")
    lines.append("")
    lines.append("## Construction rules")
    lines.append("- Fields are appended with labels (e.g., `Eligibility: ...`).")
    lines.append("- Empty/placeholder values are skipped (no artificial filling).")
    lines.append("- Whitespace is lightly normalized; deeper cleaning is handled in Stage 6.")
    lines.append("")
    lines.append("## Fields used")
    lines.append("```text")
    lines.append("\n".join([f"{col} -> {label}" for col, label in fields_with_labels]))
    lines.append("```")
    lines.append("")
    lines.append("## Quality checks")
    lines.append(f"- Empty policy_text rows: {empty_policy_text}")
    lines.append(f"- Average characters in policy_text: {avg_chars:.1f}")
    lines.append("")
    lines.append("## Outputs")
    lines.append(f"- Dataset: `{os.path.basename(dataset_out)}`")
    lines.append(f"- Samples (first 10): `{os.path.basename(sample_path)}`")
    lines.append("")
    lines.append("## Notes")
    lines.append("- Stage 5 creates the canonical text representation used by embeddings, clustering, and topic modeling later.")
    lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n[INFO] Stage 5 artifacts saved:")
    print(f"- Dataset (canonical): {dataset_out}")
    print(f"- Samples: {sample_path}")
    print(f"- Report: {report_path}")

if __name__ == "__main__":
    main()
