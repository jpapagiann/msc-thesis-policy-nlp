import os
import re
from datetime import datetime
import pandas as pd

# -----------------------------
# Stage 6: Light text preprocessing
# - Clean whitespace and common artifacts
# - Preserve numbers, €, %, thresholds (do NOT remove digits/symbols)
# - Create policy_text_clean
# -----------------------------
STAGE = 6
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

def light_clean_text(text: str) -> str:
    """
    Light, transparent cleaning:
    - Normalize line endings
    - Remove zero-width / BOM-like artifacts
    - Collapse repeated whitespace
    - Keep punctuation, numbers, currency, percent, thresholds
    """
    if text is None:
        return ""

    s = str(text)

    # Normalize newlines
    s = s.replace("\r\n", "\n").replace("\r", "\n")

    # Remove common invisible artifacts (keep it minimal)
    s = s.replace("\ufeff", "")   # BOM
    s = s.replace("\u200b", "")   # zero-width space
    s = s.replace("\u200e", "")   # LRM
    s = s.replace("\u200f", "")   # RLM
    s = s.replace("\xa0", " ")    # non-breaking space

    # Normalize bullet-like characters to hyphen (optional but useful)
    s = s.replace("•", "-").replace("·", "-")

    # Trim spaces around newlines
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n[ \t]+", "\n", s)

    # Collapse multiple blank lines to max 2
    s = re.sub(r"\n{3,}", "\n\n", s)

    # Collapse repeated spaces/tabs (but keep newlines)
    s = re.sub(r"[ \t]{2,}", " ", s)

    # Final strip
    s = s.strip()

    return s

def main():
    out_dir = make_output_dir(STAGE)
    print(f"[INFO] Stage {STAGE} started.")
    print(f"[INFO] Output directory: {out_dir}")

    # ---- Load Stage 5 canonical dataset ----
    stage5_dir = find_latest_stage_dir(stage=5)
    if stage5_dir is None:
        raise FileNotFoundError(
            "[ERROR] No Stage 5 output directory found under outputs/.\n"
            "Run: python stages/stage5_policy_text.py"
        )

    input_path = os.path.join(stage5_dir, "policies_stage5_with_policy_text.csv")
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"[ERROR] Stage 5 canonical dataset not found at:\n{input_path}")

    print(f"[INFO] Using Stage 5 input: {input_path}")

    df = pd.read_csv(input_path)
    if "policy_text" not in df.columns:
        raise ValueError("[ERROR] 'policy_text' column not found. Stage 5 must run successfully first.")

    print(f"[INFO] Loaded dataset shape: {df.shape}")

    # ---- Create policy_text_clean ----
    df_stage6 = df.copy()
    df_stage6["policy_text_clean"] = df_stage6["policy_text"].apply(light_clean_text)

    # ---- Basic QC ----
    raw_len = df_stage6["policy_text"].astype(str).str.len()
    clean_len = df_stage6["policy_text_clean"].astype(str).str.len()

    empty_clean = (df_stage6["policy_text_clean"].astype(str).str.strip() == "").sum()

    print("\n[INFO] policy_text_clean QC:")
    print(f"- Empty policy_text_clean rows: {empty_clean}")
    print(f"- Avg raw chars: {raw_len.mean():.1f}")
    print(f"- Avg clean chars: {clean_len.mean():.1f}")
    print(f"- Avg char delta (raw-clean): {(raw_len - clean_len).mean():.1f}")

    # ---- Save canonical dataset ----
    dataset_out = os.path.join(out_dir, "policies_stage6_with_clean_text.csv")
    df_stage6.to_csv(dataset_out, index=False)

    # ---- Save before/after samples (first 8 policies) ----
    sample_rows = []
    for _, r in df_stage6.head(8).iterrows():
        sample_rows.append({
            "policy_id": r["policy_id"],
            "policy_name": r["policy_name"],
            "raw_excerpt": str(r["policy_text"])[:400],
            "clean_excerpt": str(r["policy_text_clean"])[:400],
        })
    samples_df = pd.DataFrame(sample_rows)

    samples_path = os.path.join(out_dir, "stage6_samples_before_after.csv")
    samples_df.to_csv(samples_path, index=False)

    # ---- Markdown report ----
    report_path = os.path.join(out_dir, "stage6_report.md")
    lines = []
    lines.append("# Stage 6 Report — Light text preprocessing")
    lines.append("")
    lines.append("## Objective")
    lines.append("Create `policy_text_clean` via light, transparent preprocessing suitable for reproducible NLP/ML.")
    lines.append("")
    lines.append("## Rules applied")
    lines.append("- Normalize whitespace (spaces, tabs, line breaks).")
    lines.append("- Remove common invisible artifacts (BOM/zero-width/non-breaking spaces).")
    lines.append("- Preserve numbers, currency symbols (e.g., €), percentages (%), and thresholds.")
    lines.append("- No tokenization, lemmatization, or stopword removal in this stage.")
    lines.append("")
    lines.append("## Input / Output")
    lines.append(f"- **Input (Stage 5 canonical):** `{input_path}`")
    lines.append(f"- **Output dataset:** `policies_stage6_with_clean_text.csv`")
    lines.append("")
    lines.append("## Quality checks")
    lines.append(f"- Empty policy_text_clean rows: {empty_clean}")
    lines.append(f"- Avg raw chars: {raw_len.mean():.1f}")
    lines.append(f"- Avg clean chars: {clean_len.mean():.1f}")
    lines.append(f"- Avg char delta (raw-clean): {(raw_len - clean_len).mean():.1f}")
    lines.append("")
    lines.append("## Samples")
    lines.append(f"- Before/after excerpts (first 8): `{os.path.basename(samples_path)}`")
    lines.append("")
    lines.append("## Notes")
    lines.append("- Stage 6 performs minimal cleaning to support robust embeddings and TF-IDF later.")
    lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n[INFO] Stage 6 artifacts saved:")
    print(f"- Dataset (canonical): {dataset_out}")
    print(f"- Samples: {samples_path}")
    print(f"- Report: {report_path}")

if __name__ == "__main__":
    main()
