import os
from datetime import datetime
import pandas as pd

# -----------------------------
# Stage 7: Pre-ML quality control
# - Compute text length stats (chars, tokens) for policy_text and policy_text_clean
# - Flag empty / very short texts
# - Save QC metrics + samples + report
# -----------------------------
STAGE = 7
RANDOM_STATE = 42  # not used here; kept for consistency

# Conservative thresholds (can be justified in thesis)
VERY_SHORT_CHARS = 200
VERY_SHORT_TOKENS = 40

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

def token_count_whitespace(text: str) -> int:
    # Simple, transparent baseline tokenization
    s = str(text).strip()
    if s == "":
        return 0
    return len(s.split())

def main():
    out_dir = make_output_dir(STAGE)
    print(f"[INFO] Stage {STAGE} started.")
    print(f"[INFO] Output directory: {out_dir}")

    # ---- Load Stage 6 canonical dataset ----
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
    required = ["policy_id", "policy_name", "policy_text", "policy_text_clean"]
    missing_required = [c for c in required if c not in df.columns]
    if missing_required:
        raise ValueError(f"[ERROR] Missing required columns: {missing_required}")

    print(f"[INFO] Loaded dataset shape: {df.shape}")

    # ---- Compute QC metrics ----
    qc = df.copy()

    qc["raw_charlen"] = qc["policy_text"].astype(str).str.len()
    qc["clean_charlen"] = qc["policy_text_clean"].astype(str).str.len()

    qc["raw_tok_count"] = qc["policy_text"].apply(token_count_whitespace)
    qc["clean_tok_count"] = qc["policy_text_clean"].apply(token_count_whitespace)

    qc["policy_text_clean_is_empty"] = qc["policy_text_clean"].astype(str).str.strip().eq("")

    qc["policy_text_clean_very_short_chars"] = qc["clean_charlen"] < VERY_SHORT_CHARS
    qc["policy_text_clean_very_short_tokens"] = qc["clean_tok_count"] < VERY_SHORT_TOKENS

    # ---- Summary stats ----
    n = len(qc)
    empty_n = int(qc["policy_text_clean_is_empty"].sum())
    short_chars_n = int(qc["policy_text_clean_very_short_chars"].sum())
    short_tokens_n = int(qc["policy_text_clean_very_short_tokens"].sum())

    print("\n[INFO] QC summary:")
    print(f"- Rows: {n}")
    print(f"- Empty clean texts: {empty_n}")
    print(f"- Very short (chars < {VERY_SHORT_CHARS}): {short_chars_n}")
    print(f"- Very short (tokens < {VERY_SHORT_TOKENS}): {short_tokens_n}")

    print("\n[INFO] Length stats (clean):")
    print(qc["clean_charlen"].describe().to_string())
    print("\n[INFO] Token stats (clean):")
    print(qc["clean_tok_count"].describe().to_string())

    # ---- Save QC dataset ----
    dataset_out = os.path.join(out_dir, "policies_stage7_qc_metrics.csv")
    qc.to_csv(dataset_out, index=False)

    # ---- Save samples: show shortest and longest ----
    sample_cols = [
        "policy_id", "policy_name", "country", "admin_level",
        "clean_charlen", "clean_tok_count",
        "policy_text_clean_is_empty",
        "policy_text_clean_very_short_chars",
        "policy_text_clean_very_short_tokens",
    ]

    shortest = qc.sort_values(["clean_charlen", "clean_tok_count"], ascending=True).head(10)[sample_cols]
    longest = qc.sort_values(["clean_charlen", "clean_tok_count"], ascending=False).head(10)[sample_cols]

    shortest_path = os.path.join(out_dir, "stage7_shortest_10.csv")
    longest_path = os.path.join(out_dir, "stage7_longest_10.csv")
    shortest.to_csv(shortest_path, index=False)
    longest.to_csv(longest_path, index=False)

    # ---- Save before/after excerpt samples (first 8) ----
    excerpt_rows = []
    for _, r in qc.head(8).iterrows():
        excerpt_rows.append({
            "policy_id": r["policy_id"],
            "policy_name": r["policy_name"],
            "raw_excerpt": str(r["policy_text"])[:350],
            "clean_excerpt": str(r["policy_text_clean"])[:350],
        })
    excerpts_df = pd.DataFrame(excerpt_rows)
    excerpts_path = os.path.join(out_dir, "stage7_samples_before_after.csv")
    excerpts_df.to_csv(excerpts_path, index=False)

    # ---- Markdown report ----
    report_path = os.path.join(out_dir, "stage7_report.md")
    lines = []
    lines.append("# Stage 7 Report — Pre-ML quality control")
    lines.append("")
    lines.append("## Objective")
    lines.append("Compute basic text-quality metrics and flags before applying embeddings, clustering, and topic modeling.")
    lines.append("")
    lines.append("## Input / Output")
    lines.append(f"- **Input (Stage 6 canonical):** `{input_path}`")
    lines.append(f"- **Output dataset:** `policies_stage7_qc_metrics.csv`")
    lines.append("")
    lines.append("## Metrics computed")
    lines.append("- Character length (raw/clean)")
    lines.append("- Token count (raw/clean) using simple whitespace tokenization (transparent baseline).")
    lines.append("")
    lines.append("## Flags")
    lines.append(f"- Empty clean text")
    lines.append(f"- Very short text (chars < {VERY_SHORT_CHARS})")
    lines.append(f"- Very short text (tokens < {VERY_SHORT_TOKENS})")
    lines.append("")
    lines.append("## Summary")
    lines.append(f"- Rows: {n}")
    lines.append(f"- Empty clean texts: {empty_n}")
    lines.append(f"- Very short (chars): {short_chars_n}")
    lines.append(f"- Very short (tokens): {short_tokens_n}")
    lines.append("")
    lines.append("## Outputs")
    lines.append(f"- QC dataset: `{os.path.basename(dataset_out)}`")
    lines.append(f"- Shortest 10: `{os.path.basename(shortest_path)}`")
    lines.append(f"- Longest 10: `{os.path.basename(longest_path)}`")
    lines.append(f"- Excerpts (first 8): `{os.path.basename(excerpts_path)}`")
    lines.append("")
    lines.append("## Notes")
    lines.append("- Thresholds are conservative and intended for diagnostic flagging, not automatic exclusion.")
    lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n[INFO] Stage 7 artifacts saved:")
    print(f"- QC dataset (canonical): {dataset_out}")
    print(f"- Shortest 10: {shortest_path}")
    print(f"- Longest 10: {longest_path}")
    print(f"- Excerpts: {excerpts_path}")
    print(f"- Report: {report_path}")

if __name__ == "__main__":
    main()
