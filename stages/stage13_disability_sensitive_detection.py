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


def compile_keywords(words: list[str]) -> list[re.Pattern]:
    patterns = []
    for w in words:
        w_esc = re.escape(w)
        pat = re.compile(rf"(?i)\b{w_esc}s?\b")
        patterns.append(pat)
    return patterns


def count_hits(text: str, patterns: list[re.Pattern]) -> int:
    if not isinstance(text, str) or not text.strip():
        return 0
    hits = 0
    for p in patterns:
        if p.search(text):
            hits += 1
    return hits


def main():
    np.random.seed(42)

    project_root = Path(__file__).resolve().parents[1]
    outputs_root = project_root / "outputs"

    print("[INFO] Project root:", project_root)
    print("[INFO] Outputs root:", outputs_root)

    # -----------------------------
    # Input: latest Stage 6 (clean text)
    # -----------------------------
    stage6_dir = find_latest_stage_dir(outputs_root, stage=6)
    print("[INFO] Latest Stage 6 dir:", stage6_dir)

    stage6_csv = stage6_dir / "policies_stage6_with_clean_text.csv"
    if not stage6_csv.exists():
        raise FileNotFoundError(f"[ERROR] Missing expected file: {stage6_csv}")

    df = pd.read_csv(stage6_csv)
    print(f"[INFO] Loaded Stage 6 shape: {df.shape}")

    # Detect key columns
    policy_id_col = pick_column(df, ["policy_id"], ["policy", "id"])
    policy_name_col = pick_column(df, ["policy_name"], ["policy", "name"])
    country_col = pick_column(df, ["country"], ["country"])
    admin_col = pick_column(df, ["admin_level"], ["admin"])
    muni_col = pick_column(df, ["Municipality"], ["municip"])
    type_col = pick_column(df, ["Policy_type"], ["policy", "type"])
    link_col = pick_column(df, ["Link"], ["link"])

    clean_text_col = pick_column(df, ["policy_text_clean"], ["policy", "text", "clean"])

    # -----------------------------
    # Keyword groups (transparent heuristic)
    # -----------------------------
    disability_terms = [
        "disability", "disabled", "person with disability", "persons with disabilities",
        "pwd", "impairment", "wheelchair", "blind", "visual impairment", "deaf", "hearing impairment",
        "autism", "intellectual disability", "mental disability", "mobility", "assistive", "caregiver",
        "dependency", "severe disability"
    ]

    accessibility_terms = [
        "accessibility", "accessible", "reasonable accommodation", "universal design",
        "barrier-free", "inclusive", "sign language", "braille", "ramp", "lift", "elevator",
        "accessible housing", "accessible transport", "accessible parking"
    ]

    energy_terms = [
        "energy", "electricity", "heating", "cooling", "bill", "tariff", "social tariff",
        "fuel poverty", "energy poverty", "vulnerable consumer", "utility", "power", "renovation",
        "insulation", "heat pump", "pv", "solar"
    ]

    dis_pats = compile_keywords(disability_terms)
    acc_pats = compile_keywords(accessibility_terms)
    ene_pats = compile_keywords(energy_terms)

    # -----------------------------
    # Compute hits / flags / score
    # -----------------------------
    texts = df[clean_text_col].fillna("").astype(str)

    dis_hits = texts.apply(lambda t: count_hits(t, dis_pats))
    acc_hits = texts.apply(lambda t: count_hits(t, acc_pats))
    ene_hits = texts.apply(lambda t: count_hits(t, ene_pats))

    has_dis = dis_hits > 0
    has_acc = acc_hits > 0
    has_ene = ene_hits > 0

    # Score in [0, 1]
    score_raw = (has_dis.astype(int) * 0.6) + (has_acc.astype(int) * 0.3) + (has_ene.astype(int) * 0.1)
    score = score_raw.clip(0, 1)

    # Labels
    label = pd.cut(
        score,
        bins=[-0.001, 0.39, 0.69, 1.0],
        labels=["low", "medium", "high"]
    )

    out = pd.DataFrame({
        "policy_id": df[policy_id_col],
        "policy_name": df[policy_name_col],
        "country": df[country_col],
        "admin_level": df[admin_col],
        "Municipality": df[muni_col],
        "Policy_type": df[type_col],
        "Link": df[link_col],
        "has_disability_term": has_dis,
        "has_accessibility_term": has_acc,
        "has_energy_term": has_ene,
        "disability_hits": dis_hits,
        "accessibility_hits": acc_hits,
        "energy_hits": ene_hits,
        "disability_sensitive_score": score.round(3),
        "disability_sensitive_label": label.astype(str),
    })

    out_sorted = out.sort_values(
        ["disability_sensitive_score", "disability_hits", "accessibility_hits"],
        ascending=False
    )

    summary = pd.DataFrame({
        "group": ["disability_terms", "accessibility_terms", "energy_terms"],
        "n_policies_with_at_least_1_hit": [int(has_dis.sum()), int(has_acc.sum()), int(has_ene.sum())],
        "total_group_hits_sum": [int(dis_hits.sum()), int(acc_hits.sum()), int(ene_hits.sum())]
    })

    # -----------------------------
    # Breakdown by label (ROBUST FIX)
    # -----------------------------
    label_counts = out["disability_sensitive_label"].value_counts(dropna=False).to_frame("n_policies").reset_index()

    # Robust rename: first column -> "label" (works across pandas versions)
    first_col = label_counts.columns[0]
    label_counts = label_counts.rename(columns={first_col: "label"})

    # Stable ordering: low -> medium -> high
    label_order = {"low": 0, "medium": 1, "high": 2}
    label_counts["label_order"] = label_counts["label"].map(label_order).fillna(99).astype(int)
    label_counts = label_counts.sort_values("label_order").drop(columns=["label_order"])

    # -----------------------------
    # Audit sample
    # -----------------------------
    def sample_by_label(df_in: pd.DataFrame, lbl: str, n: int) -> pd.DataFrame:
        subset = df_in[df_in["disability_sensitive_label"] == lbl]
        if len(subset) == 0:
            return subset
        n_take = min(n, len(subset))
        return subset.sample(n=n_take, random_state=42)

    audit = pd.concat([
        sample_by_label(out, "high", 10),
        sample_by_label(out, "medium", 10),
        sample_by_label(out, "low", 10),
    ], axis=0)

    audit = audit.copy()
    audit["manual_is_disability_sensitive"] = ""
    audit["manual_notes"] = ""

    candidates_high = out_sorted[out_sorted["disability_sensitive_label"] == "high"].copy()

    # -----------------------------
    # Save outputs
    # -----------------------------
    out_dir = make_output_dir(outputs_root, stage=13)
    print("[INFO] Output dir:", out_dir)

    out_path = out_dir / "policies_stage13_disability_detection.csv"
    out_sorted.to_csv(out_path, index=False, encoding="utf-8-sig")

    candidates_path = out_dir / "stage13_candidates_high_score.csv"
    candidates_high.to_csv(candidates_path, index=False, encoding="utf-8-sig")

    audit_path = out_dir / "stage13_audit_sample.csv"
    audit.to_csv(audit_path, index=False, encoding="utf-8-sig")

    summary_path = out_dir / "stage13_keyword_hits_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    label_counts_path = out_dir / "stage13_label_counts.csv"
    label_counts.to_csv(label_counts_path, index=False, encoding="utf-8-sig")

    # Report (markdown)
    report = []
    report.append("# Stage 13 — Disability-sensitive detection (keyword heuristic)\n")
    report.append("## Input (latest auto-detected)\n")
    report.append(f"- Stage 6 dir: `{stage6_dir}`\n")

    report.append("## Output files\n")
    report.append("- `policies_stage13_disability_detection.csv` (all policies with scores/flags)")
    report.append("- `stage13_candidates_high_score.csv` (high confidence candidates)")
    report.append("- `stage13_audit_sample.csv` (manual audit sample: high/medium/low)")
    report.append("- `stage13_keyword_hits_summary.csv` (group-level hit summary)")
    report.append("- `stage13_label_counts.csv` (low/medium/high counts)\n")

    report.append("## Label counts\n")
    report.append(tabulate(label_counts, headers="keys", tablefmt="github", showindex=False))

    report.append("\n## Keyword hit summary\n")
    report.append(tabulate(summary, headers="keys", tablefmt="github", showindex=False))

    report.append("\n## Heuristic definition\n")
    report.append(
        "- Score = 0.6*(has_disability_term) + 0.3*(has_accessibility_term) + 0.1*(has_energy_term)\n"
        "- Labels: low (<0.40), medium (0.40–0.69), high (>=0.70)\n"
    )

    report.append("\n## Notes / Limitations\n")
    report.append(
        "- Keyword heuristics can miss implicit disability-sensitive policies (false negatives).\n"
        "- Also may flag generic mentions (false positives). Use the audit sample for validation.\n"
    )

    (out_dir / "stage13_report.md").write_text("\n".join(report), encoding="utf-8")

    print("\n[OK] Stage 13 completed.")
    print("[OK] Saved:", out_path)
    print("[OK] High candidates:", candidates_path)
    print("[OK] Audit sample:", audit_path)
    print("[OK] Summary:", summary_path)
    print("[OK] Report:", out_dir / "stage13_report.md")


if __name__ == "__main__":
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 80)
    main()
