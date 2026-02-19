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


def compile_patterns(phrases: list[str]) -> list[re.Pattern]:
    pats = []
    for ph in phrases:
        ph_esc = re.escape(ph)
        pats.append(re.compile(rf"(?i)\b{ph_esc}\b"))
    return pats


def count_pattern_hits(text: str, patterns: list[re.Pattern]) -> int:
    if not isinstance(text, str) or not text.strip():
        return 0
    hits = 0
    for p in patterns:
        if p.search(text):
            hits += 1
    return hits


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def main():
    np.random.seed(42)

    project_root = Path(__file__).resolve().parents[1]
    outputs_root = project_root / "outputs"

    print("[INFO] Project root:", project_root)
    print("[INFO] Outputs root:", outputs_root)

    # -----------------------------
    # Input: latest Stage 6 (clean text + fields)
    # -----------------------------
    stage6_dir = find_latest_stage_dir(outputs_root, stage=6)
    print("[INFO] Latest Stage 6 dir:", stage6_dir)

    stage6_csv = stage6_dir / "policies_stage6_with_clean_text.csv"
    if not stage6_csv.exists():
        raise FileNotFoundError(f"[ERROR] Missing expected file: {stage6_csv}")

    df = pd.read_csv(stage6_csv)
    print(f"[INFO] Loaded Stage 6 shape: {df.shape}")

    # Key columns (robust)
    policy_id_col = pick_column(df, ["policy_id"], ["policy", "id"])
    policy_name_col = pick_column(df, ["policy_name"], ["policy", "name"])
    country_col = pick_column(df, ["country"], ["country"])
    admin_col = pick_column(df, ["admin_level"], ["admin"])
    muni_col = pick_column(df, ["Municipality"], ["municip"])
    type_col = pick_column(df, ["Policy_type"], ["policy", "type"])
    link_col = pick_column(df, ["Link"], ["link"])

    required_docs_col = pick_column(df, ["Required_documents"], ["required", "doc"])
    how_apply_col = pick_column(df, ["how_to_apply"], ["how", "apply"])
    eligibility_col = pick_column(df, ["Eligibility"], ["elig"])

    # Texts
    docs_text = df[required_docs_col].fillna("").astype(str)
    apply_text = df[how_apply_col].fillna("").astype(str)
    elig_text = df[eligibility_col].fillna("").astype(str)

    # -----------------------------
    # Heuristic patterns (transparent)
    # -----------------------------
    # Documents / evidence burden
    doc_terms = [
        "application form", "form", "certificate", "certification", "medical", "doctor",
        "proof", "evidence", "documentation", "documents", "identity", "id", "passport",
        "tax", "income", "bank", "statement", "utility bill", "residence", "residency",
        "registration", "official", "attestation", "disability certificate"
    ]

    # Process/steps burden
    process_terms = [
        "online", "portal", "platform", "submit", "submission", "apply", "application",
        "deadline", "appointment", "in person", "office", "municipality", "department",
        "review", "assessment", "approval", "committee", "renew", "renewal", "periodic",
        "within", "days", "months", "wait", "processing"
    ]

    # Eligibility complexity burden
    eligibility_terms = [
        "eligible", "eligibility", "criteria", "requirements", "must", "provided that",
        "means test", "income threshold", "threshold", "dependents", "household",
        "residence requirement", "citizen", "citizenship", "permanent", "minimum",
        "proof of", "priority", "vulnerable", "discretion"
    ]

    doc_pats = compile_patterns(doc_terms)
    proc_pats = compile_patterns(process_terms)
    elig_pats = compile_patterns(eligibility_terms)

    # Also: rough count of list-like separators in docs (often indicates many required docs)
    list_sep_pat = re.compile(r"[;\n•\-\*]+")

    # -----------------------------
    # Compute hits
    # -----------------------------
    doc_hits = docs_text.apply(lambda t: count_pattern_hits(t, doc_pats))
    proc_hits = apply_text.apply(lambda t: count_pattern_hits(t, proc_pats))
    elig_hits = elig_text.apply(lambda t: count_pattern_hits(t, elig_pats))

    # list separators count (scaled)
    doc_list_seps = docs_text.apply(lambda t: len(list_sep_pat.findall(t)) if isinstance(t, str) else 0)

    # -----------------------------
    # Convert to 0–1 sub-scores
    # -----------------------------
    # Simple saturating transforms (interpretable):
    # - docs_burden: based on doc_hits + list separators
    # - steps_burden: based on proc_hits
    # - eligibility_burden: based on elig_hits
    #
    # Saturation thresholds chosen as reasonable baselines:
    docs_burden = (doc_hits / 6.0) + (doc_list_seps / 10.0)
    docs_burden = docs_burden.apply(lambda x: clamp01(float(x)))

    steps_burden = (proc_hits / 8.0).apply(lambda x: clamp01(float(x)))
    eligibility_burden = (elig_hits / 8.0).apply(lambda x: clamp01(float(x)))

    # Weighted total score (sum to 1)
    # docs: 0.45, steps: 0.35, eligibility: 0.20
    admin_burden_score = (
        0.45 * docs_burden +
        0.35 * steps_burden +
        0.20 * eligibility_burden
    ).round(3)

    # -----------------------------
    # Output dataframe
    # -----------------------------
    out = pd.DataFrame({
        "policy_id": df[policy_id_col],
        "policy_name": df[policy_name_col],
        "country": df[country_col],
        "admin_level": df[admin_col],
        "Municipality": df[muni_col],
        "Policy_type": df[type_col],
        "Link": df[link_col],

        "doc_hits": doc_hits,
        "doc_list_separators": doc_list_seps,
        "proc_hits": proc_hits,
        "elig_hits": elig_hits,

        "docs_burden": docs_burden.round(3),
        "steps_burden": steps_burden.round(3),
        "eligibility_burden": eligibility_burden.round(3),
        "admin_burden_score": admin_burden_score,
    })

    out_sorted = out.sort_values("admin_burden_score", ascending=False)

    # Summary tables
    score_desc = out["admin_burden_score"].describe().round(3).to_frame(name="value")
    score_desc.index.name = "stat"

    top20 = out_sorted.head(20).copy()

    # Bins for quick interpretability
    bins = pd.cut(
        out["admin_burden_score"],
        bins=[-0.001, 0.33, 0.66, 1.0],
        labels=["low", "medium", "high"]
    )
    bin_counts = bins.value_counts(dropna=False).to_frame("n_policies").reset_index()
    first_col = bin_counts.columns[0]
    bin_counts = bin_counts.rename(columns={first_col: "burden_band"})

    # -----------------------------
    # Save outputs
    # -----------------------------
    out_dir = make_output_dir(outputs_root, stage=14)
    print("[INFO] Output dir:", out_dir)

    out_path = out_dir / "policies_stage14_admin_burden_scored.csv"
    out_sorted.to_csv(out_path, index=False, encoding="utf-8-sig")

    top20_path = out_dir / "stage14_top20_highest_burden.csv"
    top20.to_csv(top20_path, index=False, encoding="utf-8-sig")

    score_desc_path = out_dir / "stage14_burden_score_summary_stats.csv"
    score_desc.to_csv(score_desc_path, encoding="utf-8-sig")

    bin_counts_path = out_dir / "stage14_burden_band_counts.csv"
    bin_counts.to_csv(bin_counts_path, index=False, encoding="utf-8-sig")

    # Report
    report = []
    report.append("# Stage 14 — Administrative burden (proxy score 0–1)\n")
    report.append("## Input (latest auto-detected)\n")
    report.append(f"- Stage 6 dir: `{stage6_dir}`\n")

    report.append("## Heuristic definition\n")
    report.append(
        "- docs_burden = clamp( doc_hits/6 + doc_list_separators/10 )\n"
        "- steps_burden = clamp( proc_hits/8 )\n"
        "- eligibility_burden = clamp( elig_hits/8 )\n"
        "- admin_burden_score = 0.45*docs + 0.35*steps + 0.20*eligibility\n"
    )

    report.append("## Score summary stats\n")
    report.append(tabulate(score_desc.reset_index(), headers="keys", tablefmt="github", showindex=False))

    report.append("\n## Burden band counts\n")
    report.append(tabulate(bin_counts, headers="keys", tablefmt="github", showindex=False))

    report.append("\n## Top 20 highest burden policies\n")
    report.append(tabulate(
        top20[["policy_id", "policy_name", "country", "admin_level", "admin_burden_score",
              "docs_burden", "steps_burden", "eligibility_burden"]].reset_index(drop=True),
        headers="keys", tablefmt="github", showindex=False
    ))

    report.append("\n## Notes / Limitations\n")
    report.append(
        "- This is a proxy indicator based on keywords and simple saturation thresholds.\n"
        "- It should be validated via human review (Stage 17) and discussed in limitations (Stage 18).\n"
    )

    (out_dir / "stage14_report.md").write_text("\n".join(report), encoding="utf-8")

    print("\n[OK] Stage 14 completed.")
    print("[OK] Saved:", out_path)
    print("[OK] Top 20:", top20_path)
    print("[OK] Summary stats:", score_desc_path)
    print("[OK] Band counts:", bin_counts_path)
    print("[OK] Report:", out_dir / "stage14_report.md")


if __name__ == "__main__":
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 80)
    main()
