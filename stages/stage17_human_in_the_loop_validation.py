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


def safe_int(x):
    try:
        return int(x)
    except Exception:
        return None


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


def make_snippet(s: str, n: int = 800) -> str:
    if not isinstance(s, str):
        return ""
    s2 = " ".join(s.split())  # normalize whitespace
    if len(s2) <= n:
        return s2
    return s2[:n].rstrip() + "..."


def add_manual_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["manual_label"] = ""      # e.g., yes/no/uncertain
    out["manual_notes"] = ""
    out["reviewer"] = ""
    out["review_date"] = ""       # e.g., 2026-01-16
    return out


def main():
    np.random.seed(42)

    # -----------------------------
    # CONFIG (simple, edit if needed)
    # -----------------------------
    N_DISABILITY_CANDIDATES = 30
    N_TOP_BURDEN = 30
    N_STRATIFIED_PER_CLUSTER = 5
    SNIPPET_CHARS = 800

    project_root = Path(__file__).resolve().parents[1]
    outputs_root = project_root / "outputs"

    print("[INFO] Project root:", project_root)
    print("[INFO] Outputs root:", outputs_root)

    # Latest dirs needed
    stage6_dir = find_latest_stage_dir(outputs_root, 6)
    stage9_dir = find_latest_stage_dir(outputs_root, 9)
    stage10_dir = find_latest_stage_dir(outputs_root, 10)
    stage13_dir = find_latest_stage_dir(outputs_root, 13)
    stage14_dir = find_latest_stage_dir(outputs_root, 14)
    stage16_dir = find_latest_stage_dir(outputs_root, 16)

    print("[INFO] Latest Stage 6 dir :", stage6_dir)
    print("[INFO] Latest Stage 9 dir :", stage9_dir)
    print("[INFO] Latest Stage 10 dir:", stage10_dir)
    print("[INFO] Latest Stage 13 dir:", stage13_dir)
    print("[INFO] Latest Stage 14 dir:", stage14_dir)
    print("[INFO] Latest Stage 16 dir:", stage16_dir)

    # Expected files
    stage6_csv = stage6_dir / "policies_stage6_with_clean_text.csv"
    stage9_csv = stage9_dir / "policies_stage9_with_clusters.csv"
    stage10_csv = stage10_dir / "policies_stage10_with_topics.csv"
    stage13_csv = stage13_dir / "policies_stage13_disability_detection.csv"
    stage14_csv = stage14_dir / "policies_stage14_admin_burden_scored.csv"
    stage16_reps_csv = stage16_dir / "stage16_cluster_representatives.csv"

    for fp in [stage6_csv, stage9_csv, stage10_csv, stage13_csv, stage14_csv, stage16_reps_csv]:
        if not fp.exists():
            raise FileNotFoundError(f"[ERROR] Missing expected file: {fp}")

    # Load
    df6 = pd.read_csv(stage6_csv)
    df9 = pd.read_csv(stage9_csv)
    df10 = pd.read_csv(stage10_csv)
    df13 = pd.read_csv(stage13_csv)
    df14 = pd.read_csv(stage14_csv)
    df16reps = pd.read_csv(stage16_reps_csv)

    print("[INFO] Loaded Stage 6 :", df6.shape)
    print("[INFO] Loaded Stage 9 :", df9.shape)
    print("[INFO] Loaded Stage 10:", df10.shape)
    print("[INFO] Loaded Stage 13:", df13.shape)
    print("[INFO] Loaded Stage 14:", df14.shape)
    print("[INFO] Loaded Stage 16 reps:", df16reps.shape)

    # Normalize policy_id
    for d in [df6, df9, df10, df13, df14]:
        if "policy_id" not in d.columns:
            raise KeyError(f"[ERROR] policy_id missing in one input. Columns: {d.columns.tolist()}")
        d["policy_id"] = d["policy_id"].apply(safe_int)

    # Find cluster col in stage9
    cluster_col = None
    for c in df9.columns:
        if c.lower().startswith("cluster"):
            cluster_col = c
            break
    if cluster_col is None:
        raise KeyError(f"[ERROR] Could not find cluster column in Stage 9. Columns: {df9.columns.tolist()}")

    # Find dominant topic col in stage10
    topic_col = None
    for c in df10.columns:
        lc = c.lower()
        if lc in ["dominant_topic_id", "dominant_topic", "topic_id"]:
            topic_col = c
            break
    if topic_col is None:
        for c in df10.columns:
            lc = c.lower()
            if ("dominant" in lc) and ("topic" in lc):
                topic_col = c
                break
    if topic_col is None:
        raise KeyError(f"[ERROR] Could not find dominant topic column in Stage 10. Columns: {df10.columns.tolist()}")

    # Find burden score col in stage14
    burden_score_col = None
    for c in df14.columns:
        lc = c.lower()
        if "burden" in lc and "score" in lc:
            burden_score_col = c
            break
    if burden_score_col is None:
        raise KeyError(f"[ERROR] Could not find burden score column in Stage 14. Columns: {df14.columns.tolist()}")

    # Find disability score/label cols in stage13
    dis_score_col = pick_column(df13, ["disability_sensitive_score"], ["disability", "score"])
    dis_label_col = pick_column(df13, ["disability_sensitive_label"], ["disability", "label"])

    # Policy text col in stage6
    text_col = pick_column(df6, ["policy_text_clean"], ["policy", "text", "clean"])

    # Base metadata columns (from stage6)
    meta_cols = ["policy_id", "policy_name", "country", "admin_level", "Municipality", "Policy_type", "Link"]
    missing_meta = [c for c in meta_cols if c not in df6.columns]
    if missing_meta:
        raise KeyError(f"[ERROR] Stage 6 missing metadata columns: {missing_meta}")

    base = df6[meta_cols + [text_col]].copy()
    base["policy_text_snippet_800"] = base[text_col].fillna("").astype(str).apply(lambda s: make_snippet(s, SNIPPET_CHARS))

    # Merge cluster/topic
    base = base.merge(df9[["policy_id", cluster_col]], on="policy_id", how="left")
    base = base.merge(df10[["policy_id", topic_col]], on="policy_id", how="left")

    # Merge disability + burden
    base = base.merge(df13[["policy_id", dis_score_col, dis_label_col]], on="policy_id", how="left")
    base = base.merge(df14[["policy_id", burden_score_col]], on="policy_id", how="left")

    # Validate merges
    if base[cluster_col].isna().any():
        raise ValueError("[ERROR] Some policies missing cluster after merge (Stage 9).")
    if base[topic_col].isna().any():
        raise ValueError("[ERROR] Some policies missing topic after merge (Stage 10).")

    # Rename standard output cols (clean)
    base = base.rename(columns={
        cluster_col: "cluster_kmeans",
        topic_col: "dominant_topic_id",
        dis_score_col: "disability_sensitive_score",
        dis_label_col: "disability_sensitive_label",
        burden_score_col: "admin_burden_score",
    })

    # -----------------------------
    # Build Validation Packs
    # -----------------------------
    # Pack 1: Disability candidates (HIGH)
    pack1 = base.copy()
    pack1 = pack1[pack1["disability_sensitive_label"].astype(str).str.lower() == "high"]
    pack1 = pack1.sort_values(["disability_sensitive_score", "admin_burden_score"], ascending=[False, False]).head(N_DISABILITY_CANDIDATES)
    pack1 = add_manual_columns(pack1)

    # Pack 2: Top administrative burden
    pack2 = base.copy()
    pack2["admin_burden_score"] = pd.to_numeric(pack2["admin_burden_score"], errors="coerce")
    pack2 = pack2.sort_values("admin_burden_score", ascending=False).head(N_TOP_BURDEN)
    pack2 = add_manual_columns(pack2)

    # Pack 3: Cluster representatives from Stage 16
    # Stage 16 reps file has: cluster, policy_id, centroid_similarity, etc.
    if "policy_id" not in df16reps.columns:
        raise KeyError(f"[ERROR] Stage16 representatives missing policy_id. Columns: {df16reps.columns.tolist()}")
    if "cluster" not in df16reps.columns:
        raise KeyError(f"[ERROR] Stage16 representatives missing cluster. Columns: {df16reps.columns.tolist()}")

    df16reps["policy_id"] = df16reps["policy_id"].apply(safe_int)

    pack3 = df16reps.merge(
        base,
        on="policy_id",
        how="left",
        validate="many_to_one"
    )
    # keep a clean view
    # centroid_similarity exists in reps; keep it
    pack3 = pack3.rename(columns={"cluster": "cluster_kmeans"})
    pack3 = add_manual_columns(pack3)

    # Pack 4: Stratified sample (N per cluster)
    pack4_rows = []
    for cl in sorted(base["cluster_kmeans"].unique().tolist()):
        subset = base[base["cluster_kmeans"] == cl].copy()
        if subset.empty:
            continue
        n_take = min(N_STRATIFIED_PER_CLUSTER, len(subset))
        samp = subset.sample(n=n_take, random_state=42)
        pack4_rows.append(samp)

    pack4 = pd.concat(pack4_rows, axis=0) if pack4_rows else pd.DataFrame(columns=base.columns)
    pack4 = add_manual_columns(pack4)

    # -----------------------------
    # Save outputs
    # -----------------------------
    out_dir = make_output_dir(outputs_root, stage=17)
    print("[INFO] Output dir:", out_dir)

    p1_path = out_dir / "stage17_validation_pack_disability_candidates.csv"
    p2_path = out_dir / "stage17_validation_pack_admin_burden_top.csv"
    p3_path = out_dir / "stage17_validation_pack_cluster_representatives.csv"
    p4_path = out_dir / "stage17_validation_pack_stratified_sample.csv"
    base_path = out_dir / "policies_stage17_base_merged.csv"

    base.to_csv(base_path, index=False, encoding="utf-8-sig")
    pack1.to_csv(p1_path, index=False, encoding="utf-8-sig")
    pack2.to_csv(p2_path, index=False, encoding="utf-8-sig")
    pack3.to_csv(p3_path, index=False, encoding="utf-8-sig")
    pack4.to_csv(p4_path, index=False, encoding="utf-8-sig")

    # Report
    report = []
    report.append("# Stage 17 — Human-in-the-loop validation packs\n")
    report.append("## Inputs (latest auto-detected)\n")
    report.append(f"- Stage 6 dir : `{stage6_dir}`")
    report.append(f"- Stage 9 dir : `{stage9_dir}`")
    report.append(f"- Stage 10 dir: `{stage10_dir}`")
    report.append(f"- Stage 13 dir: `{stage13_dir}`")
    report.append(f"- Stage 14 dir: `{stage14_dir}`")
    report.append(f"- Stage 16 dir: `{stage16_dir}`\n")

    report.append("## Output files\n")
    report.append(f"- `{base_path.name}` (merged base with cluster/topic/disability/burden + snippet)\n")
    report.append(f"- `{p1_path.name}` (top disability-sensitive HIGH candidates)\n")
    report.append(f"- `{p2_path.name}` (top administrative burden)\n")
    report.append(f"- `{p3_path.name}` (cluster representatives for manual validation)\n")
    report.append(f"- `{p4_path.name}` (stratified sample per cluster)\n")

    report.append("## Counts\n")
    counts_df = pd.DataFrame([
        {"pack": "disability_candidates_high", "rows": int(len(pack1))},
        {"pack": "admin_burden_top", "rows": int(len(pack2))},
        {"pack": "cluster_representatives", "rows": int(len(pack3))},
        {"pack": "stratified_sample_per_cluster", "rows": int(len(pack4))},
    ])
    report.append(tabulate(counts_df, headers="keys", tablefmt="github", showindex=False))

    report.append("\n## How to use (Excel)\n")
    report.append(
        "- Open each CSV in Excel.\n"
        "- Fill columns: `manual_label`, `manual_notes`, `reviewer`, `review_date`.\n"
        "- Do NOT change other columns.\n"
        "- Save as CSV again (or Excel) for later ingestion in Stage 18.\n"
    )

    (out_dir / "stage17_report.md").write_text("\n".join(report), encoding="utf-8")

    print("\n[OK] Stage 17 completed.")
    print("[OK] Saved base merged:", base_path)
    print("[OK] Saved packs:")
    print(" -", p1_path)
    print(" -", p2_path)
    print(" -", p3_path)
    print(" -", p4_path)
    print("[OK] Report:", out_dir / "stage17_report.md")


if __name__ == "__main__":
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 80)
    main()
