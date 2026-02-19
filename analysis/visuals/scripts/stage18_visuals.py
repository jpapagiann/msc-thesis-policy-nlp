import re
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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
    (out_dir / "figures").mkdir()
    (out_dir / "tables").mkdir()
    return out_dir


def save_bar_count(series: pd.Series, title: str, xlabel: str, ylabel: str, out_png: Path):
    counts = series.value_counts(dropna=False)
    # keep stable order for numeric topic ids
    if pd.api.types.is_numeric_dtype(counts.index):
        counts = counts.sort_index()
    else:
        counts = counts.sort_values(ascending=False)

    plt.figure(figsize=(9, 4.8))
    plt.bar([str(x) for x in counts.index], counts.values)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    return counts


def parse_robustness_from_stage18_report(stage18_report_md: Path):
    """
    Extract ARI_mean/std/min/max and Jaccard_mean/std/min/max from stage18_report.md using regex.
    Returns dict or None if parsing fails.
    """
    if not stage18_report_md.exists():
        return None

    text = stage18_report_md.read_text(encoding="utf-8", errors="ignore")

    # ARI row looks like: | ... | ARI_mean | ARI_std | ARI_min | ARI_max |
    ari = {}
    jac = {}

    # Find ARI table row with numeric values
    m_ari = re.search(
        r"\|\s*\d+\s*\|\s*0\.8\s*\|\s*3\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|",
        text
    )
    if m_ari:
        ari["mean"], ari["std"], ari["min"], ari["max"] = map(float, m_ari.groups())

    # Find Jaccard table row with numeric values
    m_jac = re.search(
        r"\|\s*\d+\s*\|\s*0\.8\s*\|\s*10\s*\|\s*12\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|",
        text
    )
    if m_jac:
        jac["mean"], jac["std"], jac["min"], jac["max"] = map(float, m_jac.groups())

    if not ari or not jac:
        return None

    return {"ARI": ari, "JACCARD": jac}


def main():
    # -----------------------------
    # USER CONFIG
    # -----------------------------
    # If True: "European Union / Spain" -> "Spain"
    HARMONIZE_EU_SPAIN = True

    # thresholds for disability sensitivity plot
    DISABILITY_THRESHOLDS = [0.4, 0.7]

    # -----------------------------
    # Paths
    # -----------------------------
    # script is in: analysis/visuals/scripts -> parents[3] is project root
    project_root = Path(__file__).resolve().parents[3]
    outputs_root = project_root / "outputs"

    print("[INFO] Project root:", project_root)
    print("[INFO] Outputs root:", outputs_root)

    stage17_dir = find_latest_stage_dir(outputs_root, stage=17)
    print("[INFO] Latest Stage 17 dir:", stage17_dir)

    base_csv = stage17_dir / "policies_stage17_base_merged.csv"
    if not base_csv.exists():
        raise FileNotFoundError(f"[ERROR] Missing Stage 17 base merged file: {base_csv}")

    # Try to locate stage18 report for robustness metrics
    stage18_dir = None
    stage18_report = None
    try:
        stage18_dir = find_latest_stage_dir(outputs_root, stage=18)
        stage18_report = stage18_dir / "stage18_report.md"
        print("[INFO] Latest Stage 18 dir:", stage18_dir)
        print("[INFO] Stage 18 report:", stage18_report)
    except Exception as e:
        print("[WARN] Could not auto-detect Stage 18 dir/report. Robustness plot will be skipped.")
        print("       Reason:", str(e))

    out_dir = make_output_dir(outputs_root, stage=18)
    figs_dir = out_dir / "figures"
    tabs_dir = out_dir / "tables"
    report_md = out_dir / "stage18_visuals_report.md"
    print("[INFO] Output dir:", out_dir)

    # -----------------------------
    # Load data
    # -----------------------------
    df = pd.read_csv(base_csv)

    required = ["country", "admin_level", "cluster_kmeans", "dominant_topic_id",
                "disability_sensitive_score", "admin_burden_score"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"[ERROR] Missing required columns in base merged: {missing}\nColumns: {df.columns.tolist()}")

    # Harmonize country label if needed
    if HARMONIZE_EU_SPAIN:
        df["country"] = df["country"].astype(str).str.replace(r"^\s*European Union\s*/\s*Spain\s*$", "Spain", regex=True)

    # -----------------------------
    # FIGURES (Stage 18)
    # -----------------------------
    # Figure numbers: adjust if your chapter numbering differs.
    # I keep them as 4.9–4.15 (you can rename PNGs later if needed).

    # Figure 4.9 — Country counts
    country_counts = save_bar_count(
        df["country"],
        title="Figure 4.9 — Dataset imbalance: policies per country (counts)",
        xlabel="Country",
        ylabel="Number of policies",
        out_png=figs_dir / "figure_4_9_country_counts.png"
    )
    country_counts.to_csv(tabs_dir / "stage18_counts_country.csv", header=["count"])

    # Figure 4.10 — Admin level counts
    admin_counts = save_bar_count(
        df["admin_level"],
        title="Figure 4.10 — Dataset imbalance: policies by administrative level (counts)",
        xlabel="Administrative level",
        ylabel="Number of policies",
        out_png=figs_dir / "figure_4_10_admin_level_counts.png"
    )
    admin_counts.to_csv(tabs_dir / "stage18_counts_admin_level.csv", header=["count"])

    # Figure 4.11 — Cluster counts
    # ensure numeric for stable order
    df["cluster_kmeans"] = pd.to_numeric(df["cluster_kmeans"], errors="coerce")
    cluster_counts = save_bar_count(
        df["cluster_kmeans"],
        title="Figure 4.11 — Cluster distribution (KMeans, k=3)",
        xlabel="Cluster ID",
        ylabel="Number of policies",
        out_png=figs_dir / "figure_4_11_cluster_counts.png"
    )
    cluster_counts.to_csv(tabs_dir / "stage18_counts_cluster.csv", header=["count"])

    # Figure 4.12 — Topic counts
    df["dominant_topic_id"] = pd.to_numeric(df["dominant_topic_id"], errors="coerce")
    topic_counts = save_bar_count(
        df["dominant_topic_id"],
        title="Figure 4.12 — Dominant topic distribution (NMF, n_topics=10)",
        xlabel="Dominant topic ID",
        ylabel="Number of policies",
        out_png=figs_dir / "figure_4_12_topic_counts.png"
    )
    topic_counts.to_csv(tabs_dir / "stage18_counts_topic.csv", header=["count"])

    # Figure 4.14 — Disability sensitivity threshold share by country
    # (Two bars per country: >=0.4 and >=0.7)
    dis = df[["country", "disability_sensitive_score"]].copy()
    dis["disability_sensitive_score"] = pd.to_numeric(dis["disability_sensitive_score"], errors="coerce")

    rows = []
    for c, g in dis.groupby("country"):
        denom = g["disability_sensitive_score"].notna().sum()
        if denom == 0:
            continue
        for thr in DISABILITY_THRESHOLDS:
            pct = 100.0 * (g["disability_sensitive_score"] >= thr).sum() / denom
            rows.append({"country": c, "threshold": thr, "pct_ge_threshold": pct})

    df_thr = pd.DataFrame(rows)
    df_thr.to_csv(tabs_dir / "stage18_disability_thresholds_by_country.csv", index=False, encoding="utf-8-sig")

    # plot grouped bars
    if not df_thr.empty:
        countries = sorted(df_thr["country"].unique().tolist())
        thresholds = DISABILITY_THRESHOLDS

        x = np.arange(len(countries))
        width = 0.35 if len(thresholds) == 2 else 0.25

        plt.figure(figsize=(10, 4.8))
        for i, thr in enumerate(thresholds):
            vals = []
            for c in countries:
                v = df_thr[(df_thr["country"] == c) & (df_thr["threshold"] == thr)]["pct_ge_threshold"]
                vals.append(float(v.iloc[0]) if len(v) else 0.0)
            plt.bar(x + (i - (len(thresholds)-1)/2)*width, vals, width=width, label=f">= {thr}")

        plt.title("Figure 4.14 — Sensitivity analysis: share of policies above disability-score thresholds by country")
        plt.xlabel("Country")
        plt.ylabel("% of policies")
        plt.xticks(x, countries, rotation=35, ha="right")
        plt.ylim(0, 100)
        plt.legend()
        plt.tight_layout()
        plt.savefig(figs_dir / "figure_4_14_disability_thresholds_by_country.png", dpi=200)
        plt.close()

    # Figure 4.15 — Admin burden distribution by country (boxplot)
    bur = df[["country", "admin_burden_score"]].copy()
    bur["admin_burden_score"] = pd.to_numeric(bur["admin_burden_score"], errors="coerce")
    bur = bur.dropna(subset=["admin_burden_score"])

    if not bur.empty:
        countries = sorted(bur["country"].unique().tolist())
        data = [bur.loc[bur["country"] == c, "admin_burden_score"].values for c in countries]

        plt.figure(figsize=(10, 4.8))
        plt.boxplot(data, labels=countries, vert=True)
        plt.title("Figure 4.15 — Administrative burden proxy: distribution of admin_burden_score by country")
        plt.xlabel("Country")
        plt.ylabel("admin_burden_score (0–1)")
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        plt.savefig(figs_dir / "figure_4_15_admin_burden_by_country_boxplot.png", dpi=200)
        plt.close()

        bur_summary = bur.groupby("country")["admin_burden_score"].agg(["count", "mean", "std", "min", "median", "max"]).reset_index()
        bur_summary.to_csv(tabs_dir / "stage18_admin_burden_summary_by_country.csv", index=False, encoding="utf-8-sig")

    # Figure 4.13 — Robustness summary (ARI & Jaccard) from stage18_report.md
    robustness = None
    if stage18_report:
        robustness = parse_robustness_from_stage18_report(stage18_report)

    if robustness:
        ari = robustness["ARI"]
        jac = robustness["JACCARD"]

        labels = ["Clustering stability (ARI)", "Topic robustness (Jaccard)"]
        means = [ari["mean"], jac["mean"]]
        stds = [ari["std"], jac["std"]]

        plt.figure(figsize=(8.5, 4.8))
        plt.bar(labels, means, yerr=stds, capsize=6)
        plt.title("Figure 4.13 — Robustness checks: clustering stability (ARI) and topic robustness (Jaccard)")
        plt.ylabel("Mean (± std)")
        plt.xticks(rotation=15, ha="right")
        plt.tight_layout()
        plt.savefig(figs_dir / "figure_4_13_robustness_ari_jaccard.png", dpi=200)
        plt.close()

        pd.DataFrame([
            {"metric": "ARI", **ari},
            {"metric": "Jaccard", **jac},
        ]).to_csv(tabs_dir / "stage18_robustness_metrics.csv", index=False, encoding="utf-8-sig")

    # -----------------------------
    # Report (markdown)
    # -----------------------------
    lines = []
    lines.append("# Stage 18 — Visuals report\n")
    lines.append("## Inputs\n")
    lines.append(f"- Stage 17 base merged: `{base_csv}`")
    if stage18_report and stage18_report.exists():
        lines.append(f"- Stage 18 report (for robustness parsing): `{stage18_report}`")
    else:
        lines.append("- Stage 18 report: *not found / robustness plot skipped*")
    lines.append("")
    lines.append("## Outputs\n")
    lines.append("### Figures\n")
    for p in sorted(figs_dir.glob("*.png")):
        lines.append(f"- `{p.name}`")
    lines.append("")
    lines.append("### Tables\n")
    for p in sorted(tabs_dir.glob("*.csv")):
        lines.append(f"- `{p.name}`")
    lines.append("")
    lines.append("## Notes\n")
    lines.append(f"- Harmonize 'European Union / Spain' -> 'Spain': `{HARMONIZE_EU_SPAIN}`")
    lines.append(f"- Disability thresholds used: {DISABILITY_THRESHOLDS}")
    report_md.write_text("\n".join(lines), encoding="utf-8")

    print("\n[OK] Stage 18 visuals completed.")
    print("[OK] Output dir:", out_dir)


if __name__ == "__main__":
    main()
