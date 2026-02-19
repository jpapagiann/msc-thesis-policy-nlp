# analysis/visuals/scripts/results_visuals_stage10_topics.py

from __future__ import annotations

import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------
# Project paths (same logic as prior stages)
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[3]   # .../Thesis_NLP_Policies
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"

FIGURES_DIR = PROJECT_ROOT / "analysis" / "visuals" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _latest_stage10_folder(outputs_root: Path) -> Path:
    candidates = sorted(outputs_root.glob("outputs_stage10_*"))
    if not candidates:
        raise FileNotFoundError(
            f"Δεν βρέθηκε φάκελος outputs_stage10_* στο: {outputs_root}\n"
            "Έλεγξε ότι έχεις τρέξει Stage 10 και ότι γράφει outputs στο /outputs."
        )
    return candidates[-1]


def _harmonize_country_labels(series: pd.Series) -> pd.Series:
    """
    Harmonization όπως στα προηγούμενα visuals:
    κρατάμε country labels συγκρίσιμα μεταξύ pilots.
    """
    mapping = {
        "European Union / Spain": "Spain",   # fix the known case
        "EU / Spain": "Spain",
    }
    return series.replace(mapping)


# -----------------------------
# Visual 10.1 — Topic prevalence
# -----------------------------
def visual10_1_topic_prevalence(prevalence_csv: Path) -> Path:
    df = pd.read_csv(prevalence_csv)

    # expected columns: topic_id,count,pct
    required = {"topic_id", "pct"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Topic prevalence CSV missing columns: {missing}. Found: {list(df.columns)}")

    df = df.sort_values("pct", ascending=False)

    plt.figure()
    plt.bar(df["topic_id"].astype(str), df["pct"])
    plt.xlabel("Topic ID")
    plt.ylabel("Topic prevalence (%)")
    plt.title("Stage 10 — Topic prevalence (dominant topic)")

    out = FIGURES_DIR / "fig_4_4_stage10_topic_prevalence.png"
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    return out


# -----------------------------
# Visual 10.3 — Topic x Country distribution
# -----------------------------
def visual10_3_topic_by_country(policies_topics_csv: Path) -> tuple[Path, Path]:
    df = pd.read_csv(policies_topics_csv)

    required = {"country", "dominant_topic_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"policies_stage10_with_topics missing columns: {missing}. Found: {list(df.columns)}")

    df["country"] = _harmonize_country_labels(df["country"])

    # counts table: rows=countries, cols=topic_id
    pivot_counts = (
        df.pivot_table(index="country", columns="dominant_topic_id", aggfunc="size", fill_value=0)
        .sort_index()
    )

    # convert to row-wise percentages for comparability
    pivot_pct = pivot_counts.div(pivot_counts.sum(axis=1), axis=0) * 100.0

    # Heatmap-like plot using matplotlib imshow (no seaborn as per your usual style)
    plt.figure()
    plt.imshow(pivot_pct.values, aspect="auto")
    plt.yticks(range(len(pivot_pct.index)), pivot_pct.index)
    plt.xticks(range(len(pivot_pct.columns)), [str(c) for c in pivot_pct.columns], rotation=0)
    plt.xlabel("Dominant Topic ID")
    plt.ylabel("Country (harmonized pilots)")
    plt.title("Stage 10 — Topic distribution by country (% within-country)")
    plt.colorbar(label="% of policies")

    out_heatmap = FIGURES_DIR / "fig_4_5_stage10_topic_by_country_heatmap.png"
    plt.tight_layout()
    plt.savefig(out_heatmap, dpi=300)
    plt.close()

    # Stacked bar (%)
    plt.figure()
    bottom = None
    x = range(len(pivot_pct.index))
    for topic_id in pivot_pct.columns:
        vals = pivot_pct[topic_id].values
        if bottom is None:
            plt.bar(x, vals, label=str(topic_id))
            bottom = vals
        else:
            plt.bar(x, vals, bottom=bottom, label=str(topic_id))
            bottom = bottom + vals

    plt.xticks(x, pivot_pct.index, rotation=30, ha="right")
    plt.ylabel("% of policies (within-country)")
    plt.title("Stage 10 — Topic distribution by country (stacked %)")
    plt.legend(title="Topic ID", bbox_to_anchor=(1.02, 1), loc="upper left")

    out_stacked = FIGURES_DIR / "fig_4_6_stage10_topic_by_country_stacked.png"
    plt.tight_layout()
    plt.savefig(out_stacked, dpi=300)
    plt.close()

    return out_heatmap, out_stacked


def main():
    stage10_dir = _latest_stage10_folder(OUTPUTS_ROOT)

    prevalence_csv = stage10_dir / "stage10_topic_prevalence.csv"
    policies_topics_csv = stage10_dir / "policies_stage10_with_topics.csv"

    if not prevalence_csv.exists():
        raise FileNotFoundError(f"Missing: {prevalence_csv}")
    if not policies_topics_csv.exists():
        raise FileNotFoundError(f"Missing: {policies_topics_csv}")

    out1 = visual10_1_topic_prevalence(prevalence_csv)
    out2, out3 = visual10_3_topic_by_country(policies_topics_csv)

    print("Saved figures:")
    print(" -", out1)
    print(" -", out2)
    print(" -", out3)


if __name__ == "__main__":
    main()
