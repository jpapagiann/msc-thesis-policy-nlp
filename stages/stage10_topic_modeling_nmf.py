import os
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer # type: ignore
from sklearn.decomposition import NMF # type: ignore

# DEBUG (runs as soon as the file is executed)
print("[DEBUG] stage10 imported/executed:", __file__)

# -----------------------------
# Stage 10: Topic modeling (TF-IDF + NMF)
# - Use policy_text_clean (Stage 6)
# - Try multiple n_topics
# - Save top terms per topic
# - Assign dominant topic per policy
# -----------------------------
STAGE = 10
RANDOM_STATE = 42

TOPIC_MIN = 5
TOPIC_MAX = 12
TOP_TERMS = 12

# TF-IDF settings (simple + transparent)
MAX_FEATURES = 8000
NGRAM_RANGE = (1, 2)
MIN_DF = 2
MAX_DF = 0.90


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
    # DEBUG (confirms we actually entered main)
    print("[DEBUG] stage10 main() entered")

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

    in_path = os.path.join(stage6_dir, "policies_stage6_with_clean_text.csv")
    if not os.path.exists(in_path):
        raise FileNotFoundError(f"[ERROR] Stage 6 dataset not found at:\n{in_path}")

    print(f"[INFO] Using Stage 6 input: {in_path}")
    df = pd.read_csv(in_path)

    if "policy_id" not in df.columns:
        raise ValueError("[ERROR] Missing required column: policy_id")
    if "policy_text_clean" not in df.columns:
        raise ValueError("[ERROR] Missing required column: policy_text_clean")

    texts = df["policy_text_clean"].astype(str).tolist()
    n_docs = len(texts)
    print(f"[INFO] Documents: {n_docs}")

    # ---- TF-IDF ----
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,
        min_df=MIN_DF,
        max_df=MAX_DF,
        lowercase=True,
        strip_accents=None,  # keep as-is (texts are English; avoid over-processing)
    )
    X_tfidf = vectorizer.fit_transform(texts)
    feature_names = np.array(vectorizer.get_feature_names_out())

    print(f"[INFO] TF-IDF matrix shape: {X_tfidf.shape}")
    print(
        f"[INFO] TF-IDF settings: max_features={MAX_FEATURES}, "
        f"ngram_range={NGRAM_RANGE}, min_df={MIN_DF}, max_df={MAX_DF}"
    )

    # ---- Try multiple topic counts ----
    scores = []
    best_n_topics = None
    best_recon = None  # lower is better (reconstruction error)

    for n_topics in range(TOPIC_MIN, TOPIC_MAX + 1):
        nmf = NMF(
            n_components=n_topics,
            random_state=RANDOM_STATE,
            init="nndsvda",
            max_iter=400,
            alpha_W=0.0,
            alpha_H=0.0,
            l1_ratio=0.0,
        )
        W_tmp = nmf.fit_transform(X_tfidf)
        recon = float(nmf.reconstruction_err_)

        scores.append({"n_topics": n_topics, "reconstruction_error": recon})
        print(f"[INFO] n_topics={n_topics:02d} reconstruction_error={recon:.4f}")

        if best_recon is None or recon < best_recon:
            best_recon = recon
            best_n_topics = n_topics

    scores_df = pd.DataFrame(scores).sort_values("n_topics")
    scores_path = os.path.join(out_dir, "stage10_nmf_topic_scores.csv")
    scores_df.to_csv(scores_path, index=False)

    # NOTE: reconstruction error tends to decrease with more topics.
    # We'll select a reasonable topic count by a simple heuristic:
    # choose the smallest n_topics within 2% of the best reconstruction error.
    threshold = best_recon * 1.02
    selected_n_topics = int(
        scores_df[scores_df["reconstruction_error"] <= threshold]["n_topics"].min()
    )

    print("\n[INFO] Topic count selection:")
    print(f"- best (lowest) reconstruction_error = {best_recon:.4f} at n_topics={best_n_topics}")
    print(f"- selected_n_topics (smallest within +2% of best) = {selected_n_topics}")

    # ---- Fit final NMF with selected_n_topics ----
    final_nmf = NMF(
        n_components=selected_n_topics,
        random_state=RANDOM_STATE,
        init="nndsvda",
        max_iter=500,
    )
    W = final_nmf.fit_transform(X_tfidf)  # (docs x topics)
    H = final_nmf.components_             # (topics x terms)

    # ---- Top terms per topic ----
    top_terms_rows = []
    for topic_id in range(selected_n_topics):
        weights = H[topic_id]
        top_idx = np.argsort(weights)[::-1][:TOP_TERMS]
        terms = feature_names[top_idx]
        term_weights = weights[top_idx]

        for rank, (t, w) in enumerate(zip(terms, term_weights), start=1):
            top_terms_rows.append(
                {"topic_id": topic_id, "rank": rank, "term": str(t), "weight": float(w)}
            )

    top_terms_df = pd.DataFrame(top_terms_rows)
    top_terms_path = os.path.join(out_dir, "stage10_top_terms_per_topic.csv")
    top_terms_df.to_csv(top_terms_path, index=False)

    # ---- Dominant topic per policy ----
    dominant_topic = W.argmax(axis=1)
    dominant_score = W.max(axis=1)

    out_df = df[["policy_id", "policy_name", "country", "admin_level"]].copy()
    out_df["dominant_topic_id"] = dominant_topic.astype(int)
    out_df["dominant_topic_score"] = dominant_score.astype(float)

    topics_path = os.path.join(out_dir, "policies_stage10_with_topics.csv")
    out_df.to_csv(topics_path, index=False)

    # ---- Topic prevalence table ----
    topic_counts = pd.Series(dominant_topic).value_counts().sort_index()
    topic_prev = topic_counts.reset_index()
    topic_prev.columns = ["topic_id", "count"]
    topic_prev["pct"] = (topic_prev["count"].astype(float) / float(n_docs) * 100.0).round(2)

    topic_prev_path = os.path.join(out_dir, "stage10_topic_prevalence.csv")
    topic_prev.to_csv(topic_prev_path, index=False)

    # ---- Report ----
    report_path = os.path.join(out_dir, "stage10_report.md")
    lines = []
    lines.append("# Stage 10 Report — Topic modeling (TF-IDF + NMF)")
    lines.append("")
    lines.append("## Objective")
    lines.append(
        "Discover latent topics in policy texts using TF-IDF features and NMF as a transparent baseline topic model."
    )
    lines.append("")
    lines.append("## Input")
    lines.append(f"- Stage 6 dataset: `{in_path}`")
    lines.append("- Text column: `policy_text_clean`")
    lines.append("")
    lines.append("## TF-IDF settings")
    lines.append(f"- max_features: {MAX_FEATURES}")
    lines.append(f"- ngram_range: {NGRAM_RANGE}")
    lines.append(f"- min_df: {MIN_DF}")
    lines.append(f"- max_df: {MAX_DF}")
    lines.append("")
    lines.append("## Topic model")
    lines.append("- Model: NMF")
    lines.append(f"- Topics tried: {TOPIC_MIN}–{TOPIC_MAX}")
    lines.append(
        f"- Selected topics: **{selected_n_topics}** (smallest within +2% of best reconstruction error)"
    )
    lines.append(f"- random_state: {RANDOM_STATE}")
    lines.append("")
    lines.append("## Outputs")
    lines.append(f"- Topic score table: `{os.path.basename(scores_path)}`")
    lines.append(f"- Top terms per topic: `{os.path.basename(top_terms_path)}`")
    lines.append(f"- Policy-topic assignments: `{os.path.basename(topics_path)}`")
    lines.append(f"- Topic prevalence: `{os.path.basename(topic_prev_path)}`")
    lines.append("")
    lines.append("## Notes / Limitations")
    lines.append("- Reconstruction error typically decreases with more topics; selection is heuristic.")
    lines.append(
        "- Topics require qualitative interpretation (naming) based on top terms and representative documents (Stage 16)."
    )
    lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n[INFO] Stage 10 artifacts saved:")
    print(f"- Topic scores: {scores_path}")
    print(f"- Top terms per topic: {top_terms_path}")
    print(f"- Policy-topic assignments: {topics_path}")
    print(f"- Topic prevalence: {topic_prev_path}")
    print(f"- Report: {report_path}")


if __name__ == "__main__":
    main()
