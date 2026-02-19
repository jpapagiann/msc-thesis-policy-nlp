import re
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from tabulate import tabulate  # type: ignore
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore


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


def load_row_mapping(mapping_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(mapping_csv)
    df.columns = [c.strip().lower() for c in df.columns]

    if "policy_id" not in df.columns:
        raise KeyError(f"[ERROR] mapping file missing policy_id. Columns: {df.columns.tolist()}")

    if "row_index" in df.columns:
        row_col = "row_index"
    elif "row_index_in_embeddings" in df.columns:
        row_col = "row_index_in_embeddings"
    else:
        raise KeyError(
            f"[ERROR] mapping file missing row index column. Columns: {df.columns.tolist()}\n"
            "Expected: row_index or row_index_in_embeddings"
        )

    df = df.rename(columns={row_col: "row_index"})
    df["row_index"] = df["row_index"].apply(safe_int)
    df["policy_id"] = df["policy_id"].apply(safe_int)

    if df["row_index"].isna().any():
        raise ValueError("[ERROR] row_index has non-integer values.")
    if df["policy_id"].isna().any():
        raise ValueError("[ERROR] policy_id has non-integer values.")

    return df[["row_index", "policy_id"]]


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def get_top_terms_for_doc(tfidf_row, feature_names, top_n=10):
    if tfidf_row.nnz == 0:
        return []
    idx = tfidf_row.indices
    vals = tfidf_row.data
    order = np.argsort(vals)[::-1]
    top_idx = idx[order][:top_n]
    return [feature_names[i] for i in top_idx]


def main():
    np.random.seed(42)

    TOP_REPRESENTATIVES_PER_CLUSTER = 5
    TOP_TERMS_PER_CLUSTER = 12
    TOP_SHARED_TERMS_FOR_EXPLAIN = 10

    project_root = Path(__file__).resolve().parents[1]
    outputs_root = project_root / "outputs"

    print("[INFO] Project root:", project_root)
    print("[INFO] Outputs root:", outputs_root)

    stage6_dir = find_latest_stage_dir(outputs_root, 6)
    stage8_dir = find_latest_stage_dir(outputs_root, 8)
    stage9_dir = find_latest_stage_dir(outputs_root, 9)
    stage10_dir = find_latest_stage_dir(outputs_root, 10)
    stage15_dir = find_latest_stage_dir(outputs_root, 15)

    print("[INFO] Latest Stage 6 dir :", stage6_dir)
    print("[INFO] Latest Stage 8 dir :", stage8_dir)
    print("[INFO] Latest Stage 9 dir :", stage9_dir)
    print("[INFO] Latest Stage 10 dir:", stage10_dir)
    print("[INFO] Latest Stage 15 dir:", stage15_dir)

    stage6_csv = stage6_dir / "policies_stage6_with_clean_text.csv"
    emb_path = stage8_dir / "stage8_embeddings.npy"
    mapping_path = stage8_dir / "stage8_embedding_row_mapping.csv"
    stage9_csv = stage9_dir / "policies_stage9_with_clusters.csv"
    stage10_csv = stage10_dir / "policies_stage10_with_topics.csv"

    for fp in [stage6_csv, emb_path, mapping_path, stage9_csv, stage10_csv]:
        if not fp.exists():
            raise FileNotFoundError(f"[ERROR] Missing: {fp}")

    rec_files = sorted(stage15_dir.glob("stage15_recommendations_for_policy_*.csv"))
    if not rec_files:
        raise FileNotFoundError(f"[ERROR] No stage15_recommendations_for_policy_*.csv found in {stage15_dir}")
    rec_csv = rec_files[0]

    df6 = pd.read_csv(stage6_csv)
    df9 = pd.read_csv(stage9_csv)
    df10 = pd.read_csv(stage10_csv)
    dfrec = pd.read_csv(rec_csv)

    if "policy_id" not in df6.columns or "policy_text_clean" not in df6.columns:
        raise KeyError("[ERROR] Stage 6 must contain policy_id and policy_text_clean")

    df6["policy_id"] = df6["policy_id"].apply(safe_int)
    df9["policy_id"] = df9["policy_id"].apply(safe_int)
    df10["policy_id"] = df10["policy_id"].apply(safe_int)

    cluster_col = None
    for c in df9.columns:
        if c.lower().startswith("cluster"):
            cluster_col = c
            break
    if cluster_col is None:
        raise KeyError(f"[ERROR] Could not find cluster column in Stage 9. Columns: {df9.columns.tolist()}")

    topic_col = None
    for c in df10.columns:
        if c.lower() in ["dominant_topic_id", "dominant_topic", "topic_id"]:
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

    base_cols = ["policy_id", "policy_name", "country", "admin_level", "Municipality", "Policy_type", "Link", "policy_text_clean"]
    missing_base = [c for c in base_cols if c not in df6.columns]
    if missing_base:
        raise KeyError(f"[ERROR] Stage 6 missing required columns for Stage 16: {missing_base}")

    base = df6[base_cols].copy()
    base = base.merge(df9[["policy_id", cluster_col]], on="policy_id", how="left")
    base = base.merge(df10[["policy_id", topic_col]], on="policy_id", how="left")

    if base[cluster_col].isna().any():
        raise ValueError("[ERROR] Some policies missing cluster after merge (Stage 9).")
    if base[topic_col].isna().any():
        raise ValueError("[ERROR] Some policies missing topic after merge (Stage 10).")

    emb = np.load(emb_path)
    mapping = load_row_mapping(mapping_path)
    id_to_row = dict(zip(mapping["policy_id"].values, mapping["row_index"].values))

    # -----------------------------
    # Part A: Representatives per cluster
    # -----------------------------
    clusters = sorted(base[cluster_col].unique().tolist())
    rep_rows = []

    for cl in clusters:
        cl_ids = base.loc[base[cluster_col] == cl, "policy_id"].tolist()
        cl_rows = [id_to_row[i] for i in cl_ids if i in id_to_row]
        if not cl_rows:
            continue

        cl_emb = emb[cl_rows]
        centroid = cl_emb.mean(axis=0)

        sims = []
        for pid in cl_ids:
            if pid not in id_to_row:
                continue
            r = id_to_row[pid]
            sims.append((pid, cosine_sim(emb[r], centroid)))

        sims.sort(key=lambda x: x[1], reverse=True)
        for pid, s in sims[:TOP_REPRESENTATIVES_PER_CLUSTER]:
            row = base[base["policy_id"] == pid].iloc[0]
            rep_rows.append({
                "cluster": cl,
                "policy_id": pid,
                "policy_name": row["policy_name"],
                "country": row["country"],
                "admin_level": row["admin_level"],
                "centroid_similarity": round(float(s), 4),
                "dominant_topic_id": row[topic_col],
                "Link": row["Link"],
            })

    reps_df = pd.DataFrame(rep_rows).sort_values(["cluster", "centroid_similarity"], ascending=[True, False])

    # -----------------------------
    # Part B: Top TF-IDF terms per cluster
    # -----------------------------
    texts = base["policy_text_clean"].fillna("").astype(str).tolist()

    vectorizer = TfidfVectorizer(
        max_features=6000,
        min_df=2,
        stop_words="english",
        ngram_range=(1, 2)
    )
    X = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()

    top_terms_rows = []
    for cl in clusters:
        idxs = base.index[base[cluster_col] == cl].tolist()
        if not idxs:
            continue
        Xc = X[idxs]
        mean_tfidf = np.asarray(Xc.mean(axis=0)).ravel()
        top_idx = np.argsort(mean_tfidf)[::-1][:TOP_TERMS_PER_CLUSTER]
        terms = [feature_names[i] for i in top_idx]
        top_terms_rows.append({
            "cluster": cl,
            "n_policies": int(len(idxs)),
            "top_terms": ", ".join(terms)
        })

    cluster_terms_df = pd.DataFrame(top_terms_rows).sort_values("cluster")

    # -----------------------------
    # Part C: Explain recommendations (ROBUST)
    # -----------------------------
    explain_df = pd.DataFrame()
    query_id = None

    if dfrec.empty:
        print("[WARN] Stage 15 recommendations file is empty (0 rows). Skipping recommendation explainability.")
    else:
        if "query_policy_id" not in dfrec.columns:
            raise KeyError("[ERROR] Stage 15 recommendations file missing query_policy_id column.")

        query_id = safe_int(dfrec["query_policy_id"].iloc[0])
        if query_id is None:
            raise ValueError("[ERROR] query_policy_id could not be parsed to int.")

        q_idx_list = base.index[base["policy_id"] == query_id].tolist()
        if not q_idx_list:
            raise ValueError(f"[ERROR] Query policy_id={query_id} not found in base table.")
        q_idx = q_idx_list[0]

        q_row = base.loc[q_idx]
        q_cluster = q_row[cluster_col]
        q_topic = q_row[topic_col]

        q_terms = set(get_top_terms_for_doc(X[q_idx], feature_names, top_n=TOP_SHARED_TERMS_FOR_EXPLAIN))

        explain_rows = []
        for _, r in dfrec.iterrows():
            pid = safe_int(r.get("policy_id"))
            if pid is None:
                continue

            cand_idx_list = base.index[base["policy_id"] == pid].tolist()
            if not cand_idx_list:
                continue
            cand_idx = cand_idx_list[0]
            cand_row = base.loc[cand_idx]

            cand_terms = set(get_top_terms_for_doc(X[cand_idx], feature_names, top_n=TOP_SHARED_TERMS_FOR_EXPLAIN))
            shared = sorted(list(q_terms.intersection(cand_terms)))[:TOP_SHARED_TERMS_FOR_EXPLAIN]

            explain_rows.append({
                "query_policy_id": query_id,
                "candidate_policy_id": pid,
                "candidate_policy_name": cand_row["policy_name"],
                "similarity": round(float(r.get("similarity", 0.0)), 4),
                "query_cluster": q_cluster,
                "candidate_cluster": cand_row[cluster_col],
                "query_topic": q_topic,
                "candidate_topic": cand_row[topic_col],
                "shared_tfidf_terms": ", ".join(shared),
                "candidate_country": cand_row["country"],
                "candidate_admin_level": cand_row["admin_level"],
                "candidate_link": cand_row["Link"],
            })

        explain_df = pd.DataFrame(explain_rows).sort_values("similarity", ascending=False)

    # -----------------------------
    # Save outputs
    # -----------------------------
    out_dir = make_output_dir(outputs_root, stage=16)
    print("[INFO] Output dir:", out_dir)

    reps_csv = out_dir / "stage16_cluster_representatives.csv"
    terms_csv = out_dir / "stage16_cluster_top_tfidf_terms.csv"
    qid_for_file = query_id if query_id is not None else "no_recs"
    explain_csv = out_dir / f"stage16_explain_recommendations_query_{qid_for_file}.csv"
    report_md = out_dir / "stage16_report.md"

    reps_df.to_csv(reps_csv, index=False, encoding="utf-8-sig")
    cluster_terms_df.to_csv(terms_csv, index=False, encoding="utf-8-sig")
    explain_df.to_csv(explain_csv, index=False, encoding="utf-8-sig")

    report = []
    report.append("# Stage 16 — Explainability\n")
    report.append("## Inputs (latest auto-detected)\n")
    report.append(f"- Stage 6 dir : `{stage6_dir}`")
    report.append(f"- Stage 8 dir : `{stage8_dir}`")
    report.append(f"- Stage 9 dir : `{stage9_dir}`")
    report.append(f"- Stage 10 dir: `{stage10_dir}`")
    report.append(f"- Stage 15 dir: `{stage15_dir}`\n")
    report.append(f"- Stage 15 recommendations file used: `{rec_csv.name}`\n")

    report.append("## Cluster representatives (closest to centroid)\n")
    report.append(tabulate(reps_df.head(15), headers="keys", tablefmt="github", showindex=False))

    report.append("\n## Cluster top TF-IDF terms\n")
    report.append(tabulate(cluster_terms_df, headers="keys", tablefmt="github", showindex=False))

    report.append("\n## Recommendation explainability\n")
    if dfrec.empty:
        report.append("- Stage 15 recommendations file had 0 rows, so explainability was skipped.\n")
        report.append("  (This often happens when Stage 15 filters remove all candidates.)\n")
    else:
        report.append(f"- query_policy_id: **{query_id}**\n")
        if not explain_df.empty:
            show_cols = [
                "candidate_policy_id", "candidate_policy_name", "similarity",
                "query_cluster", "candidate_cluster", "query_topic", "candidate_topic",
                "shared_tfidf_terms"
            ]
            report.append(tabulate(explain_df[show_cols].head(10), headers="keys", tablefmt="github", showindex=False))
        else:
            report.append("- No recommendations to explain (explain_df empty).")

    report.append("\n## Notes / Limitations\n")
    report.append(
        "- Representatives are chosen by cosine similarity to the cluster centroid (embedding space).\n"
        "- TF-IDF terms depend on preprocessing/stopwords and may not capture semantics fully.\n"
        "- Shared TF-IDF terms give a lightweight explanation for similarity-based recommendations.\n"
    )

    report_md.write_text("\n".join(report), encoding="utf-8")

    print("\n[OK] Stage 16 completed.")
    print("[OK] Saved cluster representatives:", reps_csv)
    print("[OK] Saved cluster TF-IDF terms:", terms_csv)
    print("[OK] Saved recommendation explanations:", explain_csv)
    print("[OK] Report:", report_md)


if __name__ == "__main__":
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 80)
    main()
