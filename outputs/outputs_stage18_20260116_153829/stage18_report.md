# Stage 18 — Error analysis, bias discussion, and robustness checks

## Inputs (latest auto-detected)

- Stage 6 dir : `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage6_20260115_220949`
- Stage 8 dir : `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage8_20260116_010616`
- Stage 9 dir : `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage9_20260116_011937`
- Stage 10 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage10_20260116_124917`
- Stage 11 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage11_20260116_134835`
- Stage 12 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage12_20260116_135310`
- Stage 13 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage13_20260116_142435`
- Stage 14 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage14_20260116_143108`
- Stage 17 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage17_20260116_151643`

## A) Dataset imbalances (counts)

### Country distribution

| country                |   n |
|------------------------|-----|
| Italy                  |  40 |
| Greece                 |  31 |
| Cyprus                 |  31 |
| France                 |  25 |
| Spain                  |  25 |
| European Union / Spain |   1 |

### Admin level distribution

| admin_level   |   n |
|---------------|-----|
| National      | 105 |
| Municipal     |  48 |

### Cluster distribution

|   cluster_kmeans |   n |
|------------------|-----|
|                2 |  63 |
|                1 |  58 |
|                0 |  32 |

### Topic distribution

|   dominant_topic_id |   n |
|---------------------|-----|
|                   2 |  31 |
|                   3 |  18 |
|                   9 |  17 |
|                   7 |  16 |
|                   6 |  14 |
|                   1 |  14 |
|                   8 |  13 |
|                   4 |  12 |
|                   5 |  11 |
|                   0 |   7 |

## B) Cross-tabs (percentages)

### Country x Cluster (row %) 

| country                |     0 |     1 |      2 |
|------------------------|-------|-------|--------|
| Cyprus                 | 19.35 | 51.61 |  29.03 |
| European Union / Spain |  0    |  0    | 100    |
| France                 | 24    | 40    |  36    |
| Greece                 | 16.13 | 32.26 |  51.61 |
| Italy                  | 22.5  | 35    |  42.5  |
| Spain                  | 24    | 32    |  44    |

### Admin level x Cluster (row %) 

| admin_level   |     0 |     1 |     2 |
|---------------|-------|-------|-------|
| Municipal     | 54.17 |  0    | 45.83 |
| National      |  5.71 | 55.24 | 39.05 |

## C) Sensitivity analyses

### Disability score thresholds (pct of policies >= threshold by country)

| country                |   pct_policies_ge_threshold |   threshold |
|------------------------|-----------------------------|-------------|
| Cyprus                 |                       96.77 |         0.4 |
| European Union / Spain |                        0    |         0.4 |
| France                 |                       72    |         0.4 |
| Greece                 |                       48.39 |         0.4 |
| Italy                  |                       60    |         0.4 |
| Spain                  |                       80    |         0.4 |
| Cyprus                 |                       45.16 |         0.7 |
| European Union / Spain |                        0    |         0.7 |
| France                 |                       32    |         0.7 |
| Greece                 |                       19.35 |         0.7 |
| Italy                  |                       35    |         0.7 |
| Spain                  |                       52    |         0.7 |

### Administrative burden bands (counts)

Country x Burden band

| country                |   low |   medium |   high |
|------------------------|-------|----------|--------|
| Cyprus                 |    11 |       19 |      1 |
| European Union / Spain |     1 |        0 |      0 |
| France                 |    17 |        8 |      0 |
| Greece                 |    21 |       10 |      0 |
| Italy                  |    35 |        5 |      0 |
| Spain                  |    11 |       14 |      0 |

Admin level x Burden band

| admin_level   |   low |   medium |   high |
|---------------|-------|----------|--------|
| Municipal     |    30 |       18 |      0 |
| National      |    66 |       38 |      1 |

## D) Robustness checks

### Clustering stability (bootstrap ARI vs original labels)

|   BOOTSTRAP_RUNS |   BOOTSTRAP_FRAC |   k |   ARI_mean |   ARI_std |   ARI_min |   ARI_max |
|------------------|------------------|-----|------------|-----------|-----------|-----------|
|               30 |              0.8 |   3 |   0.797302 |  0.161371 |  0.524131 |         1 |

Interpretation: Higher ARI indicates more stable clustering under resampling.


### Topic robustness (bootstrap Jaccard of top terms)

|   BOOTSTRAP_RUNS |   BOOTSTRAP_FRAC |   n_topics |   top_terms |   jaccard_mean |   jaccard_std |   jaccard_min |   jaccard_max |
|------------------|------------------|------------|-------------|----------------|---------------|---------------|---------------|
|               30 |              0.8 |         10 |          12 |        0.38337 |      0.065452 |      0.220974 |      0.513921 |

Interpretation: Higher Jaccard indicates more consistent topic top-terms under resampling.


## E) Bias / limitations (thesis-ready bullets)

- **Sampling bias**: the dataset is curated from publicly available policies and may under-represent informal/local practices.
- **Country imbalance**: differences in policy counts per country can bias cluster/topic prevalence comparisons.
- **Admin-level imbalance**: uneven distribution of national vs municipal policies affects stratified conclusions.
- **Text availability / richness**: policies with more detailed text may dominate similarity, clustering, and topics.
- **Keyword heuristics (Stage 13)**: may create false positives/negatives for disability-sensitive detection; requires manual validation.
- **Administrative burden proxy (Stage 14)**: score is a proxy derived from textual cues; not a direct measure of real administrative effort.
- **Unsupervised model limits**: clusters/topics are descriptive groupings, not causal or normative assessments.
- **Stability**: robustness checks provide evidence of stability, but results can vary with preprocessing choices and model hyperparameters.
