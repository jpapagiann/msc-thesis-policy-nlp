# Stage 12 — Cross-country mapping

## Inputs (latest auto-detected)

- Stage 9 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage9_20260116_011937`
- Stage 10 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage10_20260116_124917`

## Dataset summary

- Rows: 153
- Countries: 6
- Missing dominant_topic_id after merge: 0

## Policies per country (counts)

| country                |   n_policies |
|------------------------|--------------|
| Cyprus                 |           31 |
| European Union / Spain |            1 |
| France                 |           25 |
| Greece                 |           31 |
| Italy                  |           40 |
| Spain                  |           25 |

## country x cluster_kmeans (counts)

| country                |   0 |   1 |   2 |
|------------------------|-----|-----|-----|
| Cyprus                 |   6 |  16 |   9 |
| European Union / Spain |   0 |   0 |   1 |
| France                 |   6 |  10 |   9 |
| Greece                 |   5 |  10 |  16 |
| Italy                  |   9 |  14 |  17 |
| Spain                  |   6 |   8 |  11 |

## country x cluster_kmeans (row %)

| country                |     0 |     1 |      2 |
|------------------------|-------|-------|--------|
| Cyprus                 | 19.35 | 51.61 |  29.03 |
| European Union / Spain |  0    |  0    | 100    |
| France                 | 24    | 40    |  36    |
| Greece                 | 16.13 | 32.26 |  51.61 |
| Italy                  | 22.5  | 35    |  42.5  |
| Spain                  | 24    | 32    |  44    |

## country x dominant_topic_id (counts)

| country                |   0 |   1 |   2 |   3 |   4 |   5 |   6 |   7 |   8 |   9 |
|------------------------|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| Cyprus                 |   0 |   6 |  10 |   0 |   2 |  11 |   2 |   0 |   0 |   0 |
| European Union / Spain |   0 |   1 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |   0 |
| France                 |   2 |   1 |   4 |   2 |   1 |   0 |   0 |   3 |   7 |   5 |
| Greece                 |   0 |   0 |   5 |  11 |   0 |   0 |  10 |   3 |   0 |   2 |
| Italy                  |   5 |   2 |   6 |   4 |   2 |   0 |   2 |   5 |   6 |   8 |
| Spain                  |   0 |   4 |   6 |   1 |   7 |   0 |   0 |   5 |   0 |   2 |

## country x dominant_topic_id (row %)

| country                |    0 |      1 |     2 |     3 |     4 |     5 |     6 |     7 |   8 |     9 |
|------------------------|------|--------|-------|-------|-------|-------|-------|-------|-----|-------|
| Cyprus                 |  0   |  19.35 | 32.26 |  0    |  6.45 | 35.48 |  6.45 |  0    |   0 |  0    |
| European Union / Spain |  0   | 100    |  0    |  0    |  0    |  0    |  0    |  0    |   0 |  0    |
| France                 |  8   |   4    | 16    |  8    |  4    |  0    |  0    | 12    |  28 | 20    |
| Greece                 |  0   |   0    | 16.13 | 35.48 |  0    |  0    | 32.26 |  9.68 |   0 |  6.45 |
| Italy                  | 12.5 |   5    | 15    | 10    |  5    |  0    |  5    | 12.5  |  15 | 20    |
| Spain                  |  0   |  16    | 24    |  4    | 28    |  0    |  0    | 20    |   0 |  8    |

## Notes / Limitations

- This is descriptive mapping (counts/percentages). It does not prove causal differences between countries.
- Topic IDs are model-dependent (NMF) and may change if preprocessing or number of topics changes.
- Cluster IDs are KMeans labels; interpret with representative policies (Stage 16).
