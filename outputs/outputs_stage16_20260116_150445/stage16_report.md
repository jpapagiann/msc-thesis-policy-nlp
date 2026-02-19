# Stage 16 — Explainability

## Inputs (latest auto-detected)

- Stage 6 dir : `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage6_20260115_220949`
- Stage 8 dir : `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage8_20260116_010616`
- Stage 9 dir : `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage9_20260116_011937`
- Stage 10 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage10_20260116_124917`
- Stage 15 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage15_20260116_144729`

- Stage 15 recommendations file used: `stage15_recommendations_for_policy_1.csv`

## Cluster representatives (closest to centroid)

|   cluster |   policy_id | policy_name                                                                      | country   | admin_level   |   centroid_similarity |   dominant_topic_id | Link                                                                                                                                                                                                     |
|-----------|-------------|----------------------------------------------------------------------------------|-----------|---------------|-----------------------|---------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
|         0 |          67 | Municipality of Arezzo – Accessibility & Social Support                          | Italy     | Municipal     |                0.8729 |                   9 | https://www.comune.arezzo.it                                                                                                                                                                             |
|         0 |          31 | Disability Accessibility & Civil Protection Upgrades in Kifisia                  | Greece    | Municipal     |                0.837  |                   2 | https://kifissia.gr                                                                                                                                                                                      |
|         0 |         150 | Participatory Accessibility Mapping and Infrastructure Improvements in Aradippou | Cyprus    | Municipal     |                0.8332 |                   2 | https://aradippou.org.cy/                                                                                                                                                                                |
|         0 |          51 | M5C2 – Social Infrastructures, Family, Community and Third Sector                | Italy     | National      |                0.8203 |                   8 | https://www.lavoro.gov.it/strumenti-e-servizi/Attuazione-Interventi-PNRR/Pagine/M5C2                                                                                                                     |
|         0 |          27 | Accessibility & Disability Support in Athens                                     | Greece    | Municipal     |                0.8145 |                   2 | https://www.cityofathens.gr                                                                                                                                                                              |
|         1 |         145 | Financial Assistance for Organisations of Persons with Disabilities              | Cyprus    | National      |                0.8505 |                   4 | Department for Social Inclusion of Persons with Disabilities (DSID) | DEPARTMENT FOR SOCIAL INCLUSION OF PERSONS WITH DISABILITIES - Financial Assistance for Organisations of Persons with Disabilities |
|         1 |         113 | Aids and Subsidies for Program Implementation                                    | Spain     | National      |                0.8368 |                   4 | https://www.hacienda.gob.es                                                                                                                                                                              |
|         1 |          83 | PCH – Prestation de compensation du handicap (Disability Compensation Allowance) | France    | National      |                0.8245 |                   0 | https://www.service-public.fr/particuliers/vosdroits/F14202                                                                                                                                              |
|         1 |          24 | Financial Assistance for People with Visual Impairments                          | Greece    | National      |                0.8226 |                   6 | https://www.opeka.gr                                                                                                                                                                                     |
|         1 |          17 | Mobility Allowance                                                               | Greece    | National      |                0.8193 |                   6 | https://www.opeka.gr                                                                                                                                                                                     |
|         2 |          47 | Municipality of Parma – Energy Support and Citizen Training                      | Italy     | Municipal     |                0.8641 |                   7 | https://www.comune.parma.it                                                                                                                                                                              |
|         2 |         107 | Municipality of Igualada – Local Energy Poverty Actions                          | Spain     | Municipal     |                0.8476 |                   7 | https://www.igualada.cat/                                                                                                                                                                                |
|         2 |          73 | Energy Saving Certificates (EECs)                                                | France    | National      |                0.8399 |                   3 | https://www.ecologie.gouv.fr/certificats-deconomies-denergie                                                                                                                                             |
|         2 |          69 | Municipality of Parma – Collaboration with ANMIC & Energy Advice                 | Italy     | Municipal     |                0.8358 |                   7 | https://www.comune.parma.it                                                                                                                                                                              |
|         2 |         104 | Municipality of Esplugues de Llobregat – Esplugues Energia                       | Spain     | Municipal     |                0.8356 |                   7 | https://www.esplugues.cat/serveis/directori-serveis/esplugues-energia/                                                                                                                                   |

## Cluster top TF-IDF terms

|   cluster |   n_policies | top_terms                                                                                                                                     |
|-----------|--------------|-----------------------------------------------------------------------------------------------------------------------------------------------|
|         0 |           32 | accessibility, municipal, services, disabilities, social, residents, pwd, access, housing, disability, inclusion, support                     |
|         1 |           58 | disabilities, persons, disability, severe, employment, medical, eligibility, persons disabilities, financial, individuals, allowance, support |
|         2 |           63 | energy, households, vulnerable, income, electricity, vulnerable households, social, eligibility, national, municipal, bills, support          |

## Recommendation explainability

- Stage 15 recommendations file had 0 rows, so explainability was skipped.

  (This often happens when Stage 15 filters remove all candidates.)


## Notes / Limitations

- Representatives are chosen by cosine similarity to the cluster centroid (embedding space).
- TF-IDF terms depend on preprocessing/stopwords and may not capture semantics fully.
- Shared TF-IDF terms give a lightweight explanation for similarity-based recommendations.
