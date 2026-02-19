Policy Intelligence NLP Pipeline

MSc Thesis — NTUA

This repository contains the full implementation of a modular NLP and Machine Learning pipeline developed for the MSc thesis:

NLP & Machine Learning Analysis of Energy Poverty and Disability Policies in Five European Countries

The system analyses 153 policy documents from Spain, France, Italy, Cyprus, and Greece and constructs a multi-stage Policy Intelligence framework combining semantic modelling, clustering, topic modelling, administrative burden assessment, and disability-sensitive policy detection.

Research Context

The pipeline was developed within the Decision Support Systems Laboratory (NTUA) and supports analytical work conducted in the ASSERT project.

The objective is to move from descriptive policy mapping to computational policy intelligence.

Pipeline Architecture

The workflow follows an 18-stage modular architecture:

Data preparation

Stage 1 — Profiling

Stage 2 — Missing analysis

Stage 3 — Deduplication

Stage 4 — Schema harmonisation

Stage 5 — Policy text construction

Stage 6 — Lightweight preprocessing

Stage 7 — Quality control

Semantic modelling

Stage 8 — Semantic similarity (Sentence-BERT embeddings)

Stage 9 — Clustering (K-Means + evaluation)

Stage 10 — Topic modelling (NMF)

Policy intelligence layers

Stage 11 — Administrative level stratification

Stage 12 — Cross-country mapping

Stage 13 — Disability-sensitive detection

Stage 14 — Administrative burden scoring

Stage 15 — Policy recommendation signals

Stage 16 — Explainability layer

Stage 17 — Human-in-the-loop validation

Stage 18 — Robustness, bias analysis and visual reporting

Repository Structure
stages/           → Stage scripts (Stage 0–18)
outputs/          → Timestamped stage outputs
analysis/visuals/ → Figures used in the thesis
tables/           → Aggregated analytical tables
data/             → Lightweight dataset sample
scripts/          → Utility plotting scripts
requirements.txt  → Environment specification


Large raw policy documents and heavy embedding artifacts are excluded.

Outputs

Each stage generates timestamped reproducible outputs including:

intermediate datasets

evaluation metrics

audit samples

policy intelligence indicators

figures and tables used in the thesis

Stage reports (stageX_report.md) provide methodological traceability.

Reproducibility

The pipeline is fully reproducible using the provided scripts and environment specification.

To recreate the environment:

pip install -r requirements.txt


Stages can be executed sequentially using the scripts in stages/.

Heavy raw policy files are not included due to licensing and storage constraints.

Methodological Contribution

The repository operationalises a Policy Intelligence System that integrates:

semantic embeddings

unsupervised structure discovery

rule-based disability detection

administrative burden quantification

cross-country comparative analytics

explainability and robustness analysis

This moves policy analysis toward computational decision support.

Author

Ioannis Papagiannopoulos
MSc Data Science & Machine Learning — NTUA

Citation

If using this work, please reference the MSc thesis (NTUA).

Status

Research prototype — active development.
