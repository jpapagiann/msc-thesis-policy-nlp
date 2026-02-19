# Stage 3 Report — Uniqueness & duplicates

## Input / Output
- **Input (Stage 2 canonical):** `outputs\outputs_stage2_20260115_144626\policies_stage2_missing_handled.csv`

## policy_id uniqueness
- Rows: 153
- Unique policy_id: 153
- Duplicate policy_id rows: 0
- File: `stage3_duplicates_by_policy_id.csv`

## Exact duplicates by policy_name (case-insensitive)
- Duplicate name rows: 2
- File: `stage3_duplicates_by_policy_name_exact.csv`

## Near-duplicate title candidates (heuristic)
- Method: difflib.SequenceMatcher on lowercased, stripped policy_name.
- Similarity threshold: 0.92
- Candidate pairs: 1
- File: `stage3_near_duplicate_title_candidates.csv`

## Notes
- No rows were removed or modified in Stage 3 (diagnostic stage).
- Semantic similarity across full texts is handled later in Stage 8.
