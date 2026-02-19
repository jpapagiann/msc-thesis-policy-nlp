# Stage 4 Report — Metadata vs Text Separation

## Objective
This stage explicitly separates policy metadata from textual content to support downstream NLP and ML analysis with full transparency.

## Input
- `outputs\outputs_stage2_20260115_144626\policies_stage2_missing_handled.csv` (Stage 2 canonical dataset)

## Metadata columns
```text
policy_id, policy_name, country, admin_level, Municipality, Policy_type, Link
```

## Textual columns
```text
Description, Program_Overview, Benefits_Included, Eligibility, detailed_eligibility_requirements, Beneficiaries, Required_documents, how_to_apply
```

## Validation checks
- All defined columns exist in the dataset.
- No overlap between metadata and textual columns.
- All dataset columns are assigned to exactly one group.

## Outputs
- Column schema snapshot: `stage4_column_schema.csv`

## Notes
- This explicit schema ensures interpretability and reproducibility.
- Any future column additions must be reflected in this stage.
