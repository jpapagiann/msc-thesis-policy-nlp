# Stage 1 Report — Data loading & initial profiling

## Dataset
- **Input file:** `data/policies.csv`
- **Rows:** 153
- **Columns:** 15

## Columns
```text
policy_id, policy_name, country, admin_level, Municipality, Policy_type, Description, Program_Overview, Benefits_Included, Eligibility, detailed_eligibility_requirements, Beneficiaries, Required_documents, how_to_apply, Link
```

## Data types (per column)
- Saved as: `stage1_dtypes.csv`

| column                            | dtype   |
|:----------------------------------|:--------|
| policy_id                         | int64   |
| policy_name                       | object  |
| country                           | object  |
| admin_level                       | object  |
| Municipality                      | object  |
| Policy_type                       | object  |
| Description                       | object  |
| Program_Overview                  | object  |
| Benefits_Included                 | object  |
| Eligibility                       | object  |
| detailed_eligibility_requirements | object  |
| Beneficiaries                     | object  |
| Required_documents                | object  |
| how_to_apply                      | object  |
| Link                              | object  |

## Missing values
- Saved as: `stage1_missingness.csv`

Top columns by missingness:

| column                            |   missing_count |   missing_pct |
|:----------------------------------|----------------:|--------------:|
| Beneficiaries                     |               0 |             0 |
| Benefits_Included                 |               0 |             0 |
| Description                       |               0 |             0 |
| Eligibility                       |               0 |             0 |
| Link                              |               0 |             0 |
| Municipality                      |               0 |             0 |
| Policy_type                       |               0 |             0 |
| Program_Overview                  |               0 |             0 |
| Required_documents                |               0 |             0 |
| admin_level                       |               0 |             0 |
| country                           |               0 |             0 |
| detailed_eligibility_requirements |               0 |             0 |
| how_to_apply                      |               0 |             0 |
| policy_id                         |               0 |             0 |
| policy_name                       |               0 |             0 |

## Canonical export for downstream stages
- Downstream stages must load the Stage 1 exported dataset to avoid CSV parsing inconsistencies.
- Saved as: `policies_stage1_loaded.csv`

## Notes
- No data cleaning is performed in Stage 1; this stage is diagnostic only.
- Missing value handling will be performed in Stage 2 under the rule: NaN → '' for text fields only.
