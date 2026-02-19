# Stage 2 Report — Missing values handling

## Rule applied
- No artificial imputation was performed.
- For **text fields only** (object dtype), missing values were converted: **NaN → ''**.

## Input / Output
- **Input (Stage 1 canonical):** `outputs\outputs_stage1_20260115_143710\policies_stage1_loaded.csv`
- **Output dataset:** `policies_stage2_missing_handled.csv`

## Text fields detected
```text
policy_name, country, admin_level, Municipality, Policy_type, Description, Program_Overview, Benefits_Included, Eligibility, detailed_eligibility_requirements, Beneficiaries, Required_documents, how_to_apply, Link
```

## Missingness (before)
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

## Missingness (after)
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

## Columns affected by NaN→''
_No text columns contained NaN values in the Stage 1 canonical export._

## Notes
- Stage 2 standardizes missing-text handling for downstream NLP steps.
- No columns were removed in this stage.