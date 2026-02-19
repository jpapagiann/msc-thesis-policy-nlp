# Stage 14 — Administrative burden (proxy score 0–1)

## Input (latest auto-detected)

- Stage 6 dir: `C:\Users\ipapagiannopoulos\OneDrive - EPU-NTUA\Επιφάνεια εργασίας\Διπλωματική\Thesis_NLP_Policies\outputs\outputs_stage6_20260115_220949`

## Heuristic definition

- docs_burden = clamp( doc_hits/6 + doc_list_separators/10 )
- steps_burden = clamp( proc_hits/8 )
- eligibility_burden = clamp( elig_hits/8 )
- admin_burden_score = 0.45*docs + 0.35*steps + 0.20*eligibility

## Score summary stats

| stat   |   value |
|--------|---------|
| count  | 153     |
| mean   |   0.305 |
| std    |   0.158 |
| min    |   0     |
| 25%    |   0.195 |
| 50%    |   0.284 |
| 75%    |   0.428 |
| max    |   0.675 |

## Burden band counts

| burden_band   |   n_policies |
|---------------|--------------|
| low           |           96 |
| medium        |           56 |
| high          |            1 |

## Top 20 highest burden policies

|   policy_id | policy_name                                                                                       | country   | admin_level   |   admin_burden_score |   docs_burden |   steps_burden |   eligibility_burden |
|-------------|---------------------------------------------------------------------------------------------------|-----------|---------------|----------------------|---------------|----------------|----------------------|
|         125 | Provision of Financial Incentives: Roof thermal insulation                                        | Cyprus    | National      |                0.675 |         1     |          0.5   |                0.25  |
|         124 | Provision of Financial Incentives: household PV                                                   | Cyprus    | National      |                0.65  |         1     |          0.5   |                0.125 |
|         126 | Provision of Financial Incentives: Air-conditioning units                                         | Cyprus    | National      |                0.65  |         1     |          0.5   |                0.125 |
|         142 | Disability Parking Card Scheme (Blue Badge)                                                       | Cyprus    | National      |                0.606 |         1     |          0.375 |                0.125 |
|         139 | Allowance to Persons with Disability for the Provision of a Car                                   | Cyprus    | National      |                0.581 |         1     |          0.375 |                0     |
|         147 | Vacation Subsidy Scheme for Disabled People                                                       | Cyprus    | National      |                0.581 |         1     |          0.375 |                0     |
|         143 | Financial Assistance Scheme for the Provision of Technical Means, Instruments and Other Aids      | Cyprus    | National      |                0.581 |         1     |          0.375 |                0     |
|           1 | Social Tariff Scheme – Mitigating the Impact of the Energy Crisis                                 | Greece    | National      |                0.581 |         1     |          0.375 |                0     |
|           4 | Recycling Heat Switches                                                                           | Greece    | National      |                0.566 |         0.967 |          0.375 |                0     |
|          15 | Municipal Energy Assistance in Komotini                                                           | Greece    | Municipal     |                0.566 |         0.967 |          0.375 |                0     |
|          97 | Social Electric Bonds (BSE)                                                                       | Spain     | National      |                0.562 |         1     |          0.25  |                0.125 |
|         127 | Measures to protect energy-vulnerable consumers (non-disconnection/reconnection for medical risk) | Cyprus    | National      |                0.562 |         1     |          0.25  |                0.125 |
|         123 | Special Public Utility Tariff 08                                                                  | Cyprus    | National      |                0.544 |         1     |          0.125 |                0.25  |
|         133 | Severe Motor Disability Allowance Scheme                                                          | Cyprus    | National      |                0.538 |         1     |          0.25  |                0     |
|         134 | Care Allowance Scheme for Paraplegic & Quadriplegic Persons                                       | Cyprus    | National      |                0.538 |         1     |          0.25  |                0     |
|         140 | Scheme for the Provision of Financial Assistance for the Purchase of a Wheelchair                 | Cyprus    | National      |                0.538 |         1     |          0.25  |                0     |
|         112 | Fiscal Bonuses for Self-Employment (Reductions & Bonuses)                                         | Spain     | National      |                0.519 |         1     |          0.125 |                0.125 |
|          14 | Municipal Energy Support in Veria                                                                 | Greece    | Municipal     |                0.503 |         0.867 |          0.25  |                0.125 |
|          99 | Energy Renovation Programs                                                                        | Spain     | National      |                0.498 |         0.8   |          0.25  |                0.25  |
|          82 | AAH – Allocation aux adultes handicapés (Allowance for Adults with Disabilities)                  | France    | National      |                0.494 |         1     |          0.125 |                0     |

## Notes / Limitations

- This is a proxy indicator based on keywords and simple saturation thresholds.
- It should be validated via human review (Stage 17) and discussed in limitations (Stage 18).
