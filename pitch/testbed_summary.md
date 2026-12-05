# Reusability test bed (same command, zero code changes)

| dataset | rows | classes | exit | CV scheme | CV macro-F1 | Dummy | DecisionTree | hold-out macro-F1 | generated tests | dropped | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| breast_cancer | 455 | 2 | 0 | StratifiedKFold(5) | 0.9599 | 0.3851 | 0.8959 | – | 18 passed in 3.52s |  | 8.3 |
| wine | 142 | 3 | 0 | StratifiedKFold(5) | 0.9862 | 0.191 | 0.9464 | 1.0 | 18 passed in 3.43s | sample_id | 8.1 |
| iris | 120 | 3 | 0 | StratifiedKFold(5) | 0.95 | 0.1667 | 0.9166 | 0.9666 | 18 passed in 3.23s | sample_id | 7.4 |
| digits | 1437 | 10 | 0 | StratifiedKFold(5) | 0.9707 | 0.0184 | 0.8493 | 0.9667 | 18 passed in 4.75s | pixel_0_0, pixel_1_0, pixel_2_0, pixel_3_0, pixel_3_7, pixel_4_0, pixel_4_7, pixel_5_0, pixel_6_0, pixel_7_0, sample_id | 22.9 |
| messy | 3327 | 6 | 0 | StratifiedGroupKFold(5, groups=row_hash) | 0.9093 | 0.1185 | 0.8248 | 0.9304 | 18 passed in 4.57s | constant_col, record_uuid | 23.4 |
| messy_leak | 3328 | 6 | 0 | StratifiedGroupKFold(5, groups=row_hash) | 0.9107 | 0.1186 | 0.7584 | 0.9171 | 18 passed in 4.57s | constant_col, leak_col, record_uuid | 23.0 |
| messy_post | 3328 | 6 | 0 | StratifiedGroupKFold(5, groups=row_hash) | 0.9155 | 0.1186 | 0.8111 | 0.9022 | 18 passed in 4.19s | constant_col, final_assigned_team, record_uuid | 22.6 |

**All green:** yes
