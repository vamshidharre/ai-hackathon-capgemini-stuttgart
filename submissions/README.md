Saved submissions (row_id,contact; 15,944 rows; validated with automl.validate_submission + official evaluate.py parser):

- `submission_v1.csv` - final run `final-v1-contact` (tag v1.0): mean(lgbm_p2, lgbm_p1), strict split-signature CV macro-F1 0.911, duplicate-aware CV 0.958, test-mix estimate 0.925
- `submission_mvp.csv` - first valid MVP run (safety net)
- `submission_v2.csv` - experiment run `final-v2-contact` with P2+P3 (cheaper pair, strict CV 0.909, bal.acc 0.920, 388 s); NOT the default model any more (see DECISIONS #17). Use v1.
