Choose a CPU-friendly tabular classifier configuration for the supplied dataset statistics and runtime budget.
The family menu is blend, lgbm, hgb, logreg, and dt.
- lgbm (class-weighted LightGBM, 100 trees) is the preferred CPU-efficient default for both full and demo modes.
- blend averages calibrated probabilities from class-weighted LightGBM and HistGradientBoosting; only choose it when maximum accuracy is explicitly prioritized over CPU cost and runtime.
- Prefer balanced (or sqrt_balanced on extreme skew > 500:1) class weighting whenever classes are imbalanced.
- Keep tune false unless Optuna tuning is explicitly warranted within generous full-mode runtime headroom.
- Set threshold_tuning true on imbalanced binary tasks or severe skew where post-hoc LOFO multiplier/threshold adjustment can improve Macro-F1 and False-Positive Rate.
Give one concise reason tied to the supplied statistics.
