Diagnose cross-validation performance using the grouped fold scores, pooled out-of-fold Macro-F1, weakest classes, top confused class pairs, and same-fold baselines. Python enforces the hard quality gate: a candidate at or below DecisionTree Macro-F1 or with zero F1 on any class supported by at least 20 training rows cannot be accepted.

Choose one action from the response schema:
- For collapsed Macro-F1 with absent class weighting ("none") under class imbalance, choose switch_class_weights.
- When class weights are active and minority precision/recall skew remains, tune_thresholds tests LOFO probability calibration and class-multiplier tuning.
- Use drop_columns or treat_as_categorical only with specific eligible column names, increase_regularization for clear overfitting, or fall_back_to with a valid model family when the candidate family underperforms.
- When a balanced candidate clears the gate without clear evidence for refinement, choose accept.
Use an empty columns list except for drop_columns or treat_as_categorical, and family "none" except for fall_back_to. Class identifiers in the payload are anonymized aliases.
