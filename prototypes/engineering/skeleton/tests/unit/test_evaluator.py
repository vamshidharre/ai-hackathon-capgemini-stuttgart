import numpy as np

from automl.evaluator import compute_metrics


def test_matches_definition_of_official_scorer():
    yt = np.array(["a", "a", "b", "c", "c", "c"])
    yp = np.array(["a", "b", "b", "c", "c", "a"])
    m = compute_metrics(yt, yp)
    # official: per-class f1 a=0.5, b=0.667, c=0.8 -> macro 0.6556
    assert abs(m.macro_f1 - (0.5 + 2 / 3 + 0.8) / 3) < 1e-9
    assert abs(m.accuracy - 4 / 6) < 1e-9
    assert 0 <= m.macro_fpr <= 1
