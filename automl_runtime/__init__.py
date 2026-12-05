"""automl_runtime: the ONLY code a trained model.joblib depends on.

Rules (enforced by tests/test_runtime_isolation.py in the source repo):
  * stdlib + numpy + pandas + scikit-learn (+ optional lightgbm/xgboost/catboost) only
  * never import from the `automl` orchestration package
  * classes in here are pickled by reference -> the packager copies this
    directory verbatim into every generated project (same import path).
"""

__version__ = "0.1.0"

from .features import AutoFeatures  # noqa: E402,F401
from .model import AutoMLModel, MeanEnsemble, SchemaError  # noqa: E402,F401
