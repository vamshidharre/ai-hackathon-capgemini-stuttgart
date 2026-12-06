"""Model wrappers that a saved pipeline needs at prediction time."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight


class SeedAverage(ClassifierMixin, BaseEstimator):
    """Average the class probabilities of one estimator fitted with several random seeds."""

    def __init__(self, estimator, seeds=(0, 1, 2)):
        self.estimator = estimator
        self.seeds = seeds

    def fit(self, X, y):
        self.estimators_ = [clone(self.estimator).set_params(random_state=seed).fit(X, y) for seed in self.seeds]
        self.classes_ = self.estimators_[0].classes_
        return self

    def predict_proba(self, X):
        return sum(estimator.predict_proba(X) for estimator in self.estimators_) / len(self.estimators_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class BalancedXGB(ClassifierMixin, BaseEstimator):
    """XGBoost (hist, native categories) with balanced sample weights and labels of any type."""

    def __init__(self, n_estimators=400, learning_rate=0.1, max_depth=6, subsample=1.0,
                 colsample_bytree=1.0, n_jobs=-1, random_state=0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("The experimental blend3 model needs xgboost: "
                              "python -m pip install -r requirements-experiments.txt") from exc

        self.encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.encoder_.classes_
        codes = self.encoder_.transform(y)
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators, learning_rate=self.learning_rate, max_depth=self.max_depth,
            subsample=self.subsample, colsample_bytree=self.colsample_bytree, n_jobs=self.n_jobs,
            random_state=self.random_state, tree_method="hist", enable_categorical=True, max_cat_to_onehot=1,
        ).fit(X, codes, sample_weight=compute_sample_weight("balanced", codes))
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.classes_[np.asarray(self.predict_proba(X)).argmax(axis=1)]
