import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .config import RANDOM_STATE


def build_logistic_regression():
    return LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )


def build_random_forest():
    return RandomForestClassifier(
        n_estimators=500,
        max_depth=16,
        min_samples_leaf=10,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def fit_models(X_train, y_train):
    models = {
        "logistic_regression": build_logistic_regression(),
        "random_forest": build_random_forest(),
    }

    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
    return fitted
