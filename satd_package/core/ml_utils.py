import logging
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

logger = logging.getLogger(__name__)


def train_random_forest(X, y, n_estimators: int = 200, random_state: int = 42):
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    rf.fit(X, y)
    logger.info(f"RF trained with {n_estimators} estimators")
    return rf


def calculate_metrics(y_true, y_pred, y_pred_proba=None) -> Dict:
    metrics = {
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
    }

    if y_pred_proba is not None:
        metrics["auc"] = roc_auc_score(y_true, y_pred_proba)

    return metrics


def bootstrap_evaluation(X, y, n_iterations: int = 100, test_size: float = 0.33):
    results = []

    for i in range(n_iterations):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=i
        )

        rf = RandomForestClassifier(n_estimators=500, random_state=i)
        rf.fit(X_train, y_train)

        y_pred = rf.predict(X_test)
        y_pred_proba = rf.predict_proba(X_test)[:, 1]

        metrics = calculate_metrics(y_test, y_pred, y_pred_proba)
        results.append(metrics)

    return results


def permutation_feature_importance(model, X, y, feature_names, n_repeats: int = 10):
    baseline_score = roc_auc_score(y, model.predict_proba(X)[:, 1])

    importances = {}
    for feature_idx, feature_name in enumerate(feature_names):
        X_permuted = X.copy()
        scores = []

        for _ in range(n_repeats):
            X_permuted.iloc[:, feature_idx] = np.random.permutation(
                X_permuted.iloc[:, feature_idx]
            )
            permuted_score = roc_auc_score(y, model.predict_proba(X_permuted)[:, 1])
            scores.append(baseline_score - permuted_score)

        importances[feature_name] = np.mean(scores)

    return importances


def shap_feature_importance(model, X, feature_names=None):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    importance = np.abs(shap_values).mean(axis=0)

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]

    return dict(zip(feature_names, importance))


def plot_shap_summary(shap_values, X, feature_names, output_path: str = None):
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    fig, ax = plt.subplots(figsize=(10, 6))

    importance = np.abs(shap_values).mean(axis=0)
    sorted_idx = np.argsort(importance)

    ax.barh(range(len(sorted_idx)), importance[sorted_idx])
    ax.set_yticks(range(len(sorted_idx)))
    ax.set_yticklabels([feature_names[i] for i in sorted_idx])
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Feature Importance (SHAP)")

    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"SHAP plot saved to {output_path}")

    return fig


def create_binary_target(df, value_column: str, low_pct: int = 25, high_pct: int = 75):
    low_threshold = df[value_column].quantile(low_pct / 100)
    high_threshold = df[value_column].quantile(high_pct / 100)

    df = df.copy()
    df["target"] = 0
    df.loc[df[value_column] >= high_threshold, "target"] = 1

    filtered = df[(df[value_column] <= low_threshold) | (df[value_column] >= high_threshold)]
    logger.info(
        f"Created binary target: {(filtered['target'] == 0).sum()} low, {(filtered['target'] == 1).sum()} high"
    )

    return filtered
