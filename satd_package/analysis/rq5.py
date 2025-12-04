import logging
from typing import Dict, List

import numpy as np
import pandas as pd

from satd_package.core.config import get_config
from satd_package.core.data import load_csv
from satd_package.core.ml_utils import (
    bootstrap_evaluation,
    create_binary_target,
    permutation_feature_importance,
    plot_shap_summary,
    shap_feature_importance,
    train_random_forest,
)

logger = logging.getLogger(__name__)


class RQ5Analysis:
    def __init__(self, config=None):
        self.config = config or get_config()
        self.data = None
        self.model = None
        self.bootstrap_results = None

    def load_data(self) -> None:
        logger.info("Loading RQ5 data...")
        path = self.config.get_data_path("rq5_removal_data")
        self.data = load_csv(path)
        logger.info(f"Loaded {len(self.data)} records")

    def prepare_features_and_target(self, value_column: str = "FixTime"):
        low_pct = self.config.get("rq.rq5.quartile_low", 25)
        high_pct = self.config.get("rq.rq5.quartile_high", 75)

        self.data = create_binary_target(
            self.data, value_column=value_column, low_pct=low_pct, high_pct=high_pct
        )

        feature_cols = [
            col for col in self.data.columns
            if col not in ["target", value_column, "project", "comment"]
        ]

        X = self.data[feature_cols].fillna(0)
        y = self.data["target"]

        logger.info(f"Features: {len(feature_cols)}, Target balance: {(y == 1).sum()}/{len(y)}")

        return X, y, feature_cols

    def run_bootstrap_evaluation(self, X, y):
        n_iterations = self.config.get("rq.rq5.n_bootstrap", 100)
        test_size = self.config.get("rq.rq5.test_size", 0.33)

        logger.info(f"Running {n_iterations} bootstrap iterations...")
        self.bootstrap_results = bootstrap_evaluation(X, y, n_iterations=n_iterations, test_size=test_size)

        auc_scores = [r.get("auc", 0) for r in self.bootstrap_results]
        f1_scores = [r["f1"] for r in self.bootstrap_results]
        precision_scores = [r["precision"] for r in self.bootstrap_results]
        recall_scores = [r["recall"] for r in self.bootstrap_results]

        results = {
            "median_auc": np.median(auc_scores),
            "median_f1": np.median(f1_scores),
            "median_precision": np.median(precision_scores),
            "median_recall": np.median(recall_scores),
            "mean_auc": np.mean(auc_scores),
            "mean_f1": np.mean(f1_scores),
        }

        logger.info(f"Results - AUC: {results['median_auc']:.3f}, F1: {results['median_f1']:.3f}")

        return results

    def train_final_model(self, X, y):
        n_estimators = self.config.get("rq.rq5.rf_n_estimators", 500)
        self.model = train_random_forest(X, y, n_estimators=n_estimators)

    def calculate_feature_importance(self, X, y, feature_cols) -> Dict:
        perm_importance = permutation_feature_importance(self.model, X, y, feature_cols)

        shap_importance = shap_feature_importance(self.model, X, feature_names=feature_cols)

        return {
            "permutation": dict(sorted(perm_importance.items(), key=lambda x: x[1], reverse=True)),
            "shap": dict(sorted(shap_importance.items(), key=lambda x: x[1], reverse=True)),
        }

    def plot_feature_importance(self, X, feature_cols, output_path: str = None):
        return plot_shap_summary(
            self.model.predict_proba(X), X, feature_names=feature_cols, output_path=output_path
        )

    def run_full_analysis(self) -> Dict:
        logger.info("Starting RQ5 analysis...")

        self.load_data()
        X, y, feature_cols = self.prepare_features_and_target()

        eval_results = self.run_bootstrap_evaluation(X, y)

        self.train_final_model(X, y)
        feature_importance = self.calculate_feature_importance(X, y, feature_cols)

        return {
            "evaluation": eval_results,
            "feature_importance": feature_importance,
            "model": self.model,
            "bootstrap_results": self.bootstrap_results,
            "n_features": len(feature_cols),
            "n_samples": len(X),
        }
