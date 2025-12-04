import logging
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from satd_package.core.config import get_config
from satd_package.core.data import filter_false_positives, load_manual_analysis
from satd_package.core.statistics import cohens_kappa

logger = logging.getLogger(__name__)


class RQ23Analysis:
    def __init__(self, config=None):
        self.config = config or get_config()
        self.data = None
        self.data_clean = None

    def load_data(self) -> None:
        logger.info("Loading manual analysis...")
        path = self.config.get_data_path("manual_analysis")
        self.data = load_manual_analysis(path)
        logger.info(f"Loaded {len(self.data)} samples")

    def filter_false_positives(self) -> None:
        self.data_clean = filter_false_positives(self.data, label_column="Aadi_Label")

    def clean_debt_labels(self) -> pd.Series:
        labels = self.data_clean["Aadi_Label"].copy()

        labels = labels.str.strip()
        labels = labels.str.replace("code & refactoring", "code")
        labels = labels.str.replace("requirement & requirement", "requirement")
        labels = labels.str.lower()

        debt_type_map = {
            "documentation": "documentation",
            "code": "code",
            "requirement": "requirement",
            "defect": "defect",
            "design": "design",
            "test": "test",
            "configuration": "configuration",
            "hold": "hold",
            "unknown": "unknown",
            "undefined": "undefined",
        }

        normalized = labels.copy()
        for original, mapped in debt_type_map.items():
            normalized = normalized.str.replace(original, mapped)

        return normalized

    def calculate_debt_distribution(self) -> Dict[str, float]:
        labels = self.clean_debt_labels()
        distribution = (labels.value_counts(normalize=True) * 100).to_dict()
        logger.info("Debt type distribution: " + str(distribution))
        return distribution

    def clean_ml_area_labels(self) -> pd.Series:
        labels = self.data_clean["Aadi_ML_Area"].copy()
        labels = labels.str.strip().str.lower()

        labels = labels.str.replace("featuure", "feature")
        labels = labels.str.replace("building", "model")
        labels = labels.str.replace("unclear", "undefined")

        return labels

    def calculate_ml_area_distribution(self) -> Dict[str, float]:
        labels = self.clean_ml_area_labels()
        distribution = (labels.value_counts(normalize=True) * 100).to_dict()
        logger.info("ML area distribution: " + str(distribution))
        return distribution

    def calculate_inter_rater_kappa_debt(self) -> float:
        labels_aadi = self.data_clean["Aadi_Label"].fillna("unknown")
        labels_prof = self.data_clean["Prof_Label"].fillna("unknown")

        kappa = cohens_kappa(labels_aadi, labels_prof)
        return kappa

    def calculate_inter_rater_kappa_ml_area(self) -> float:
        labels_aadi = self.data_clean["Aadi_ML_Area"].fillna("undefined")
        labels_prof = self.data_clean["Prof_ML_Area"].fillna("undefined")

        kappa = cohens_kappa(labels_aadi, labels_prof)
        return kappa

    def plot_debt_distribution(self, distribution: Dict, output_path: str = None):
        fig, ax = plt.subplots(figsize=(12, 6))

        types = list(distribution.keys())
        percentages = list(distribution.values())

        ax.bar(types, percentages, color="steelblue")
        ax.set_ylabel("Percentage (%)")
        ax.set_title("SATD Debt Type Distribution")
        ax.grid(axis="y", alpha=0.3)

        plt.xticks(rotation=45, ha="right")
        fig.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=300, bbox_inches="tight")
            logger.info(f"Plot saved to {output_path}")

        return fig

    def plot_ml_area_distribution(self, distribution: Dict, output_path: str = None):
        fig, ax = plt.subplots(figsize=(12, 6))

        areas = list(distribution.keys())
        percentages = list(distribution.values())

        ax.bar(areas, percentages, color="steelblue")
        ax.set_ylabel("Percentage (%)")
        ax.set_title("SATD ML Pipeline Area Distribution")
        ax.grid(axis="y", alpha=0.3)

        plt.xticks(rotation=45, ha="right")
        fig.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=300, bbox_inches="tight")
            logger.info(f"Plot saved to {output_path}")

        return fig

    def run_full_analysis(self) -> Dict:
        logger.info("Starting RQ2/RQ3 analysis...")

        self.load_data()
        self.filter_false_positives()

        debt_dist = self.calculate_debt_distribution()
        ml_area_dist = self.calculate_ml_area_distribution()

        kappa_debt = self.calculate_inter_rater_kappa_debt()
        kappa_ml_area = self.calculate_inter_rater_kappa_ml_area()

        return {
            "debt_distribution": debt_dist,
            "ml_area_distribution": ml_area_dist,
            "kappa_debt": kappa_debt,
            "kappa_ml_area": kappa_ml_area,
            "n_samples": len(self.data_clean),
        }
