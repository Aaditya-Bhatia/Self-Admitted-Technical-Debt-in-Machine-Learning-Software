import logging
from typing import Dict

import pandas as pd

from satd_package.core.config import get_config
from satd_package.core.data import load_genealogy_data
from satd_package.core.survival import (
    compare_survival_curves,
    kaplan_meier_analysis,
    median_survival_time,
    plot_survival_curve,
)

logger = logging.getLogger(__name__)


class RQ4Analysis:
    def __init__(self, config=None, dataset_type: str = "ml"):
        self.config = config or get_config()
        self.dataset_type = dataset_type
        self.genealogy_data = None
        self.km_fitter = None

    def load_genealogy(self) -> None:
        if self.dataset_type == "ml":
            path = self.config.get_data_path("ml_genealogy")
        else:
            path = self.config.get_data_path("non_ml_genealogy")

        self.genealogy_data = load_genealogy_data(path)
        logger.info(f"Loaded {self.dataset_type.upper()} genealogy: {len(self.genealogy_data)} records")

    def filter_satd_comments(self) -> None:
        self.genealogy_data = self.genealogy_data[self.genealogy_data["isSATD"] == 1].copy()
        logger.info(f"Filtered to {len(self.genealogy_data)} SATD records")

    def create_file_identifiers(self) -> None:
        self.genealogy_data["file_id"] = (
            self.genealogy_data["project"] + "_" + self.genealogy_data["m_filename"]
        )

    def prepare_survival_data(self) -> pd.DataFrame:
        add_data = self.genealogy_data[self.genealogy_data["type"] == "a"].copy()
        sub_data = self.genealogy_data[self.genealogy_data["type"] == "s"].copy()

        add_data["c_date"] = pd.to_datetime(add_data["c_date"])
        sub_data["c_date"] = pd.to_datetime(sub_data["c_date"])

        merge_cols = ["project", "file_id"]
        merged = pd.merge(
            add_data, sub_data, on=merge_cols, how="inner", suffixes=("_add", "_sub")
        )

        merged["time_elapsed"] = (merged["c_date_sub"] - merged["c_date_add"]).dt.days
        merged = merged[merged["time_elapsed"] >= 0]

        merged["event"] = 1

        logger.info(f"Prepared survival data: {len(merged)} add-sub pairs")
        return merged[["time_elapsed", "event"]].reset_index(drop=True)

    def fit_kaplan_meier(self, survival_df: pd.DataFrame) -> None:
        label = f"{self.dataset_type.upper()} Projects"
        self.km_fitter = kaplan_meier_analysis(
            survival_df["time_elapsed"], survival_df["event"], label=label
        )

    def get_median_survival(self) -> float:
        return median_survival_time(self.km_fitter)

    def plot_survival(self, output_path: str = None):
        return plot_survival_curve(self.km_fitter, output_path=output_path)

    def run_full_analysis(self) -> Dict:
        logger.info(f"Starting RQ4 analysis ({self.dataset_type.upper()})...")

        self.load_genealogy()
        self.filter_satd_comments()
        self.create_file_identifiers()

        survival_df = self.prepare_survival_data()
        self.fit_kaplan_meier(survival_df)

        median = self.get_median_survival()

        return {
            "km_fitter": self.km_fitter,
            "median_survival": median,
            "n_satd": len(survival_df),
            "dataset_type": self.dataset_type,
        }
