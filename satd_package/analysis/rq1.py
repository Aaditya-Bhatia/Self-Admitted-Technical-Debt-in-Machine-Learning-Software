import logging
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from satd_package.core.config import get_config
from satd_package.core.data import (
    clean_satd_data,
    load_csv,
    load_pickle,
    merge_with_oracle,
    stratified_sample,
)
from satd_package.core.statistics import (
    calculate_satd_percentage,
    cohen_d,
    wilcoxon_test,
)


logger = logging.getLogger(__name__)


class RQ1Analysis:
    def __init__(self, config=None):
        self.config = config or get_config()
        self.ml_data = None
        self.non_ml_data = None
        self.merged_data = None

    def load_data(self) -> None:
        logger.info("Loading SATD data...")

        self.ml_data = load_csv(self.config.get_data_path("ml_comments_satd"))
        self.non_ml_data = load_csv(self.config.get_data_path("non_ml_comments_satd"))

        license_keywords = self.config.get("rq.rq1.license_keywords", [])
        self.ml_data = clean_satd_data(self.ml_data, license_keywords)
        self.non_ml_data = clean_satd_data(self.non_ml_data, license_keywords)

        logger.info(f"ML data: {len(self.ml_data)} comments")
        logger.info(f"Non-ML data: {len(self.non_ml_data)} comments")

    def load_oracle(self) -> None:
        logger.info("Loading project oracle...")

        try:
            satd_oracle = load_pickle(self.config.get_data_path("satd_oracle"))
            self.oracle = satd_oracle
            logger.info(f"Oracle loaded: {len(satd_oracle)} projects")
        except Exception as e:
            logger.warning(f"Could not load oracle: {e}")
            self.oracle = None

    def calculate_overall_prevalence(self) -> Dict[str, float]:
        ml_pct = calculate_satd_percentage(self.ml_data)
        non_ml_pct = calculate_satd_percentage(self.non_ml_data)

        return {
            "ml": ml_pct,
            "non_ml": non_ml_pct,
            "ratio": ml_pct / non_ml_pct if non_ml_pct > 0 else None,
        }

    def bootstrap_samples(self, n_iterations: int = None) -> Tuple[List[float], List[float]]:
        n_iterations = n_iterations or self.config.get("rq.rq1.bootstrap_iterations", 100)
        sample_size = self.config.get("rq.rq1.sample_size", 10000)

        logger.info(f"Running bootstrap with {n_iterations} iterations...")

        ml_percentages = []
        non_ml_percentages = []

        for i in range(n_iterations):
            ml_sample = self.ml_data.sample(n=min(sample_size, len(self.ml_data)), random_state=i)
            non_ml_sample = self.non_ml_data.sample(
                n=min(sample_size, len(self.non_ml_data)), random_state=i
            )

            ml_pct = calculate_satd_percentage(ml_sample)
            non_ml_pct = calculate_satd_percentage(non_ml_sample)

            ml_percentages.append(ml_pct)
            non_ml_percentages.append(non_ml_pct)

        return ml_percentages, non_ml_percentages

    def statistical_tests(
        self, ml_samples: List[float], non_ml_samples: List[float]
    ) -> Dict:
        ml_array = np.array(ml_samples)
        non_ml_array = np.array(non_ml_samples)

        cohens_d_value, cohens_d_interp = cohen_d(ml_array, non_ml_array)
        wilcoxon_result = wilcoxon_test(ml_array, non_ml_array)

        return {
            "cohens_d": cohens_d_value,
            "cohens_d_interpretation": cohens_d_interp,
            "wilcoxon": wilcoxon_result,
            "ml_mean": np.mean(ml_array),
            "non_ml_mean": np.mean(non_ml_array),
            "ml_median": np.median(ml_array),
            "non_ml_median": np.median(non_ml_array),
            "ml_std": np.std(ml_array),
            "non_ml_std": np.std(non_ml_array),
        }

    def analyze_by_domain(self) -> Dict[str, float]:
        if self.oracle is None:
            logger.warning("Oracle not loaded, skipping domain analysis")
            return {}

        if self.merged_data is None:
            logger.info("Merging data with oracle...")
            self.merged_data = merge_with_oracle(
                self.ml_data, self.oracle, file_column="file", project_id_column="project_id"
            )

        domains = self.config.get("rq.rq1.ml_domains", [])
        domain_stats = {}

        for domain in domains:
            domain_data = self.merged_data[self.merged_data.get("new_type") == domain]
            if len(domain_data) > 0:
                pct = calculate_satd_percentage(domain_data)
                domain_stats[domain] = pct
                logger.info(f"{domain}: {pct:.2f}% SATD")

        return domain_stats

    def generate_stratified_sample(self, size: int = None) -> pd.DataFrame:
        size = size or self.config.get("rq.rq1.stratified_sample_size", 381)
        min_per_domain = self.config.get("rq.rq1.stratified_min_per_domain", 25)

        if self.merged_data is None:
            self.analyze_by_domain()

        satd_data = self.merged_data[self.merged_data.get("isSATD", False)]

        sample = stratified_sample(
            satd_data,
            strata_column="new_type",
            total_size=size,
            min_per_stratum=min_per_domain,
        )

        logger.info(f"Generated stratified sample of {len(sample)} SATD instances")
        return sample

    def plot_comparison(
        self, ml_samples: List[float], non_ml_samples: List[float], output_path: str = None
    ) -> None:
        plt.rcParams.update({"font.size": 12})
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.boxplot([non_ml_samples, ml_samples], showfliers=False)
        ax.set_title("SATD Prevalence: ML vs Non-ML Projects", fontsize=14, fontweight="bold")
        ax.set_xticklabels(["Non-ML", "ML"])
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
        ax.set_ylabel("Percentage of SATD Comments (%)")
        ax.grid(axis="y", alpha=0.3)

        fig.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=300, bbox_inches="tight")
            logger.info(f"Plot saved to {output_path}")

        return fig

    def plot_domain_distribution(
        self, domain_stats: Dict[str, float], output_path: str = None
    ) -> None:
        if not domain_stats:
            logger.warning("No domain stats to plot")
            return

        plt.rcParams.update({"font.size": 12})
        fig, ax = plt.subplots(figsize=(12, 6))

        domains = list(domain_stats.keys())
        percentages = list(domain_stats.values())

        ax.bar(domains, percentages, color="steelblue")
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
        ax.set_ylabel("SATD Percentage (%)")
        ax.set_title("SATD Prevalence by ML Domain", fontsize=14, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

        plt.xticks(rotation=45, ha="right")
        fig.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=300, bbox_inches="tight")
            logger.info(f"Plot saved to {output_path}")

        return fig

    def run_full_analysis(self) -> Dict:
        logger.info("Starting RQ1 analysis...")

        self.load_data()
        self.load_oracle()

        overall = self.calculate_overall_prevalence()
        logger.info(f"Overall prevalence - ML: {overall['ml']:.2f}%, Non-ML: {overall['non_ml']:.2f}%")

        ml_samples, non_ml_samples = self.bootstrap_samples()

        stats = self.statistical_tests(ml_samples, non_ml_samples)
        logger.info(f"Cohen's d: {stats['cohens_d']:.3f} ({stats['cohens_d_interpretation']})")
        logger.info(
            f"Wilcoxon p-value: {stats['wilcoxon']['p_value']:.4f} "
            f"(significant: {stats['wilcoxon']['significant']})"
        )

        domain_stats = self.analyze_by_domain()

        sample = self.generate_stratified_sample()

        return {
            "overall_prevalence": overall,
            "bootstrap_samples": {"ml": ml_samples, "non_ml": non_ml_samples},
            "statistical_tests": stats,
            "domain_analysis": domain_stats,
            "stratified_sample": sample,
        }
