import logging
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

logger = logging.getLogger(__name__)


def kaplan_meier_analysis(durations, events, label: str = None):
    kmf = KaplanMeierFitter()
    kmf.fit(durations, events, label=label)
    logger.info(f"KM fitted: {label}")
    return kmf


def median_survival_time(kmf) -> float:
    return kmf.median_survival_time_


def plot_survival_curve(kmf, output_path: str = None, ci_show: bool = True):
    fig, ax = plt.subplots(figsize=(10, 6))
    kmf.plot_survival_function(ax=ax, ci_show=ci_show)
    ax.set_ylabel("Probability")
    ax.set_xlabel("Time (days)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Survival plot saved to {output_path}")

    return fig


def compare_survival_curves(kmf1, kmf2):
    durations1 = kmf1.durations
    events1 = kmf1.event_observed
    durations2 = kmf2.durations
    events2 = kmf2.event_observed

    result = logrank_test(durations1, durations2, events1, events2)

    return {
        "test_statistic": result.test_statistic,
        "p_value": result.p_value,
        "significant": result.p_value < 0.05,
    }
