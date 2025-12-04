import logging
from typing import Tuple

import numpy as np
from scipy.stats import wilcoxon


logger = logging.getLogger(__name__)


def cohen_d(group1: np.ndarray, group2: np.ndarray) -> Tuple[float, str]:
    group1 = np.asarray(group1)
    group2 = np.asarray(group2)

    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    dof = n1 + n2 - 2

    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / dof)
    effect_size = (np.mean(group1) - np.mean(group2)) / pooled_std if pooled_std != 0 else 0

    abs_d = abs(effect_size)
    if abs_d >= 0.8:
        interpretation = "large"
    elif abs_d >= 0.5:
        interpretation = "medium"
    elif abs_d >= 0.2:
        interpretation = "small"
    else:
        interpretation = "negligible"

    return effect_size, interpretation


def wilcoxon_test(group1: np.ndarray, group2: np.ndarray, alpha: float = 0.05) -> dict:
    group1 = np.asarray(group1)
    group2 = np.asarray(group2)

    statistic, p_value = wilcoxon(group1, group2)

    return {
        "statistic": statistic,
        "p_value": p_value,
        "significant": p_value < alpha,
        "alpha": alpha,
    }


def effect_size_interpretation(cohens_d: float) -> str:
    abs_d = abs(cohens_d)

    if abs_d >= 0.8:
        return "large"
    elif abs_d >= 0.5:
        return "medium"
    elif abs_d >= 0.2:
        return "small"
    else:
        return "negligible"


def calculate_satd_percentage(df, satd_column: str = "isSATD") -> float:
    if len(df) == 0:
        return 0.0

    satd_count = df[satd_column].sum()
    return (satd_count / len(df)) * 100


def cohens_kappa(rater1, rater2) -> float:
    from sklearn.metrics import cohen_kappa_score

    rater1 = np.asarray(rater1)
    rater2 = np.asarray(rater2)

    kappa = cohen_kappa_score(rater1, rater2)
    logger.info(f"Cohen's Kappa: {kappa:.3f}")

    return kappa
