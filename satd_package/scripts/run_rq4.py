import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from satd_package.analysis.rq4 import RQ4Analysis
from satd_package.core.config import get_config
from satd_package.core.survival import compare_survival_curves


def setup_logging(config):
    log_dir = Path(config.get("output.logs_dir", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / "rq4_analysis.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ],
    )

    logger = logging.getLogger(__name__)
    logger.info(f"Logging to {log_file}")

    return logger


def main():
    parser = argparse.ArgumentParser(
        description="Run RQ4 Analysis: SATD Survival",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_rq4.py
  python run_rq4.py --config custom_config.yaml
  python run_rq4.py --output my_results
        """,
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to custom configuration file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="rq4_results",
        help="Output directory name",
    )

    args = parser.parse_args()

    config = get_config(args.config)
    logger = setup_logging(config)

    logger.info("=" * 70)
    logger.info("Starting RQ4 Analysis: SATD Survival")
    logger.info("=" * 70)

    try:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)

        analysis_ml = RQ4Analysis(config, dataset_type="ml")
        results_ml = analysis_ml.run_full_analysis()

        analysis_non_ml = RQ4Analysis(config, dataset_type="non_ml")
        results_non_ml = analysis_non_ml.run_full_analysis()

        logger.info("-" * 70)
        logger.info("RESULTS")
        logger.info("-" * 70)

        logger.info(f"\nML Projects:")
        logger.info(f"  SATD instances: {results_ml['n_satd']}")
        logger.info(f"  Median survival: {results_ml['median_survival']:.1f} days")

        logger.info(f"\nNon-ML Projects:")
        logger.info(f"  SATD instances: {results_non_ml['n_satd']}")
        logger.info(f"  Median survival: {results_non_ml['median_survival']:.1f} days")

        comparison = compare_survival_curves(results_ml["km_fitter"], results_non_ml["km_fitter"])
        logger.info(f"\nSurvival Comparison:")
        logger.info(f"  Log-rank p-value: {comparison['p_value']:.4f}")
        logger.info(f"  Significant (α=0.05): {comparison['significant']}")

        ml_plot = output_dir / "rq4_ml_survival.png"
        analysis_ml.plot_survival(str(ml_plot))

        non_ml_plot = output_dir / "rq4_non_ml_survival.png"
        analysis_non_ml.plot_survival(str(non_ml_plot))

        logger.info("\n" + "=" * 70)
        logger.info("RQ4 Analysis Complete!")
        logger.info("=" * 70)
        logger.info(f"Results saved to: {output_dir}")

        return 0

    except Exception as e:
        logger.error(f"Error during analysis: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
