import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from satd_package.analysis.rq23 import RQ23Analysis
from satd_package.core.config import get_config


def setup_logging(config):
    log_dir = Path(config.get("output.logs_dir", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / "rq23_analysis.log"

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
        description="Run RQ2/RQ3 Analysis: SATD Types and ML Areas",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_rq23.py
  python run_rq23.py --config custom_config.yaml
  python run_rq23.py --output my_results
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
        default="rq23_results",
        help="Output directory name",
    )

    args = parser.parse_args()

    config = get_config(args.config)
    logger = setup_logging(config)

    logger.info("=" * 70)
    logger.info("Starting RQ2/RQ3 Analysis")
    logger.info("=" * 70)

    try:
        analysis = RQ23Analysis(config)
        results = analysis.run_full_analysis()

        logger.info("-" * 70)
        logger.info("RESULTS")
        logger.info("-" * 70)

        logger.info(f"\nDebt Type Distribution:")
        for dtype, pct in results["debt_distribution"].items():
            logger.info(f"  {dtype}: {pct:.2f}%")

        logger.info(f"\nML Area Distribution:")
        for area, pct in results["ml_area_distribution"].items():
            logger.info(f"  {area}: {pct:.2f}%")

        logger.info(f"\nInter-rater Agreement:")
        logger.info(f"  Debt Type Kappa: {results['kappa_debt']:.3f}")
        logger.info(f"  ML Area Kappa: {results['kappa_ml_area']:.3f}")

        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)

        debt_plot = output_dir / "rq2_debt_types.png"
        analysis.plot_debt_distribution(results["debt_distribution"], str(debt_plot))

        ml_plot = output_dir / "rq3_ml_areas.png"
        analysis.plot_ml_area_distribution(results["ml_area_distribution"], str(ml_plot))

        logger.info("\n" + "=" * 70)
        logger.info("RQ2/RQ3 Analysis Complete!")
        logger.info("=" * 70)
        logger.info(f"Results saved to: {output_dir}")

        return 0

    except Exception as e:
        logger.error(f"Error during analysis: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
