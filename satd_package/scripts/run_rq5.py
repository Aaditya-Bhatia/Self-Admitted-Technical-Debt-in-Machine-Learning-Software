import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from satd_package.analysis.rq5 import RQ5Analysis
from satd_package.core.config import get_config


def setup_logging(config):
    log_dir = Path(config.get("output.logs_dir", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / "rq5_analysis.log"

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
        description="Run RQ5 Analysis: SATD Removal Prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_rq5.py
  python run_rq5.py --config custom_config.yaml
  python run_rq5.py --output my_results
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
        default="rq5_results",
        help="Output directory name",
    )

    args = parser.parse_args()

    config = get_config(args.config)
    logger = setup_logging(config)

    logger.info("=" * 70)
    logger.info("Starting RQ5 Analysis: SATD Removal Prediction")
    logger.info("=" * 70)

    try:
        analysis = RQ5Analysis(config)
        results = analysis.run_full_analysis()

        logger.info("-" * 70)
        logger.info("RESULTS")
        logger.info("-" * 70)

        evaluation = results["evaluation"]
        logger.info(f"\nModel Performance (Bootstrap):")
        logger.info(f"  Median AUC: {evaluation['median_auc']:.3f}")
        logger.info(f"  Median F1: {evaluation['median_f1']:.3f}")
        logger.info(f"  Median Precision: {evaluation['median_precision']:.3f}")
        logger.info(f"  Median Recall: {evaluation['median_recall']:.3f}")

        logger.info(f"\nTop 10 Important Features (Permutation):")
        perm_imp = evaluation.get("feature_importance", {}).get("permutation", {})
        for i, (feat, imp) in enumerate(list(perm_imp.items())[:10], 1):
            logger.info(f"  {i}. {feat}: {imp:.4f}")

        logger.info(f"\nTop 10 Important Features (SHAP):")
        shap_imp = evaluation.get("feature_importance", {}).get("shap", {})
        for i, (feat, imp) in enumerate(list(shap_imp.items())[:10], 1):
            logger.info(f"  {i}. {feat}: {imp:.4f}")

        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)

        feat_imp_plot = output_dir / "rq5_feature_importance.png"
        analysis.plot_feature_importance(
            analysis.data.drop(columns=["target"], errors="ignore"),
            list(analysis.data.columns),
            output_path=str(feat_imp_plot),
        )

        logger.info("\n" + "=" * 70)
        logger.info("RQ5 Analysis Complete!")
        logger.info("=" * 70)
        logger.info(f"Results saved to: {output_dir}")

        return 0

    except Exception as e:
        logger.error(f"Error during analysis: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
