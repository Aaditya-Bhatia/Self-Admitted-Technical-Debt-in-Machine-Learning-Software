import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from satd_package.analysis.rq1 import RQ1Analysis
from satd_package.core.config import get_config


def setup_logging(config):
    log_dir = Path(config.get("output.logs_dir", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / "rq1_analysis.log"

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
        description="Run RQ1 Analysis: SATD Prevalence",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_rq1.py
  python run_rq1.py --config custom_config.yaml
  python run_rq1.py --no-plots
  python run_rq1.py --output my_results
        """,
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to custom configuration file",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip plot generation",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="rq1_results",
        help="Output directory name",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="Number of bootstrap iterations",
    )

    args = parser.parse_args()

    # Load configuration
    config = get_config(args.config)
    logger = setup_logging(config)

    logger.info("=" * 70)
    logger.info("Starting RQ1 Analysis: SATD Prevalence")
    logger.info("=" * 70)

    try:
        # Initialize analysis
        analysis = RQ1Analysis(config)

        # Run full analysis
        results = analysis.run_full_analysis()

        logger.info("-" * 70)
        logger.info("RESULTS")
        logger.info("-" * 70)

        # Print results
        prevalence = results["overall_prevalence"]
        logger.info(f"\nOverall SATD Prevalence:")
        logger.info(f"  ML Projects: {prevalence['ml']:.2f}%")
        logger.info(f"  Non-ML Projects: {prevalence['non_ml']:.2f}%")
        logger.info(f"  Ratio (ML/Non-ML): {prevalence['ratio']:.2f}x")

        stats = results["statistical_tests"]
        logger.info(f"\nStatistical Analysis (Bootstrap):")
        logger.info(f"  ML Mean: {stats['ml_mean']:.2f}%")
        logger.info(f"  Non-ML Mean: {stats['non_ml_mean']:.2f}%")
        logger.info(f"  Cohen's d: {stats['cohens_d']:.3f} ({stats['cohens_d_interpretation']})")
        logger.info(f"  Wilcoxon p-value: {stats['wilcoxon']['p_value']:.4f}")
        logger.info(f"  Significant (α=0.05): {stats['wilcoxon']['significant']}")

        # Domain analysis
        if results["domain_analysis"]:
            logger.info(f"\nSATD by Domain:")
            for domain, pct in sorted(results["domain_analysis"].items()):
                logger.info(f"  {domain}: {pct:.2f}%")

        # Save stratified sample
        sample = results["stratified_sample"]
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)

        sample_file = output_dir / "stratified_sample.csv"
        sample.to_csv(sample_file, index=False)
        logger.info(f"\nStratified sample saved to {sample_file}")
        logger.info(f"  Sample size: {len(sample)} SATD instances")

        # Generate plots
        if not args.no_plots:
            ml_samples = results["bootstrap_samples"]["ml"]
            non_ml_samples = results["bootstrap_samples"]["non_ml"]

            plot_file = output_dir / "rq1_comparison.png"
            analysis.plot_comparison(ml_samples, non_ml_samples, str(plot_file))

            if results["domain_analysis"]:
                domain_plot_file = output_dir / "rq1_by_domain.png"
                analysis.plot_domain_distribution(
                    results["domain_analysis"], str(domain_plot_file)
                )

        logger.info("\n" + "=" * 70)
        logger.info("RQ1 Analysis Complete!")
        logger.info("=" * 70)
        logger.info(f"Results saved to: {output_dir}")

        return 0

    except Exception as e:
        logger.error(f"Error during analysis: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
