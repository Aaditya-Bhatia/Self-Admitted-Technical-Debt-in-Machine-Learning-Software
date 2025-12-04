# Self-Admitted Technical Debt in ML Software

Analysis of self-admitted technical debt (SATD) in machine learning projects.

## Overview

This empirical study examines self-admitted technical debt (SATD) in machine learning software. It explores:
- **RQ1:** SATD prevalence in ML vs. non-ML projects
- **RQ2:** Characteristics and patterns of SATD in ML code
- **RQ3:** ML pipeline components most susceptible to debt
- **RQ4:** Timing and persistence of SATD introduction and resolution
- **RQ5:** Factors associated with long-lasting technical debt

## Installation

### Requirements
- Python 3.8+
- Dependencies: `pip install -r requirements.txt`

### Setup
```bash
git clone <repository-url>
cd Self-Admitted-Technical-Debt-in-Machine-Learning-Software
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Data

The analysis requires data files in the `data/` directory:
- `SATD_Oracle.pkl` - ML project metadata
- `Non_ML_Oracle.pkl` - Non-ML project metadata
- `new_ml_comments-SATD.csv` - ML comments with SATD labels
- `RQ1_NON_comments_SATD.csv` - Non-ML comments with SATD labels

## Project Structure

```
satd_package/
├── core/
│   ├── config.py          # Configuration management
│   ├── data.py            # Data loading and processing
│   ├── statistics.py      # Statistical analysis
│   └── comments.py        # Comment extraction
├── analysis/
│   └── rq1.py            # RQ1 analysis
└── scripts/
    └── run_rq1.py        # Entry point
```

## Research Questions

**RQ1: SATD Prevalence** - Compares SATD occurrence between ML and non-ML projects to determine if ML software has significantly higher technical debt.

**RQ2: SATD Types** - Categorizes SATD patterns in ML code (design debt, documentation debt, testing debt, etc.).

**RQ3: ML Components** - Identifies which ML-specific components (model training, data preprocessing, feature engineering) are most affected by SATD.

**RQ4: SATD Persistence** - Analyzes how long technical debt remains unfixed in ML projects from introduction to resolution.

**RQ5: Predictive Metrics** - Determines which code metrics (complexity, file size, churn) are correlated with SATD presence.

## Running Analysis

### RQ1: Prevalence Analysis
```bash
python satd_package/scripts/run_rq1.py
```

Output files:
- `rq1_results/stratified_sample.csv` - Sample for annotation
- `rq1_results/rq1_comparison.png` - Comparison plot
- `rq1_results/rq1_by_domain.png` - Domain distribution

## Configuration

Configuration is defined in `satd_package/config/config.yaml`. Key sections:

- `data:` - Data file paths
- `output:` - Output directory paths
- `rq:` - Research question parameters

## Citation

```bibtex
@article{satd-ml-2025,
  title={An Empirical Study of Self-Admitted Technical Debt in Machine Learning Software},
  author={Bhatia, Aaditya and Khomh, Foutse and Adams, Bram and Hassan, Ahmed E},
  year={2025}
}
```

## License

[Specify license]
