import logging
import pickle
import re
from pathlib import Path
from typing import Optional

import pandas as pd


logger = logging.getLogger(__name__)


def load_pickle(path: Path) -> object:
    path = Path(path)
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
        logger.info(f"Loaded pickle from {path}")
        return data
    except Exception as e:
        logger.error(f"Failed to load pickle from {path}: {e}")
        raise


def load_csv(path: Path) -> pd.DataFrame:
    path = Path(path)
    try:
        df = pd.read_csv(path)
        logger.info(f"Loaded CSV from {path} ({len(df)} rows)")
        return df
    except Exception as e:
        logger.error(f"Failed to load CSV from {path}: {e}")
        raise


def clean_satd_data(df: pd.DataFrame, license_keywords: list = None) -> pd.DataFrame:
    if license_keywords is None:
        license_keywords = [
            "WITHOUT WARRANTIES OR CONDITIONS",
            "OR CONDITIONS OF ANY KIND",
            "IS PROVIDED AS IS WITHOUT",
        ]

    df = df.copy()

    if 0 in df.index:
        df = df.drop(0)

    df = df.dropna(subset=["text"])
    df = df[df["text"].astype(str) != ""]

    for keyword in license_keywords:
        mask = df["text"].str.contains(keyword, case=False, na=False)
        if "isSATD" in df.columns:
            df.loc[mask, "isSATD"] = False
        else:
            df = df[~mask]

    logger.info(f"Cleaned data: {len(df)} rows remaining")
    return df


def normalize_comments(df: pd.DataFrame, text_column: str = "text") -> pd.DataFrame:
    df = df.copy()

    def normalize(text):
        if pd.isna(text):
            return ""
        text = str(text)
        text = text.replace(",", " ")
        text = re.sub(r"\W+", " ", text)
        text = " ".join(text.split())
        return text.lower() if text else ""

    df[text_column] = df[text_column].apply(normalize)
    return df


def extract_project_id(file_path: str, separator: str = "/") -> str:
    parts = file_path.split(separator)
    if not parts:
        return ""

    last_part = parts[-1]
    project_id = last_part.split("^")[0] if "^" in last_part else last_part

    return project_id


def merge_with_oracle(
    df: pd.DataFrame,
    oracle: pd.DataFrame,
    file_column: str = "file",
    project_id_column: str = "project_id",
) -> pd.DataFrame:
    if project_id_column not in df.columns:
        df = df.copy()
        df[project_id_column] = df[file_column].apply(extract_project_id)

    merged = pd.merge(df, oracle, on=project_id_column, how="left")
    logger.info(f"Merged {len(df)} rows with oracle, {len(merged)} rows after merge")

    return merged


def stratified_sample(
    df: pd.DataFrame,
    strata_column: str,
    total_size: int,
    min_per_stratum: int = 0,
) -> pd.DataFrame:
    df = df.copy()

    strata = df[strata_column].unique()
    proportions = {}

    for stratum in strata:
        count = len(df[df[strata_column] == stratum])
        proportions[stratum] = count / len(df)

    sizes = {}
    for stratum, prop in proportions.items():
        size = max(int(prop * total_size), min_per_stratum)
        sizes[stratum] = size

    samples = []
    for stratum in strata:
        size = min(sizes[stratum], len(df[df[strata_column] == stratum]))
        sample = df[df[strata_column] == stratum].sample(n=size, random_state=42)
        samples.append(sample)

    result = pd.concat(samples, ignore_index=True)
    logger.info(f"Drew stratified sample of {len(result)} rows")

    return result


def load_manual_analysis(path: Path) -> pd.DataFrame:
    path = Path(path)
    df = load_csv(path)
    logger.info(f"Loaded manual analysis: {len(df)} samples")
    return df


def filter_false_positives(df: pd.DataFrame, label_column: str = "Aadi_Label") -> pd.DataFrame:
    df = df.copy()
    initial = len(df)
    df = df[~df[label_column].astype(str).str.contains("fp", case=False, na=False)]
    logger.info(f"Filtered false positives: {initial - len(df)} removed, {len(df)} remaining")
    return df


def load_genealogy_data(path: Path) -> pd.DataFrame:
    path = Path(path)
    df = load_csv(path)
    logger.info(f"Loaded genealogy: {len(df)} records")
    return df


def merge_genealogy_add_subtract(
    add_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    on_cols: list = None,
) -> pd.DataFrame:
    if on_cols is None:
        on_cols = ["project", "m_filename", "comment"]

    add_df = add_df[add_df["type"] == "a"].copy()
    sub_df = sub_df[sub_df["type"] == "s"].copy()

    merged = pd.merge(add_df, sub_df, on=on_cols, how="inner", suffixes=("_add", "_sub"))
    logger.info(f"Merged {len(merged)} add-subtract pairs")

    return merged
