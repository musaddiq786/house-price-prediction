"""Loading, cleaning and preparing the housing data.

Nothing in this file looks at the test set. The preprocessing steps that learn
from data (imputing, scaling, encoding) are placed inside a scikit-learn
Pipeline, so they are fitted on the training rows only.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFAULT_TARGET = "MedHouseVal"


def load_california_housing():
    """Load the California Housing dataset (a real dataset) through scikit-learn.

    The first call downloads the file and caches it on your computer.
    """
    from sklearn.datasets import fetch_california_housing
    try:
        return fetch_california_housing(as_frame=True).frame
    except OSError as error:
        raise RuntimeError(
            f"Could not download the California Housing dataset ({error}). "
            "Check your internet connection, or pass your own file with --data."
        ) from None


def load_csv(path):
    """Read a custom CSV file with a clear error message if it cannot be used."""
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset not found: {path}") from None
    except pd.errors.EmptyDataError:
        raise ValueError(f"Dataset file is empty: {path}") from None
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(f"Could not read {path} as a CSV file: {error}") from None
    if df.empty:
        raise ValueError(f"Dataset file has no rows: {path}")
    return df


def dataset_overview(df):
    """Basic facts about a raw dataset: shape, column types, missing values, duplicates."""
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing": {col: int(n) for col, n in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
    }


def print_overview(overview):
    print(f"  Shape: {overview['rows']:,} rows x {overview['columns']} columns")
    print(f"  Duplicate rows: {overview['duplicate_rows']:,}")
    print(f"  {'Column':<14}{'Type':<10}{'Missing':>8}")
    for col, dtype in overview["dtypes"].items():
        print(f"  {col:<14}{dtype:<10}{overview['missing'][col]:>8,}")


def clean_data(df, target):
    """Fix data types, drop unusable rows and remove duplicates.

    Returns (clean_df, stats). Missing values in FEATURE columns are kept here and
    filled later inside the pipeline, so the fill values come from training data only.
    """
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found. Columns: {list(df.columns)}")
    if df.shape[1] < 2:
        raise ValueError("The dataset needs at least one feature column besides the target.")

    stats = {"rows_loaded": len(df)}
    df = df.copy()

    # 1. Wrong data types: a text column that is really numbers ("3.5", " 12 ", "n/a")
    #    becomes numeric. Entries that are not numbers become missing values.
    converted = {}
    for col in df.columns:
        if col == target or pd.api.types.is_numeric_dtype(df[col]):
            continue
        as_number = pd.to_numeric(df[col], errors="coerce")
        present = df[col].notna().sum()
        if present > 0 and as_number.notna().sum() >= 0.9 * present:
            converted[col] = int(present - as_number.notna().sum())  # entries that failed
            df[col] = as_number
        else:
            df[col] = df[col].astype("object").str.strip()  # tidy up text categories
    stats["columns_converted_to_numeric"] = converted

    # Infinite values are not usable numbers.
    numeric_cols = df.select_dtypes(include="number").columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

    # 2. The target must be a positive number.
    df[target] = pd.to_numeric(df[target], errors="coerce")
    before = len(df)
    df = df.dropna(subset=[target])
    stats["dropped_missing_target"] = before - len(df)
    before = len(df)
    df = df[df[target] > 0]
    stats["dropped_nonpositive_target"] = before - len(df)

    # 3. Duplicate records.
    before = len(df)
    df = df.drop_duplicates()
    stats["duplicates_removed"] = before - len(df)

    features = df.drop(columns=[target])
    stats["missing_feature_values"] = {c: int(n) for c, n in features.isna().sum().items() if n}
    stats["rows_after_cleaning"] = len(df)
    if len(df) < 20:
        raise ValueError(f"Only {len(df)} usable rows left after cleaning; at least 20 are needed.")
    return df.reset_index(drop=True), stats


def print_cleaning_summary(stats):
    print(f"  Rows loaded                   : {stats['rows_loaded']:,}")
    converted = stats["columns_converted_to_numeric"]
    print(f"  Text columns made numeric     : {', '.join(converted) if converted else 'none'}")
    print(f"  Dropped (missing target)      : {stats['dropped_missing_target']:,}")
    print(f"  Dropped (target not positive) : {stats['dropped_nonpositive_target']:,}")
    print(f"  Duplicate rows removed        : {stats['duplicates_removed']:,}")
    missing = stats["missing_feature_values"]
    print(f"  Missing feature values (kept) : "
          f"{', '.join(f'{k}={v}' for k, v in missing.items()) if missing else 'none'}")
    print(f"  Rows after cleaning           : {stats['rows_after_cleaning']:,}")


def find_outliers(df, columns):
    """Count outliers per column with the IQR rule (below Q1 - 1.5*IQR or above Q3 + 1.5*IQR)."""
    rows = []
    for col in columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        spread = q3 - q1
        low, high = q1 - 1.5 * spread, q3 + 1.5 * spread
        count = int(((df[col] < low) | (df[col] > high)).sum())
        rows.append({"Feature": col, "Lower limit": low, "Upper limit": high,
                     "Outliers": count, "Percent": 100 * count / len(df)})
    return pd.DataFrame(rows)


def split_columns(df, target):
    """Separate feature columns into numeric and categorical lists."""
    features = df.drop(columns=[target])
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in features.columns if c not in numeric]
    return numeric, categorical


def build_preprocessor(numeric_columns, categorical_columns):
    """Imputation, scaling and encoding. Fitted only when the pipeline is fitted."""
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),   # fill missing numbers with the median
        ("scale", StandardScaler()),                    # mean 0, standard deviation 1
    ])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        [("numeric", numeric_steps, numeric_columns),
         ("categorical", categorical_steps, categorical_columns)],
        verbose_feature_names_out=False,
    )
