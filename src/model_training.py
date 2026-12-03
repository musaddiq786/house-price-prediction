"""Splitting the data, training Linear Regression, evaluating and saving it."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data_preprocessing import build_preprocessor

RANDOM_STATE = 42
TEST_SIZE = 0.2


def split_data(df, target):
    """80% training, 20% testing, always the same split (random_state=42)."""
    X = df.drop(columns=[target])
    y = df[target]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


def build_pipeline(numeric_columns, categorical_columns):
    """Preprocessing and Linear Regression in one object, so they are fitted and saved together."""
    return Pipeline([
        ("preprocess", build_preprocessor(numeric_columns, categorical_columns)),
        ("model", LinearRegression()),
    ])


def evaluate(pipeline, X, y):
    """R2, MAE, MSE and RMSE of the pipeline on (X, y). Returns (metrics, predictions)."""
    predictions = pipeline.predict(X)
    mse = mean_squared_error(y, predictions)
    metrics = {
        "r2": float(r2_score(y, predictions)),
        "mae": float(mean_absolute_error(y, predictions)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
    }
    return metrics, predictions


def feature_coefficients(pipeline):
    """Coefficient of each feature, largest effect first.

    Numeric features are scaled, so each coefficient is the change in the predicted
    price for a one-standard-deviation increase in that feature. That makes the
    numeric features comparable with each other.
    """
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    coefs = pipeline.named_steps["model"].coef_
    table = pd.DataFrame({"Feature": names, "Coefficient": coefs})
    order = table["Coefficient"].abs().sort_values(ascending=False).index
    return table.loc[order].reset_index(drop=True)


def build_feature_info(X_train, numeric_columns, categorical_columns):
    """Training-data ranges of each feature. The web app uses them to check user input."""
    info = {}
    for col in numeric_columns:
        values = X_train[col].dropna()
        info[col] = {
            "type": "numeric",
            "min": float(values.min()), "max": float(values.max()),
            "p005": float(values.quantile(0.005)), "p995": float(values.quantile(0.995)),
            "median": float(values.median()),
        }
    for col in categorical_columns:
        values = X_train[col].dropna()
        info[col] = {"type": "categorical", "categories": sorted(values.unique().tolist()),
                     "most_common": str(values.mode().iloc[0])}
    return info


def save_model(pipeline, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)


def save_metadata(metadata, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
