"""Loading the saved model and predicting prices for new inputs.

Used by the Streamlit app (app.py). It has no Streamlit code, so it can be tested on its own.
"""

import json
import math
from pathlib import Path

import joblib
import pandas as pd


def load_model(path):
    """Load the saved pipeline. Raises FileNotFoundError with a helpful message if missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}. Run 'python main.py' to train and save it.")
    try:
        return joblib.load(path)
    except Exception as error:  # a damaged or incompatible file can fail in many ways
        raise RuntimeError(f"The model file {path} could not be loaded ({error}). "
                           f"Run 'python main.py' to create a new one.") from None


def load_metadata(path):
    """Load the JSON file that main.py saves next to the model."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Metadata file not found: {path}. Run 'python main.py' to create it.")
    return json.loads(path.read_text(encoding="utf-8"))


def _number(value):
    """Short, readable number: 1.44824 -> 1.45, 35682.0 -> 35,682."""
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def validate_inputs(values, metadata, labels=None):
    """Check user inputs. Returns (errors, warnings), two lists of readable messages.

    Errors stop the prediction. Warnings only tell the user that the estimate is less reliable.
    `labels` optionally maps column names to friendly names used in the messages.
    """
    labels = labels or {}
    nice = lambda name: labels.get(name, name)
    errors, warnings = [], []
    for name, info in metadata["feature_info"].items():
        value = values.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            errors.append(f"{nice(name)}: please enter a value.")
            continue
        if info["type"] == "categorical":
            if value not in info["categories"]:
                errors.append(f"{nice(name)}: '{value}' is not one of {info['categories']}.")
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            errors.append(f"{nice(name)}: must be a valid number.")
        elif value < info["min"] or value > info["max"]:
            errors.append(f"{nice(name)}: {_number(value)} is outside the range the model was trained on "
                          f"({_number(info['min'])} to {_number(info['max'])}).")
        elif value < info["p005"] or value > info["p995"]:
            warnings.append(f"{nice(name)}: {_number(value)} is unusual for the training data "
                            f"(99% of rows are between {_number(info['p005'])} and {_number(info['p995'])}), "
                            f"so the estimate may be less reliable.")

    # A household cannot have more bedrooms than rooms (only checked when both features exist).
    rooms, bedrooms = values.get("AveRooms"), values.get("AveBedrms")
    if isinstance(rooms, (int, float)) and isinstance(bedrooms, (int, float)) and bedrooms > rooms:
        errors.append(f"{nice('AveBedrms')}: average bedrooms cannot be greater than average rooms.")
    return errors, warnings


def predict_price(model, values, metadata):
    """Predict for one property. Returns the price in the target's own units."""
    columns = list(metadata["feature_info"])
    row = pd.DataFrame([{name: values[name] for name in columns}], columns=columns)
    return float(model.predict(row)[0])
