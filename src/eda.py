"""Exploratory data analysis and result charts.

All functions here describe or plot data. They never change the data.
They are given the TRAINING rows only, so the test set cannot influence what we learn.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only; works without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter

sns.set_theme(style="whitegrid")
COLOR = "#1F6FEB"
ACCENT = "#E4572E"
_thousands = FuncFormatter(lambda value, _: f"{value:,.0f}")


def _lower_first(text):
    """'House price (USD)' -> 'house price (USD)' (keeps the unit's capitals)."""
    return text[:1].lower() + text[1:]


def _view_limits(values, margin=0.05):
    """Axis limits covering the central 99.8% of the values, so one extreme point cannot squash a plot."""
    low, high = np.percentile(values, [0.1, 99.9])
    pad = (high - low) * margin
    return low - pad, high + pad


def _save(fig, folder, filename):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def print_eda_summary(df, target):
    """Descriptive statistics and the correlation of every feature with the target."""
    print("  Descriptive statistics (training data):")
    print(df.describe().T[["mean", "std", "min", "50%", "max"]]
          .to_string(float_format=lambda v: f"{v:,.3f}"))
    correlations = df.corr(numeric_only=True)[target].drop(target).sort_values(key=abs, ascending=False)
    print(f"\n  Correlation with {target} (strongest first):")
    for name, value in correlations.items():
        print(f"    {name:<12} {value:+.3f}")
    return correlations


def plot_price_distribution(y, folder, scale, label):
    """Histogram of the target, with mean and median."""
    values = y * scale
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(values, bins=50, color=COLOR, ax=ax)
    ax.axvline(values.mean(), color=ACCENT, linestyle="--", label=f"Mean: {values.mean():,.0f}")
    ax.axvline(values.median(), color="black", linestyle=":", label=f"Median: {values.median():,.0f}")
    at_max = int((values >= values.max() - 1).sum())
    if at_max > 0.02 * len(values):  # many rows share the maximum: the data is capped there
        ax.annotate(f"{at_max:,} rows sit at the maximum\n(prices are capped in the data)",
                    xy=(values.max(), ax.get_ylim()[1] * 0.2), xytext=(-10, 0),
                    textcoords="offset points", ha="right", fontsize=9)
    ax.set_title("Distribution of House Prices")
    ax.set_xlabel(label)
    ax.set_ylabel("Number of rows")
    ax.xaxis.set_major_formatter(_thousands)
    ax.legend()
    return _save(fig, folder, "price_distribution.png")


def plot_correlation_heatmap(df, folder):
    """Heatmap of correlations between all numeric columns."""
    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # show each pair once
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                vmin=-1, vmax=1, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.grid(False)
    ax.set_title("Correlation Between Features and Price")
    return _save(fig, folder, "correlation_heatmap.png")


def plot_feature_distributions(df, numeric_columns, folder):
    """One histogram per numeric feature."""
    columns = 3
    rows = int(np.ceil(len(numeric_columns) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(12, 3.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, numeric_columns):
        # Limit the axis to the 0.5-99.5 percentile so a few extreme values do not squash the plot.
        low, high = df[col].quantile([0.005, 0.995])
        sns.histplot(df[col].clip(low, high), bins=40, color=COLOR, ax=ax)
        ax.set_title(col)
        ax.set_xlabel("")
        ax.set_ylabel("")
    for ax in axes[len(numeric_columns):]:
        ax.axis("off")
    fig.suptitle("Feature Distributions (extreme 1% of values clipped for display)", y=1.0)
    return _save(fig, folder, "feature_distributions.png")


def plot_important_features(df, target, correlations, folder, scale, label, top_n=3):
    """Scatter plots of the features most correlated with price, each with a trend line."""
    top = list(correlations.index[:top_n])
    sample = df.sample(n=min(3000, len(df)), random_state=42)
    fig, axes = plt.subplots(1, len(top), figsize=(5 * len(top), 4.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, col in zip(axes, top):
        # Use the central 99% of the feature so a few extreme rows do not decide the trend line.
        low, high = df[col].quantile([0.005, 0.995])
        central = df[(df[col] >= low) & (df[col] <= high)]
        shown = sample[(sample[col] >= low) & (sample[col] <= high)]
        ax.scatter(shown[col], shown[target] * scale, s=8, alpha=0.3, color=COLOR)
        slope, intercept = np.polyfit(central[col], central[target] * scale, 1)
        x = np.linspace(low, high, 100)
        ax.plot(x, slope * x + intercept, color=ACCENT, linewidth=2)
        ax.set_title(f"{col}  (correlation {correlations[col]:+.2f})")
        ax.set_xlabel(col)
        ax.yaxis.set_major_formatter(_thousands)
    axes[0].set_ylabel(label)
    fig.suptitle("The Three Features Most Correlated With Price (3,000-row sample, central 99% of each feature)", y=1.0)
    return _save(fig, folder, "important_features.png")


def plot_feature_importance(coefficients, folder, scale, label):
    """Bar chart of the model coefficients. Positive pushes the price up, negative pulls it down."""
    table = coefficients.copy()
    table["Effect"] = table["Coefficient"] * scale
    table = table.iloc[::-1]  # largest bar on top
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [COLOR if v >= 0 else ACCENT for v in table["Effect"]]
    bars = ax.barh(table["Feature"], table["Effect"], color=colors)
    ax.bar_label(bars, labels=[f"{v:+,.0f}" for v in table["Effect"]], padding=3, fontsize=9)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("What Moves the Predicted Price\n(change for a one-standard-deviation increase in the feature)")
    ax.set_xlabel(f"Change in predicted {_lower_first(label)}")
    ax.xaxis.set_major_formatter(_thousands)
    margin = table["Effect"].abs().max() * 0.18
    ax.set_xlim(table["Effect"].min() - margin, table["Effect"].max() + margin)
    return _save(fig, folder, "feature_importance.png")


def plot_actual_vs_predicted(y_true, y_pred, folder, scale, label, r2):
    """Scatter of actual against predicted prices. Points on the dashed line are perfect predictions."""
    actual, predicted = np.asarray(y_true) * scale, np.asarray(y_pred) * scale
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(actual, predicted, s=8, alpha=0.3, color=COLOR)
    low, high = _view_limits(np.concatenate([actual, predicted]))
    ax.plot([low, high], [low, high], color=ACCENT, linestyle="--", label="Perfect prediction")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    hidden = int(((actual < low) | (actual > high) | (predicted < low) | (predicted > high)).sum())
    if hidden:
        ax.text(0.02, 0.97, f"{hidden} extreme point(s) outside the view", transform=ax.transAxes,
                va="top", fontsize=9)
    ax.set_title(f"Actual vs Predicted Prices (test set, R² = {r2:.3f})")
    ax.set_xlabel(f"Actual {_lower_first(label)}")
    ax.set_ylabel(f"Predicted {_lower_first(label)}")
    ax.xaxis.set_major_formatter(_thousands)
    ax.yaxis.set_major_formatter(_thousands)
    ax.legend()
    return _save(fig, folder, "actual_vs_predicted.png")


def plot_residuals(y_true, y_pred, folder, scale, label):
    """Residuals (actual - predicted): their distribution and their pattern against the prediction."""
    predicted = np.asarray(y_pred) * scale
    residuals = (np.asarray(y_true) - np.asarray(y_pred)) * scale
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(residuals, bins=50, kde=True, color=COLOR, ax=left)
    left.axvline(0, color=ACCENT, linestyle="--")
    left.set_title("Residual Distribution (test set)")
    left.set_xlabel(f"Residual = actual - predicted ({label.split('(')[-1].rstrip(')')})")
    left.xaxis.set_major_formatter(_thousands)
    res_low, res_high = _view_limits(residuals)
    left.set_xlim(res_low, res_high)
    right.set_ylim(res_low, res_high)
    right.set_xlim(*_view_limits(predicted))
    hidden = int(((residuals < res_low) | (residuals > res_high)).sum())
    if hidden:
        left.text(0.98, 0.95, f"{hidden} extreme residual(s)\nnot shown", transform=left.transAxes,
                  ha="right", va="top", fontsize=9)
    right.scatter(predicted, residuals, s=8, alpha=0.3, color=COLOR)
    right.axhline(0, color=ACCENT, linestyle="--")
    right.set_title("Residuals vs Predicted Price")
    right.set_xlabel(f"Predicted {_lower_first(label)}")
    right.set_ylabel("Residual")
    right.xaxis.set_major_formatter(_thousands)
    right.yaxis.set_major_formatter(_thousands)
    return _save(fig, folder, "residuals.png")
