"""House Price Prediction: runs the full training pipeline.

Steps: load data, clean it, split 80/20, explore the training data, train Linear
Regression, evaluate on the test set, save the model, metadata and charts.

Usage:
    python main.py                                   # California Housing dataset
    python main.py --data my.csv --target Price      # your own CSV file
    python main.py --output-dir some_folder          # write models/ and outputs/ elsewhere
Then launch the web app with:  streamlit run app.py
"""

import argparse
import sys
from datetime import date
from pathlib import Path

from src import data_preprocessing as prep
from src import eda, model_training, prediction

BASE_DIR = Path(__file__).parent

# In California Housing the target is in units of $100,000 (5.0 means $500,000).
CALIFORNIA = {
    "name": "California Housing (scikit-learn)",
    "source": "1990 US Census, one row per census block group. Pace and Barry (1997). "
              "Loaded with sklearn.datasets.fetch_california_housing.",
    "scale": 100_000,
    "currency": "$",
    "value_label": "House price (USD)",
    "unit_text": "$100,000",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train the house price model.")
    parser.add_argument("--data", help="path to your own CSV file (default: California Housing)")
    parser.add_argument("--target", default=prep.DEFAULT_TARGET,
                        help=f"name of the price column (default: {prep.DEFAULT_TARGET})")
    parser.add_argument("--output-dir", default=str(BASE_DIR),
                        help="folder that receives models/ and outputs/ (default: the project folder)")
    return parser.parse_args()


def heading(title):
    print(f"\n{'=' * 64}\n{title}\n{'=' * 64}")


def main():
    args = parse_args()
    try:
        run(args)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
        print(f"\nError: {error}")
        sys.exit(1)


def run(args):
    root = Path(args.output_dir)
    model_path = root / "models" / "house_price_model.pkl"
    metadata_path = root / "models" / "model_metadata.json"
    charts_dir = root / "outputs" / "charts"
    report_path = root / "outputs" / "evaluation_report.txt"

    heading("1. LOADING DATA")
    if args.data:
        raw = prep.load_csv(args.data)
        info = {"name": f"Custom CSV ({Path(args.data).name})", "source": f"User-supplied file: {args.data}",
                "scale": 1, "currency": "", "value_label": args.target, "unit_text": "target units"}
        target = args.target
    else:
        raw = prep.load_california_housing()
        info, target = CALIFORNIA, prep.DEFAULT_TARGET
    print(f"  Dataset: {info['name']}")

    heading("2. DATASET OVERVIEW (raw data)")
    overview = prep.dataset_overview(raw)
    prep.print_overview(overview)

    heading("3. CLEANING")
    df, clean_stats = prep.clean_data(raw, target)
    prep.print_cleaning_summary(clean_stats)
    numeric, categorical = prep.split_columns(df, target)
    print(f"  Numeric features    : {numeric}")
    print(f"  Categorical features: {categorical or 'none'}")

    heading("4. OUTLIERS (IQR rule, rows are kept)")
    outliers = prep.find_outliers(df, numeric + [target])
    print(outliers.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    heading("5. TRAIN-TEST SPLIT (80% / 20%, random_state=42)")
    X_train, X_test, y_train, y_test = model_training.split_data(df, target)
    print(f"  Training rows: {len(X_train):,}   Test rows: {len(X_test):,}")

    heading("6. EXPLORATORY DATA ANALYSIS (training data only)")
    train_df = X_train.assign(**{target: y_train})
    correlations = eda.print_eda_summary(train_df, target)
    scale, label = info["scale"], info["value_label"]
    chart_paths = [
        eda.plot_price_distribution(y_train, charts_dir, scale, label),
        eda.plot_correlation_heatmap(train_df, charts_dir),
        eda.plot_feature_distributions(train_df, numeric, charts_dir),
        eda.plot_important_features(train_df, target, correlations, charts_dir, scale, label),
    ]

    heading("7. TRAINING LINEAR REGRESSION")
    pipeline = model_training.build_pipeline(numeric, categorical)
    pipeline.fit(X_train, y_train)  # imputer, scaler and encoder learn from training rows only
    coefficients = model_training.feature_coefficients(pipeline)
    print(f"  Intercept: {pipeline.named_steps['model'].intercept_:,.4f}")
    print(coefficients.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

    heading("8. EVALUATION")
    train_metrics, _ = model_training.evaluate(pipeline, X_train, y_train)
    metrics, predictions = model_training.evaluate(pipeline, X_test, y_test)
    print(f"  Test  R2   : {metrics['r2']:.4f}   (training R2: {train_metrics['r2']:.4f})")
    print(f"  Test  MAE  : {metrics['mae']:.4f}   = {metrics['mae'] * scale:,.0f} in price units")
    print(f"  Test  MSE  : {metrics['mse']:.4f}")
    print(f"  Test  RMSE : {metrics['rmse']:.4f}   = {metrics['rmse'] * scale:,.0f} in price units")
    chart_paths += [
        eda.plot_feature_importance(coefficients, charts_dir, scale, label),
        eda.plot_actual_vs_predicted(y_test, predictions, charts_dir, scale, label, metrics["r2"]),
        eda.plot_residuals(y_test, predictions, charts_dir, scale, label),
    ]

    heading("9. SAVING MODEL, METADATA, CHARTS AND REPORT")
    model_training.save_model(pipeline, model_path)
    metadata = {
        "model": "Linear Regression (scikit-learn Pipeline)",
        "trained_on": date.today().isoformat(),
        "dataset": info,
        "target": target,
        "random_state": model_training.RANDOM_STATE,
        "rows": {"raw": overview["rows"], "after_cleaning": len(df),
                 "train": len(X_train), "test": len(X_test)},
        "numeric_features": numeric,
        "categorical_features": categorical,
        "feature_info": model_training.build_feature_info(X_train, numeric, categorical),
        "metrics": {"test": metrics, "train": train_metrics},
        "coefficients": coefficients.to_dict(orient="records"),
        "cleaning": clean_stats,
    }
    model_training.save_metadata(metadata, metadata_path)
    write_report(metadata, coefficients, outliers, report_path)
    for path in [model_path, metadata_path, report_path, *chart_paths]:
        print(f"  Saved: {path}")

    heading("10. SAMPLE PREDICTIONS (saved model, rows from the test set)")
    reloaded = prediction.load_model(model_path)
    for position in (0, 1, 2):
        row = X_test.iloc[position].to_dict()
        guess = prediction.predict_price(reloaded, row, metadata)
        print(f"  Input    : { {k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()} }")
        print(f"  Predicted: {guess * scale:,.0f}   Actual: {y_test.iloc[position] * scale:,.0f}\n")
    print("Done. Launch the web app with:  streamlit run app.py")


def write_report(metadata, coefficients, outliers, report_path):
    """Save the evaluation results as a text file."""
    scale = metadata["dataset"]["scale"]
    test = metadata["metrics"]["test"]
    lines = [
        "House Price Prediction: evaluation report",
        f"Dataset : {metadata['dataset']['name']}",
        f"Rows    : {metadata['rows']}",
        "",
        "Test-set metrics (Linear Regression)",
        f"  R2   : {test['r2']:.4f}",
        f"  MAE  : {test['mae']:.4f}  ({test['mae'] * scale:,.0f})",
        f"  MSE  : {test['mse']:.4f}",
        f"  RMSE : {test['rmse']:.4f}  ({test['rmse'] * scale:,.0f})",
        f"Training R2: {metadata['metrics']['train']['r2']:.4f}",
        "",
        "Coefficients (numeric features are standardised)",
        coefficients.to_string(index=False, float_format=lambda v: f"{v:+.4f}"),
        "",
        "Outliers (IQR rule)",
        outliers.to_string(index=False, float_format=lambda v: f"{v:,.2f}"),
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
