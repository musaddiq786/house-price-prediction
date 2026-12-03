"""House Price Prediction System: Streamlit web app.

Run with:  streamlit run app.py

The app only LOADS the model saved by main.py. It never trains anything,
so it starts quickly. Train first with:  python main.py
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from src import prediction

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "house_price_model.pkl"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"
CHARTS_DIR = BASE_DIR / "outputs" / "charts"

# Friendly names and explanations for the California Housing columns.
# Other column names fall back to the column name itself.
FEATURE_TEXT = {
    "MedInc": ("Median income", "Median household income of the area, in tens of thousands of US dollars (3.5 means \\$35,000)."),
    "HouseAge": ("Median house age (years)", "Median age of the houses in the area."),
    "AveRooms": ("Average rooms per household", "Average number of rooms in a household."),
    "AveBedrms": ("Average bedrooms per household", "Average number of bedrooms in a household."),
    "Population": ("Population of the area", "Number of people living in the census block group."),
    "AveOccup": ("Average household size", "Average number of people per household."),
    "Latitude": ("Latitude", "North-south position. Los Angeles is about 34.05, San Francisco about 37.77."),
    "Longitude": ("Longitude", "East-west position. Los Angeles is about -118.24, San Francisco about -122.42."),
}
INPUT_FORMAT = {"Population": ("%.0f", 10.0), "Latitude": ("%.4f", 0.01), "Longitude": ("%.4f", 0.01),
                "HouseAge": ("%.0f", 1.0)}  # name -> (display format, step)

st.set_page_config(page_title="House Price Prediction System", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1200px;}
    [data-testid="stMetricValue"] {font-size: 1.8rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    return prediction.load_model(MODEL_PATH)


@st.cache_data
def get_metadata():
    return prediction.load_metadata(METADATA_PATH)


def money(raw_value, metadata):
    """Format a value in the model's units (for example 2.5 -> $250,000)."""
    info = metadata["dataset"]
    return f"{info.get('currency', '')}{raw_value * info['scale']:,.0f}"


def show_chart(filename, caption=None):
    path = CHARTS_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Chart not found: {filename}. Run `python main.py` to create it.")


def dashboard_page(metadata):
    st.header("Dashboard")
    st.write(
        "This app estimates house prices from the characteristics of a neighbourhood, using a "
        "**Linear Regression** model. It was trained on the California Housing dataset "
        "(1990 US Census) and evaluated on data the model had not seen during training."
    )
    st.info(
        "The prices come from **1990 census data**, one row per census block group. They are not "
        "current market prices, and the model gives estimates, not valuations."
    )

    test = metadata["metrics"]["test"]
    unit = metadata["dataset"]["unit_text"]
    st.subheader("Model performance (test set)")
    cols = st.columns(4)
    with cols[0], st.container(border=True):
        st.metric("R² score", f"{test['r2']:.3f}",
                  help="Share of the variation in prices the model explains. 1.0 is perfect, 0 is no better than always guessing the average.")
    with cols[1], st.container(border=True):
        st.metric("MAE", money(test["mae"], metadata),
                  help="Mean absolute error: the average size of the prediction error.")
    with cols[2], st.container(border=True):
        st.metric("RMSE", money(test["rmse"], metadata),
                  help="Root mean squared error: like MAE, but large errors count more.")
    with cols[3], st.container(border=True):
        st.metric("MSE", f"{test['mse']:.3f}",
                  help=f"Mean squared error, in squared units of the target ({unit}²).")
    train_r2 = metadata["metrics"]["train"]["r2"]
    st.caption(f"R² on the training data was {train_r2:.3f}, close to the test value, "
               "so the model is not simply memorising its training rows.")

    st.subheader("Dataset overview")
    rows = metadata["rows"]
    cols = st.columns(4)
    for col, (label, value) in zip(cols, [("Rows used", rows["after_cleaning"]), ("Features", len(metadata["feature_info"])),
                                          ("Training rows", rows["train"]), ("Test rows", rows["test"])]):
        with col, st.container(border=True):
            st.metric(label, f"{value:,}")
    st.write(f"**Dataset:** {metadata['dataset']['name']}. {metadata['dataset']['source']}")
    ranges = pd.DataFrame([
        {"Feature": FEATURE_TEXT.get(name, (name, ""))[0], "Min": info["min"], "Median": info["median"], "Max": info["max"]}
        for name, info in metadata["feature_info"].items() if info["type"] == "numeric"
    ])
    st.dataframe(ranges, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["Min", "Median", "Max"]})

    st.subheader("Important features")
    left, right = st.columns([3, 2])
    with left:
        show_chart("feature_importance.png")
    with right:
        coefficients = pd.DataFrame(metadata["coefficients"])
        top = coefficients.iloc[0]
        st.write(
            "The model standardises each numeric feature, so its coefficients can be compared. "
            "The bars show how much the predicted price changes when a feature rises by one standard deviation, "
            "with the other features held fixed."
        )
        st.write(
            f"The largest effect comes from **{top['Feature']}**. Median income has the strongest simple "
            "correlation with price. Latitude and longitude carry the location effect together, and "
            "they (like average rooms and bedrooms) are strongly correlated with each other, so read "
            "each coefficient as part of a group, not as a standalone cause."
        )

    st.subheader("Charts")
    tabs = st.tabs(["Price distribution", "Correlations", "Feature distributions", "Top features vs price",
                    "Actual vs predicted", "Residuals"])
    charts = ["price_distribution.png", "correlation_heatmap.png", "feature_distributions.png",
              "important_features.png", "actual_vs_predicted.png", "residuals.png"]
    for tab, chart in zip(tabs, charts):
        with tab:
            show_chart(chart)


def input_widget(name, info, column):
    """One input control for one feature. Returns the entered value."""
    label, help_text = FEATURE_TEXT.get(name, (name, ""))
    if info["type"] == "categorical":
        default = info["categories"].index(info["most_common"])
        return column.selectbox(label, info["categories"], index=default, key=name)
    fmt, step = INPUT_FORMAT.get(name, ("%.2f", 0.1))
    hint = f"{help_text} Training data range: {info['min']:g} to {info['max']:g}.".strip()
    return column.number_input(label, value=float(info["median"]), step=step, format=fmt, key=name, help=hint)


def predict_page(metadata, model):
    st.header("Predict a House Price")
    st.write("Describe the neighbourhood, then press **Predict Price**. Starting values are the typical (median) values in the training data.")

    values = {}
    with st.form("prediction_form"):
        columns = st.columns(2)
        for position, (name, info) in enumerate(metadata["feature_info"].items()):
            values[name] = input_widget(name, info, columns[position % 2])
        submitted = st.form_submit_button("Predict Price", type="primary")

    if not submitted:
        return

    errors, warnings = prediction.validate_inputs(
        values, metadata, labels={name: text[0] for name, text in FEATURE_TEXT.items()})
    if errors:
        st.error("Please fix the following before predicting:")
        for message in errors:
            st.error(message)
        return
    for message in warnings:
        st.warning(message)

    estimate = prediction.predict_price(model, values, metadata)
    if estimate <= 0:
        st.warning("These inputs combine into an estimate that is not a usable price. "
                   "This can happen with unusual combinations, because a linear model has no lower limit. "
                   "Try values closer to the typical ones.")
        return

    mae = metadata["metrics"]["test"]["mae"]
    # Streamlit markdown treats a pair of "$" signs as math, so escape them in captions.
    safe = lambda value: money(value, metadata).replace("$", "\\$")
    with st.container(border=True):
        st.metric("Estimated median house value", money(estimate, metadata))
        st.caption(f"On the test set, estimates were off by {safe(mae)} on average (MAE). "
                   f"A rough range for this estimate is {safe(max(estimate - mae, 0))} "
                   f"to {safe(estimate + mae)}.")
    st.info(
        "This is a statistical estimate, not a guaranteed market valuation. The model was trained on 1990 census data "
        "and a plain Linear Regression, so it cannot capture everything that affects a price."
    )


def main():
    st.title("House Price Prediction System")
    try:
        model = get_model()
        metadata = get_metadata()
    except (FileNotFoundError, RuntimeError) as error:
        st.error(str(error))
        st.write("Create the model by running this command in the project folder, then reload this page:")
        st.code("python main.py", language="bash")
        st.stop()

    with st.sidebar:
        st.header("Navigation")
        page = st.radio("Page", ["Dashboard", "Predict Price"], label_visibility="collapsed")
        st.divider()
        st.caption(f"Model: {metadata['model']}")
        st.caption(f"Trained on: {metadata['trained_on']}")

    if page == "Dashboard":
        dashboard_page(metadata)
    else:
        predict_page(metadata, model)


main()
