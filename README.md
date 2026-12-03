# House Price Prediction System

A machine learning project that predicts house prices with **Linear Regression**, built on the real California Housing dataset. It covers the whole workflow: cleaning, exploratory data analysis, training, evaluation, saving the model, and a Streamlit web app where you can enter property details and get a price estimate.

> **Read this first:** the dataset comes from the **1990 US Census**. The model estimates 1990 California prices for census areas. It does not give today's market prices, and it is not a valuation tool.

## Problem Statement
Given a few facts about a neighbourhood (income, house age, rooms, population, location), estimate the median house value there.

## Project Objectives
- Load and clean a real housing dataset.
- Explore it: distributions, missing values, duplicates, outliers, correlations.
- Build a preprocessing and Linear Regression pipeline that does not leak test data into training.
- Evaluate with R², MAE, MSE and RMSE on data the model has not seen.
- Save the trained pipeline and load it in a web app, without retraining.

## Features
- Works with the California Housing dataset out of the box, or with your own CSV file.
- Handles missing values, wrong data types, infinite values, duplicates and invalid prices.
- Seven charts saved to `outputs/charts/`.
- One `Pipeline` holds imputation, scaling, encoding and the model, so the saved file is complete.
- Streamlit app with a dashboard and a prediction page, input validation and clear error messages.
- The app starts without the dataset and without training. It only needs the saved model.

## Technology Stack
Python 3, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit, Joblib, Git and GitHub.

## Dataset Source and Description
**California Housing**, a real dataset from the 1990 US Census (Pace and Barry, 1997), loaded with `sklearn.datasets.fetch_california_housing`. It has 20,640 rows. Each row is a census block group (a small area), not a single house. See [`data/README.md`](data/README.md) for the full column list, limitations and how to use your own CSV.

| Column | Meaning |
|---|---|
| `MedInc` | Median household income, in tens of thousands of dollars |
| `HouseAge` | Median house age in years |
| `AveRooms` | Average rooms per household |
| `AveBedrms` | Average bedrooms per household |
| `Population` | People in the area |
| `AveOccup` | Average household size |
| `Latitude`, `Longitude` | Location of the area |
| `MedHouseVal` | **Target**: median house value, in units of 100,000 USD |

No synthetic data is used for training. The repository does not contain any synthetic dataset.

## Data Cleaning Methodology
Implemented in `src/data_preprocessing.py`:

| Problem | What happens |
|---|---|
| Numbers stored as text (`"3.5"`, `"n/a"`) | Column converted to numeric. Entries that are not numbers become missing values. |
| Infinite values | Treated as missing |
| Missing price | Row dropped |
| Price of zero or less | Row dropped |
| Duplicate rows | Removed |
| Missing feature values | Kept, then filled **inside the pipeline** (median for numbers, most common value for text), so the fill values come from training data only |

On California Housing none of these problems occur: there are no missing values, no duplicates, and all columns are numeric. The code handles them for custom CSV files, and the checks were exercised with deliberately damaged test data (see Testing).

**Outliers** are identified with the IQR rule (a value below Q1 - 1.5 x IQR or above Q3 + 1.5 x IQR), and reported but **not removed**. They are real records, and removing them would change what the model is asked to predict.

| Feature | Outliers | Share of rows |
|---|---|---|
| MedInc | 681 | 3.30% |
| HouseAge | 0 | 0.00% |
| AveRooms | 511 | 2.48% |
| AveBedrms | 1,424 | 6.90% |
| Population | 1,196 | 5.79% |
| AveOccup | 711 | 3.44% |
| Latitude / Longitude | 0 | 0.00% |
| MedHouseVal (price) | 1,071 | 5.19% |

## Exploratory Data Analysis
All EDA charts use the **training rows only**, so the test set cannot influence any decision. Charts are in `outputs/charts/`.

- **Price distribution** (`price_distribution.png`): right-skewed (mean about 206,900 USD, median about 179,700 USD over all rows). 965 rows (4.7%) sit exactly at 500,001 USD, so prices are **capped** in the data.
- **Correlations** (`correlation_heatmap.png`): income has by far the strongest link with price (+0.69). Rooms (+0.16), latitude (-0.14) and house age (+0.10) are weak. Latitude and longitude are strongly correlated with each other (-0.92), and so are average rooms and average bedrooms (+0.84).
- **Feature distributions** (`feature_distributions.png`): income, rooms and population are skewed to the right. Latitude and longitude show two clusters, around Los Angeles and the San Francisco Bay Area. House age is capped at 52 (1,273 rows).
- **Important features** (`important_features.png`): price against the three most correlated features, central 99% of values.

| Feature | Correlation with price (training rows) |
|---|---|
| MedInc | +0.691 |
| AveRooms | +0.158 |
| Latitude | -0.143 |
| HouseAge | +0.104 |
| AveBedrms | -0.051 |
| Longitude | -0.046 |
| Population | -0.026 |
| AveOccup | -0.022 |

## Feature Engineering and Preprocessing
Eight numeric features, no categorical ones. All eight are used, so no features were selected using the test data. A `ColumnTransformer` applies, per column type:

- **Numeric:** median imputation, then `StandardScaler` (mean 0, standard deviation 1).
- **Categorical** (for custom CSV files): most-frequent imputation, then one-hot encoding that ignores unseen categories.

The `ColumnTransformer` and the `LinearRegression` model sit in one scikit-learn `Pipeline`. Calling `fit` on the training rows is the only time the imputer, scaler and encoder learn anything, so **no information leaks from the test set**.

## Linear Regression Explained
Linear Regression predicts the price as a weighted sum of the features:

```
price = intercept + w1 x feature1 + w2 x feature2 + ... + w8 x feature8
```

Training finds the weights that minimise the squared difference between predicted and actual prices (ordinary least squares). Because the features are standardised, each weight is the change in the predicted price when that feature rises by one standard deviation, so the weights can be compared.

| Feature | Weight (units of 100,000 USD) | Effect of +1 standard deviation |
|---|---|---|
| Latitude | -0.8969 | -89,693 USD |
| Longitude | -0.8698 | -86,984 USD |
| MedInc | +0.8544 | +85,438 USD |
| AveBedrms | +0.3393 | +33,926 USD |
| AveRooms | -0.2944 | -29,441 USD |
| HouseAge | +0.1225 | +12,255 USD |
| AveOccup | -0.0408 | -4,083 USD |
| Population | -0.0023 | -231 USD |

(Intercept: 2.0719.) **Do not read single weights as causes.** Latitude and longitude are highly correlated, and so are rooms and bedrooms, so the model splits their joint effect between them. That is how AveRooms can have a negative weight even though its plain correlation with price is positive.

The model is simple on purpose. It assumes straight-line relationships and cannot capture effects like "expensive coast, cheap inland" beyond a linear tilt, and it is sensitive to outliers.

## Model Evaluation Results
80% of rows for training (16,512), 20% for testing (4,128), `random_state=42`. The test set was used once, after training. Values come from `python main.py` and are saved in `outputs/evaluation_report.txt` and `models/model_metadata.json`. They are not typed in by hand.

| Metric | Test set | Meaning |
|---|---|---|
| **R²** | **0.5758** | The model explains about 58% of the variation in prices |
| **MAE** | 0.5332 (about 53,320 USD) | Average size of the error |
| **MSE** | 0.5559 | Mean squared error, in (100,000 USD)² |
| **RMSE** | 0.7456 (about 74,558 USD) | Typical error, with large errors weighted more |

R² on the training rows is 0.6126, close to the test value, so the model is not overfitting. It is, however, **underfitting**: a straight-line model leaves a lot of the price variation unexplained.

What the diagnostic charts show:
- `actual_vs_predicted.png`: predictions follow the diagonal for mid-range prices but spread widely. The vertical line at 500,000 USD is the capped prices (184 of the 4,128 test rows), which the model cannot reproduce. 15 predictions are below zero.
- `residuals.png`: errors are centred near zero but skewed. The diagonal band in the right panel is the capped rows (actual price fixed at 500,001 USD).
- One test row has extreme inputs (about 133 average rooms per household, in an area of 36 people) and gets a prediction of about 1,150,000 USD against an actual price of 162,500 USD. This is a typical weakness of linear models with outliers. The two charts crop the view to the central 99.8% and say how many points fall outside.

## Installation
```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
The first run of `main.py` downloads the dataset (a small file, cached by scikit-learn) and needs an internet connection.

## How to Run the Project
Train, evaluate and save the model, charts and report:
```
python main.py
```
A trained model, its metadata and all charts are already included in the repository, so this step is only needed to reproduce the results or to train on your own data:
```
python main.py --data data/my_houses.csv --target Price
python main.py --output-dir some_folder      # write models/ and outputs/ somewhere else
```

## How to Launch Streamlit
```
streamlit run app.py
```
Then open http://localhost:8501. The sidebar switches between two pages:

- **Dashboard:** introduction, model performance cards, dataset overview, important features and all charts.
- **Predict Price:** enter the eight property features and press **Predict Price**.

Input checks: values must be numbers inside the range seen in training (otherwise the app shows an error), bedrooms cannot exceed rooms, and values that are valid but unusual produce a warning. If the model file is missing, the app shows how to create it instead of crashing.

## Screenshots
Dashboard:

![Dashboard](outputs/screenshots/dashboard.png)

Important features:

![Important features](outputs/screenshots/dashboard_features.png)

Prediction page with a result:

![Prediction page](outputs/screenshots/predict.png)

Phone-width layout (cards stack vertically):

![Dashboard on a phone-width screen](outputs/screenshots/dashboard_mobile.png)

## Project Structure
```
house-price-prediction/
├── data/
│   └── README.md                 # dataset documentation
├── models/
│   ├── house_price_model.pkl     # saved pipeline (preprocessing + Linear Regression)
│   └── model_metadata.json       # metrics, feature ranges and dataset info used by the app
├── outputs/
│   ├── charts/                   # EDA and evaluation charts
│   ├── screenshots/              # app screenshots used in this README
│   └── evaluation_report.txt     # metrics from the latest run
├── src/
│   ├── data_preprocessing.py     # loading, cleaning, outliers, preprocessing pipeline
│   ├── eda.py                    # statistics and all charts
│   ├── model_training.py         # split, training, metrics, saving
│   └── prediction.py             # loading the model, validating inputs, predicting
├── .streamlit/
│   └── config.toml               # theme and server settings
├── app.py                        # Streamlit web app
├── main.py                       # runs the full training pipeline
├── requirements.txt
├── README.md
└── .gitignore
```

## Deployment Instructions (Streamlit Community Cloud)
Nothing is deployed automatically. To deploy yourself:

1. Push this project to a **public GitHub repository**. Keep `models/`, `outputs/` and `requirements.txt` in it, because the app needs the saved model and charts.
2. Sign in at https://share.streamlit.io with your GitHub account.
3. Choose **Create app**, select the repository, the `main` branch, and `app.py` as the main file.
4. Open **Advanced settings** and pick Python 3.10 to 3.13.
5. Click **Deploy**. The first build installs `requirements.txt`.

Notes:
- The saved model is a pickle file, so it depends on the scikit-learn version. `requirements.txt` limits scikit-learn to `>=1.7.2,<1.8` for this reason. If you change that range, run `python main.py` again and commit the new `models/` folder.
- The app does not download the dataset or train, so it does not need internet access at runtime.

## Testing
Checks run during development, using the real dataset plus deliberately damaged test data (never used for training the shipped model):
- Dataset loading (20,640 x 9), missing values, duplicates, text-as-number columns, infinite values, non-positive prices.
- 80/20 split sizes, reproducibility and no overlap. Scaler mean equals the training mean, and imputer medians equal the training medians.
- R², MAE, MSE and RMSE recomputed by hand from the predictions, and compared with the saved values.
- Save and reload gives identical predictions. A missing or corrupt model file gives a readable error.
- A custom CSV with a text category and missing values runs end to end.
- The Streamlit app, driven with Streamlit's test framework and with a real server launch: dashboard metrics match the saved results, a prediction works, invalid input shows errors, and a missing model shows the instruction.

## Future Improvements
- Try models that capture non-linear effects (for example gradient boosting) and compare them with Linear Regression.
- Add engineered features, such as distance to the coast or to major cities, and rooms per person.
- Handle the price cap, for example by excluding capped rows or using a model for censored data.
- Use cross-validation for a more stable performance estimate, and tune hyperparameters.
- Add a map to the prediction page.
- Add automated tests with `pytest`.
