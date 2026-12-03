# Data

This project does not store a dataset in the repository. The default dataset is downloaded by scikit-learn the first time you run `python main.py`.

## Default dataset: California Housing (real data)

| | |
|---|---|
| Name | California Housing |
| Origin | 1990 US Census, one row per census block group (a small area of about 600 to 3,000 people) |
| Citation | Pace, R. K. and Barry, R. (1997). *Sparse Spatial Autoregressions*. Statistics and Probability Letters, 33, 291-297. |
| Access | `sklearn.datasets.fetch_california_housing` ([documentation](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)) |
| Size | 20,640 rows, 8 features, 1 target |
| Missing values | None |

### Columns

| Column | Meaning |
|---|---|
| `MedInc` | Median household income in the block group, in tens of thousands of US dollars |
| `HouseAge` | Median age of houses, in years |
| `AveRooms` | Average number of rooms per household |
| `AveBedrms` | Average number of bedrooms per household |
| `Population` | Number of people in the block group |
| `AveOccup` | Average number of people per household |
| `Latitude` | Latitude of the block group |
| `Longitude` | Longitude of the block group |
| `MedHouseVal` | **Target.** Median house value, in units of $100,000 (2.5 means $250,000) |

### Known limitations of this dataset
- **The values are from 1990.** Predictions are not current prices.
- **Prices are capped.** House values above $500,000 are stored as 5.00001 (about 5% of rows), so the data does not show how expensive the most expensive areas really are.
- **House age is capped at 52 years.**
- **Each row is an area, not a single house.** `AveRooms`, `AveBedrms` and `AveOccup` are averages, and a few rows have extreme values (in the training data `AveRooms` reaches 141.9 and `AveOccup` reaches 1,243).

## Using your own CSV file

Any CSV with numeric or text feature columns and a numeric price column works:

```
python main.py --data data/my_houses.csv --target Price
```

- `--target` is the name of the price column. The default is `MedHouseVal`.
- Missing numbers are filled with the column median, missing text with the most common value. Text columns are one-hot encoded.
- Rows with a missing or non-positive price are dropped, and duplicate rows are removed.
- The web app reads the feature list from the saved model, so it builds its input form from your columns.

Files placed in `data/` are ignored by Git (only this README is kept). Check the licence of any dataset before you publish it.
