# Task 2: Regression on tabular data

Predict `target` from 53 anonymised features. Metric: RMSE.

## Result

EDA showed that the target is an exact function of two features:

```
target = feature_6² + feature_7
```

- `6²` is an integer from 0 to 99, and `7` is in [0, 1).
- `8` is the sign of `6`, so the target does not use it.
- The other features are not used either: LightGBM trained on all 53 features
  never splits on anything except `6` and `7`.

5-fold cross-validation on `train.csv`:

| Model | Features | RMSE |
|---|---|---|
| Linear regression | all 53 | 28.9 (same as predicting the mean) |
| LightGBM | all 53 | 0.021 |
| Linear regression | `6²`, `7` | ~1e-14 |

The final model is a linear regression on `6²` and `7`. It learns coefficients 1, 1 and
intercept 0, which is the formula above. Details are in
[notebooks/eda.ipynb](notebooks/eda.ipynb).

## Files

| File | |
|---|---|
| `notebooks/eda.ipynb` | exploratory data analysis and model comparison |
| `features.py` | builds the model features; used by both scripts |
| `train.py` | cross-validation, trains the model, saves `model.joblib` |
| `predict.py` | predicts for `hidden_test.csv` and saves `predictions.csv` |
| `predictions.csv` | predictions for `hidden_test.csv` |
| `test_features.py` | tests |

`predictions.csv` has one column, `target`. Row *i* is the prediction for row *i* of
`hidden_test.csv`.

## How to run

The data is not in the repository. Put `train.csv` and `hidden_test.csv` into
`task2_regression/data/`.

From the repository root, in Docker:

```bash
docker compose run --rm -T dev python task2_regression/train.py
docker compose run --rm -T dev python task2_regression/predict.py
```

Or locally (Python 3.12):

```bash
pip install -r task2_regression/requirements.txt
python task2_regression/train.py
python task2_regression/predict.py
```

To open the notebook locally, also `pip install jupyterlab`.

Both scripts have default paths; `--help` lists the options (`--data`, `--model`, `--output`).
