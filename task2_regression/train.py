"""Train a linear regression on [6**2, 7] and save it."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

from features import FEATURES, build_features

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "data" / "train.csv"
DEFAULT_MODEL = HERE / "model.joblib"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the regression model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to train.csv",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Path to save the trained model",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    df = pd.read_csv(args.data)
    X = build_features(df)
    y = df["target"]

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(
        LinearRegression(),
        X,
        y,
        cv=cv,
        scoring="neg_root_mean_squared_error",
    )
    rmse_scores = -scores
    print(f"CV RMSE: {rmse_scores.mean():.3g} ± {rmse_scores.std():.3g}")

    model = LinearRegression()
    model.fit(X, y)

    coefs = ", ".join(
        f"{name}: {coef:.4f}" for name, coef in zip(FEATURES, model.coef_)
    )
    print(f"Coefficients -> {coefs}, intercept: {model.intercept_:.4f}")

    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    print(f"Model saved to {args.model}")


if __name__ == "__main__":
    main()
