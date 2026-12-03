"""Load the trained regression model and generate predictions."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from features import build_features

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "data" / "hidden_test.csv"
DEFAULT_MODEL = HERE / "model.joblib"
DEFAULT_OUTPUT = HERE / "predictions.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate predictions using the trained model."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to hidden_test.csv",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Path to trained model.joblib",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to save predictions.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model}. Run train.py first.")

    model = joblib.load(args.model)
    df = pd.read_csv(args.data)
    X = build_features(df)

    predictions = model.predict(X)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"target": predictions}).to_csv(args.output, index=False)

    print(
        f"Predicted {len(predictions)} rows "
        f"(min: {predictions.min():.4f}, max: {predictions.max():.4f}). "
        f"Saved to {args.output}"
    )


if __name__ == "__main__":
    main()
