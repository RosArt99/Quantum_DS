import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features import FEATURES, build_features

HERE = Path(__file__).resolve().parent


def test_build_features_values():
    df = pd.DataFrame({"6": [-2.0, 0.0, 3.0], "7": [0.1, 0.5, 0.9]})
    result = build_features(df)
    assert result["6_sq"].tolist() == [4.0, 0.0, 9.0]
    assert result["7"].tolist() == [0.1, 0.5, 0.9]


def test_build_features_keeps_only_model_columns_in_order():
    df = pd.DataFrame({"7": [0.5], "0": [123], "6": [2.0], "target": [4.5]})
    assert list(build_features(df).columns) == FEATURES


def test_build_features_keeps_index():
    df = pd.DataFrame({"6": [1.0, 2.0], "7": [0.1, 0.2]}, index=[10, 20])
    assert build_features(df).index.tolist() == [10, 20]


def test_build_features_does_not_modify_input():
    df = pd.DataFrame({"6": [1.0, 2.0], "7": [0.1, 0.2]})
    original = df.copy()
    build_features(df)
    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("columns", [["7"], ["6"], ["0", "1"]])
def test_build_features_missing_columns(columns):
    df = pd.DataFrame({c: [1.0] for c in columns})
    with pytest.raises(ValueError, match="Missing required columns"):
        build_features(df)


def test_train_and_predict_scripts(tmp_path):
    """Run train.py and predict.py on small synthetic data, like from the terminal."""
    rng = np.random.default_rng(0)
    n = 200
    k = rng.integers(0, 100, n)
    df = pd.DataFrame(
        {
            "6": np.sqrt(k) * rng.choice([-1, 1], n),
            "7": rng.random(n),
            "8": rng.integers(0, 2, n),  # extra column, must be ignored
        }
    )
    df["target"] = df["6"] ** 2 + df["7"]

    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    model = tmp_path / "model.joblib"
    output = tmp_path / "predictions.csv"
    df.to_csv(train_csv, index=False)
    df.drop(columns="target").to_csv(test_csv, index=False)

    for args in (
        ["train.py", "--data", train_csv, "--model", model],
        ["predict.py", "--data", test_csv, "--model", model, "--output", output],
    ):
        subprocess.run([sys.executable, HERE / args[0], *args[1:]], check=True)

    predictions = pd.read_csv(output)
    assert list(predictions.columns) == ["target"]
    assert len(predictions) == n
    assert np.allclose(predictions["target"], df["target"])


def test_predict_without_model(tmp_path):
    result = subprocess.run(
        [sys.executable, HERE / "predict.py", "--model", tmp_path / "missing.joblib"],
        capture_output=True,
        text=True,
        check=False,  # the script is expected to fail here
    )
    assert result.returncode == 1
    assert "Run train.py first" in result.stderr
