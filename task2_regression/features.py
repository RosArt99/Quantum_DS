import pandas as pd

FEATURES = ["6_sq", "7"]
RAW_COLUMNS = ["6", "7"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    missing_cols = set(RAW_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    result = pd.DataFrame(index=df.index)

    result["6_sq"] = df["6"] ** 2
    result["7"] = df["7"]

    return result[FEATURES]
