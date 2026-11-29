import numpy as np
import pandas as pd
import pytest

N = 200

@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """Raw frame with both targets: 'label' (str, binary) and 'price' (float)."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "age": rng.integers(18, 70, N).astype(float),
        "income": rng.normal(50_000, 15_000, N),
        "score": rng.normal(0, 1, N),
        "city": rng.choice(["A", "B", "C"], N),
    })
    df["price"] = (
        3 * df["age"] + 0.01 * df["income"] + 20 * df["score"] + rng.normal(0, 10, N)
    )
    logit = 0.03 * (df["age"] - 44) + df["score"]
    df["label"] = np.where(logit + rng.normal(0, 1, N) > 0, "yes", "no")

    df.loc[rng.choice(N, 8, replace=False), "income"] = np.nan
    df.loc[rng.choice(N, 5, replace=False), "city"] = np.nan
    return df

@pytest.fixture
def clf_csv(tmp_path, synthetic_df):
    """Classification CSV (target: label). The regression target is removed."""
    p = tmp_path / "clf.csv"
    synthetic_df.drop(columns="price").to_csv(p, index=False)
    return p

@pytest.fixture
def reg_csv(tmp_path, synthetic_df):
    """Regression CSV (target: price). The classification target is removed."""
    p = tmp_path / "reg.csv"
    synthetic_df.drop(columns="label").to_csv(p, index=False)
    return p