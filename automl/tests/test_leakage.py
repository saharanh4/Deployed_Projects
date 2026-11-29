import numpy as np
import pandas as pd

from automl.cleaning import apply_drop_columns, find_drop_columns
from automl.preprocessing import build_preprocessor

MISSING, ID_RATIO = 0.5, 0.95

def test_constant_in_train_is_flagged():
    X_train = pd.DataFrame({"a": np.arange(10.0), "c": 1.0})
    X_test = pd.DataFrame({"a": np.arange(5.0), "c": np.arange(5.0)})  # varies in test

    drops = find_drop_columns(X_train, MISSING, ID_RATIO)

    assert drops["constant"] == ["c"]
    assert "c" not in apply_drop_columns(X_test, drops).columns


def test_high_missing_uses_train_rate_only():
    # train: 40% missing. test: 100% missing. Stacked: 52% missing.
    X_train = pd.DataFrame({"c": [np.nan] * 64 + [1.0, 2.0] * 48})
    X_test = pd.DataFrame({"c": [np.nan] * 40})

    stacked = pd.concat([X_train, X_test])
    assert find_drop_columns(stacked, MISSING, ID_RATIO)["high_missing"] == ["c"]  # guard

    drops = find_drop_columns(X_train, MISSING, ID_RATIO)
    assert drops["high_missing"] == []


def test_imputer_median_comes_from_train():
    X_train = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, np.nan]})
    X_test = pd.DataFrame({"x": [100.0, 200.0, 300.0, 400.0]})
    full_median = pd.concat([X_train, X_test])["x"].median()

    pre, _ = build_preprocessor(X_train)
    pre.fit(X_train)
    stat = pre.named_transformers_["num"].named_steps["imputer"].statistics_[0]

    assert stat == X_train["x"].median() == 3.0
    assert stat != full_median  # guard: the two medians really differ