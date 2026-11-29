import json

import joblib
import numpy as np
import pandas as pd
import pytest

from automl.config import Config
from automl.run import run_pipeline

CASES = [
    pytest.param(("clf_csv", "label", "classification"), id="classification"),
    pytest.param(("reg_csv", "price", "regression"), id="regression"),
]


@pytest.fixture(params=CASES)
def run(request, tmp_path):
    csv_fixture, target, task = request.param
    csv = request.getfixturevalue(csv_fixture)
    config = Config(
        path=str(csv), target=target, task=task,
        n_iter=1, n_splits=2, k=1, out_dir=str(tmp_path / "runs"),
    )
    return config, csv, run_pipeline(config)


def test_pipeline_outputs(run):
    config, _, result = run

    assert result.scoreboard.iloc[-1]["Model"] == "Baseline"
    assert not result.scoreboard.select_dtypes("number").isna().any().any()
    assert not result.holdout.isna().any().any()

    meta = json.loads((result.run_dir / "metadata.json").read_text())
    assert (result.run_dir / "model.joblib").is_file()
    if config.task == "classification":
        assert meta["class_names"] == ["no", "yes"]
    else:
        assert meta["class_names"] is None


def test_junk_column_ignored_at_serving(run):
    config, csv, result = run
    model = joblib.load(result.run_dir / "model.joblib")
    X = pd.read_csv(csv).drop(columns=config.target).head(20)

    np.testing.assert_array_equal(model.predict(X), model.predict(X.assign(junk=1)))