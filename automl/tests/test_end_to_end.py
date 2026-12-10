import json

import joblib
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from automl.tracking import tracking_uri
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

def test_run_logged_to_mlflow(run):
    config, csv, result = run
    client = MlflowClient(tracking_uri=tracking_uri(config))

    exp = client.get_experiment_by_name(csv.stem)
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1

    r = runs[0]
    best = result.tuning.loc[0, "Model"]
    assert r.info.status == "FINISHED"
    assert r.data.tags["model"] == best
    for metric, val in result.holdout.loc[best].items():
        assert r.data.metrics[f"holdout_{metric}"] == pytest.approx(val)

    artifacts = {a.path for a in client.list_artifacts(r.info.run_id)}
    assert "metadata.json" in artifacts