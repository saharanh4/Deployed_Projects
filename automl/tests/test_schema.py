import pandas as pd
import pytest

from automl.config import Config, load_config
from automl.data import split_data

BASE = {"path": "data.csv", "target": "y", "task": "regression"}


def write_yaml(tmp_path, **overrides):
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    p = cfg_dir / "c.yaml"
    body = {k: v for k, v in {**BASE, **overrides}.items() if v is not None}
    p.write_text("\n".join(f"{k}: {v}" for k, v in body.items()))
    return p


def test_unknown_key_rejected(tmp_path):
    p = write_yaml(tmp_path, bogus=1)  # all required keys present
    with pytest.raises(ValueError, match="Unknown config keys"):
        load_config(p)


def test_missing_key_rejected(tmp_path):
    p = write_yaml(tmp_path, target=None)  # no unknown keys
    with pytest.raises(ValueError, match="Missing required config keys"):
        load_config(p)


def test_bad_task_rejected():
    with pytest.raises(ValueError, match="task must be one of"):
        Config(path="x.csv", target="y", task="clustering")


@pytest.mark.parametrize("bad", [0, 1, -0.2, 1.5])
def test_bad_test_size_rejected(bad):
    with pytest.raises(ValueError, match="test_size must be in"):
        Config(path="x.csv", target="y", task="regression", test_size=bad)


def test_split_rejects_rare_class():
    df = pd.DataFrame({
        "x": range(202),
        "label": ["a"] * 100 + ["b"] * 100 + ["c"] * 2,
    })
    config = Config(path="x.csv", target="label", task="classification", n_splits=5)
    with pytest.raises(ValueError, match="train samples"):
        split_data(df, config)