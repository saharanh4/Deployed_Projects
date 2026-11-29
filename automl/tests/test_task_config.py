import pytest

from automl.config import Config
from automl.models import build_task_config


def make(task):
    return Config(path="x.csv", target="y", task=task)


@pytest.mark.parametrize("n, expected", [(2, "roc_auc"), (3, "roc_auc_ovr"), (5, "roc_auc_ovr")])
def test_roc_auc_scorer_by_class_count(n, expected):
    cfg = build_task_config(make("classification"), n_classes=n)
    assert cfg["metrics"]["ROC_AUC"] == expected


def test_regression_needs_no_n_classes():
    cfg = build_task_config(make("regression"))
    assert cfg["primary_metric"] == "RMSE"


@pytest.mark.parametrize("n", [None, 1])
def test_classification_requires_n_classes(n):
    with pytest.raises(ValueError, match="n_classes"):
        build_task_config(make("classification"), n_classes=n)