from pathlib import Path
import subprocess

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from automl.config import Config


def _root(config: Config) -> Path:
    return Path(config.out_dir).resolve().parent


def tracking_uri(config: Config) -> str:
    """Absolute SQLite URI for <project root>/mlflow.db, independent of the cwd."""
    return f"sqlite:///{_root(config) / 'mlflow.db'}"

def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent, capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"

import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from automl.config import Config


def _root(config: Config) -> Path:
    return Path(config.out_dir).resolve().parent


def tracking_uri(config: Config) -> str:
    """Absolute SQLite URI for <project root>/mlflow.db, independent of the cwd."""
    return f"sqlite:///{_root(config) / 'mlflow.db'}"


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent, capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def log_run(config: Config, metadata: dict, run_dir: Path, model) -> None:
    """Log one finished pipeline run to MLflow. Call after save_artifact."""
    mlflow.set_tracking_uri(tracking_uri(config))

    experiment = Path(config.path).stem
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(
            experiment, artifact_location=(_root(config) / "mlartifacts").as_uri()
        )
    mlflow.set_experiment(experiment)

    with mlflow.start_run(run_name=run_dir.name):
        mlflow.log_params(metadata["config"])
        mlflow.log_params({f"hp_{k}": v for k, v in metadata["best_params"].items()})
        mlflow.set_tags({
            "model": metadata["model"],
            "selected": metadata["selected"],
            "primary_metric": metadata["primary_metric"],
        })

        mlflow.log_metric("selection_cv_score", float(metadata["selection_cv_score"]))
        for metric, val in metadata["holdout_scores"].items():
            mlflow.log_metric(f"holdout_{metric}", float(val))
        for metric, val in metadata["baseline_holdout_scores"].items():
            mlflow.log_metric(f"baseline_holdout_{metric}", float(val))

        mlflow.log_artifact(str(run_dir / "metadata.json"))
        info = mlflow.sklearn.log_model(
            model, name="model", serialization_format="cloudpickle",
            registered_model_name=f"automl-{experiment}",
        )

    client = MlflowClient()
    for key, val in {
        "selection_cv_score": metadata["selection_cv_score"],
        "git_commit": _git_commit(),
        **{f"holdout_{k}": v for k, v in metadata["holdout_scores"].items()},
    }.items():
        client.set_model_version_tag(
            f"automl-{experiment}", info.registered_model_version, key, str(val)
        )

    client.set_registered_model_alias(
        f"automl-{experiment}", "candidate", info.registered_model_version
    )


def promote(config: Config, version: int) -> None:
    """Point the 'champion' alias at a registered version. Manual step."""
    mlflow.set_tracking_uri(tracking_uri(config))
    name = f"automl-{Path(config.path).stem}"
    MlflowClient().set_registered_model_alias(name, "champion", str(version))