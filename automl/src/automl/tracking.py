from pathlib import Path

from automl.config import Config


def tracking_uri(config: Config) -> str:
    """Absolute file URI for <project root>/mlruns, independent of the cwd."""
    return (Path(config.out_dir).resolve().parent / "mlruns").as_uri()