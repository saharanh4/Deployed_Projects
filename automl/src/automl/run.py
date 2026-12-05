import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from automl.tracking import log_run

import pandas as pd

from automl.cleaning import clean_rows, find_drop_columns, apply_drop_columns
from automl.config import Config, load_config
from automl.data import load_data, split_data
from automl.preprocessing import build_preprocessor
from automl.models import build_model_pipelines, build_task_config 
from automl.train import benchmark_models, build_scoreboard, tune_top_k
from automl.evaluate import final_evaluation, build_metadata, save_artifact

logger = logging.getLogger(__name__)

@dataclass
class RunResult:
    run_dir: Path
    scoreboard: pd.DataFrame
    tuning: pd.DataFrame
    holdout: pd.DataFrame

def run_pipeline(config: Config) -> RunResult:
    df, report = clean_rows(load_data(config.path), config.target)
    logger.info("Cleaning: %s", report)

    X_tr, X_te, y_tr, y_te, class_names = split_data(df, config)

    drops = find_drop_columns(X_tr, config.missing_thresh, config.id_ratio)
    X_tr, X_te = apply_drop_columns(X_tr, drops), apply_drop_columns(X_te, drops)

    pre, info = build_preprocessor(X_tr)
    task_cfg = build_task_config(config, n_classes= len(class_names) if class_names else None)
    pipes = build_model_pipelines(task_cfg, pre)

    bench, _ = benchmark_models(task_cfg, pipes, X_tr, y_tr, config.n_jobs)
    scoreboard = build_scoreboard(task_cfg, bench)

    tuning, tuned_models, _ = tune_top_k(task_cfg, scoreboard, pipes, X_tr, y_tr, config)

    best_name, best_model, best_scores, base_scores, holdout = final_evaluation(
        task_cfg, tuning, tuned_models, pipes, X_tr, y_tr, X_te, y_te
    )

    data_info = {
        "class_names": class_names,
        "drops": drops,
        "numeric_cols": info["numeric_cols"],
        "categorical_cols": info["categorical_cols"],
        "unsupported_cols": info["unsupported_cols"],
        "features": X_tr.columns.tolist(),
    }
    metadata = build_metadata(
        config, task_cfg, best_name, best_scores, base_scores, tuning, data_info
    )
    run_dir = save_artifact(config, best_model, metadata)
    log_run(config, metadata, run_dir, best_model)
    return RunResult(run_dir, scoreboard, tuning, holdout)

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run the AutoML pipeline")
    parser.add_argument("--config", required=True, help="Path to a YAML config")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    result = run_pipeline(load_config(args.config))
    print(result.scoreboard.round(4).to_string())
    print(result.tuning.drop(columns="Best_params").round(4).to_string())
    print(result.holdout.round(4).to_string())
    print(result.run_dir)


if __name__ == "__main__":
    main()