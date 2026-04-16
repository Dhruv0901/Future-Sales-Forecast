from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import pickle
import tempfile
from typing import Any

import mlflow
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

try:
    from xgboost import XGBRegressor
except ModuleNotFoundError:  # pragma: no cover
    XGBRegressor = None


logger = logging.getLogger(__name__)


@dataclass
class CandidateModel:
    name: str
    model: Any
    feature_columns: list[str]
    run_id: str | None = None
    model_uri: str | None = None


def train_candidates(prepared_data: dict[str, object], params: dict) -> tuple[list[CandidateModel], pd.DataFrame]:
    training_frame = prepared_data["training_frame"]
    feature_columns = prepared_data["selected_features"]
    validation_months = int(params["training"]["validation_months"])

    months = sorted(training_frame["month_start"].unique())
    valid_months = months[-validation_months:]
    train_frame = training_frame[~training_frame["month_start"].isin(valid_months)].copy()
    validation_frame = training_frame[training_frame["month_start"].isin(valid_months)].copy()

    x_train = train_frame[feature_columns]
    y_train = train_frame["monthly_sales"]

    baseline = GradientBoostingRegressor(random_state=int(params["seed"]))
    baseline.fit(x_train, y_train)
    candidates = [CandidateModel(name="gradient_boosting_baseline", model=baseline, feature_columns=feature_columns.copy())]

    if XGBRegressor is not None:
        xgb_params = params["training"]["xgboost"]
        xgb = XGBRegressor(
            n_estimators=int(xgb_params["n_estimators"]),
            max_depth=int(xgb_params["max_depth"]),
            learning_rate=float(xgb_params["learning_rate"]),
            subsample=float(xgb_params["subsample"]),
            colsample_bytree=float(xgb_params["colsample_bytree"]),
            random_state=int(params["seed"]),
            objective="reg:squarederror",
        )
        xgb.fit(x_train, y_train)
        candidates.append(CandidateModel(name="xgboost", model=xgb, feature_columns=feature_columns.copy()))

    logger.info(
        "trained candidates | train_rows=%s validation_rows=%s features=%s models=%s",
        len(train_frame),
        len(validation_frame),
        feature_columns,
        [candidate.name for candidate in candidates],
    )
    return candidates, validation_frame


def predict_next_month(prepared_data: dict[str, object], champion: CandidateModel) -> pd.DataFrame:
    future_frame = prepared_data["future_frame"].copy()
    future_frame["predicted_demand"] = champion.model.predict(future_frame[champion.feature_columns])
    logger.info("predicted next month demand | rows=%s model=%s", len(future_frame), champion.name)
    return future_frame


def log_champion_to_mlflow(champion: CandidateModel, evaluation: dict, params: dict, training_frame: pd.DataFrame) -> CandidateModel:
    temp_root = Path(".mlflow_tmp")
    temp_root.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(temp_root.resolve())
    os.environ["TEMP"] = str(temp_root.resolve())
    tempfile.tempdir = str(temp_root.resolve())

    mlflow.set_tracking_uri(params["tracking_uri"])
    mlflow.set_experiment(params["project_name"])
    with mlflow.start_run(run_name=champion.name) as run:
        mlflow.log_params(
            {
                "dataset_version": params["dataset_version"],
                "timezone": params["timezone"],
                "validation_months": int(params["training"]["validation_months"]),
                "training_rows": len(training_frame),
                "selected_features": ",".join(champion.feature_columns),
            }
        )
        mlflow.set_tags(
            {
                "environment": "local",
                "dataset_version": params["dataset_version"],
                "approval_status": "draft",
                "source_data": params["dataset"]["source"],
            }
        )
        mlflow.log_metrics(evaluation[champion.name])

        model_dir = Path(".mlflow_tmp") / "artifacts"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / f"{champion.name}.pkl"
        with model_path.open("wb") as handle:
            pickle.dump(champion.model, handle)
        mlflow.log_artifact(str(model_path), artifact_path="model")
        champion.run_id = run.info.run_id
        champion.model_uri = f"runs:/{run.info.run_id}/model/{model_path.name}"
    logger.info("logged champion to mlflow | model=%s run_id=%s", champion.name, champion.run_id)
    return champion
