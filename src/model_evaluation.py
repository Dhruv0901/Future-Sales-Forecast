from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.model_training import CandidateModel, log_champion_to_mlflow

logger = logging.getLogger(__name__)


def evaluate_predictions(validation_frame: pd.DataFrame, candidates: list[CandidateModel]) -> dict[str, dict[str, float]]:
    evaluation: dict[str, dict[str, float]] = {}
    y_true = validation_frame["monthly_sales"]

    for candidate in candidates:
        preds = candidate.model.predict(validation_frame[candidate.feature_columns])
        signed_recommendations = preds - validation_frame["inventory_units"]
        evaluation[candidate.name] = {
            "rmse": float(np.sqrt(mean_squared_error(y_true, preds))),
            "mae": float(mean_absolute_error(y_true, preds)),
            "negative_recommendations": float((signed_recommendations < 0).sum()),
            "overbuy_risk": float((signed_recommendations < -20).mean()),
            "stockout_risk": float((signed_recommendations > 0).mean()),
        }
    logger.info("evaluated candidates: %s", evaluation)
    return evaluation


def choose_champion(candidates: list[CandidateModel], evaluation: dict[str, dict[str, float]]) -> CandidateModel:
    champion = sorted(candidates, key=lambda candidate: evaluation[candidate.name]["rmse"])[0]
    logger.info("selected champion model: %s", champion.name)
    return champion


def create_forecast_frame(scored_frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    ratio = float(params["business_rules"]["safety_stock_ratio"])
    minimum = int(params["business_rules"]["minimum_safety_stock"])
    forecast = scored_frame.copy()
    forecast["safety_stock"] = forecast["predicted_demand"].apply(lambda value: max(minimum, math.ceil(value * ratio)))
    forecast["amount_to_be_bought"] = forecast["predicted_demand"] + forecast["safety_stock"] - forecast["inventory_units"]
    if params["business_rules"].get("round_to_int", True):
        forecast["amount_to_be_bought"] = forecast["amount_to_be_bought"].round().astype(int)
    return forecast.loc[:, ["product_name", "amount_to_be_bought"]]


def create_audit_frame(scored_frame: pd.DataFrame, forecast_frame: pd.DataFrame, evaluation: dict, champion: CandidateModel) -> pd.DataFrame:
    audit = scored_frame.copy()
    audit["amount_to_be_bought"] = forecast_frame["amount_to_be_bought"]
    audit["champion_model"] = champion.name
    audit["champion_rmse"] = evaluation[champion.name]["rmse"]
    return audit


def write_outputs(
    params: dict,
    raw_data: dict[str, pd.DataFrame],
    training_frame: pd.DataFrame,
    forecast_frame: pd.DataFrame,
    audit_frame: pd.DataFrame,
    evaluation: dict[str, dict[str, float]],
    champion: CandidateModel,
) -> None:
    ensure_directories(params["paths"].values())
    run_id = build_run_id()
    logger = build_logger(Path(params["paths"]["logs_dir"]) / f"{run_id}.log")

    forecast_path = Path(params["paths"]["output_csv_dir"]) / next_month_filename(params["timezone"])
    audit_path = Path(params["paths"]["output_audit_dir"]) / f"{run_id}-audit.csv"
    manifest_path = Path(params["paths"]["output_manifest_dir"]) / f"{run_id}.json"

    forecast_frame.to_csv(forecast_path, index=False)
    audit_frame.to_csv(audit_path, index=False)

    champion = log_champion_to_mlflow(champion, evaluation, params, training_frame)

    manifest = {
        "run_id": run_id,
        "target_month_start": target_month_start(params["timezone"]).isoformat(),
        "data_source": params["dataset"]["source"],
        "dataset_version": params["dataset_version"],
        "forecast_csv": str(forecast_path),
        "audit_csv": str(audit_path),
        "forecast_hash": file_sha256(forecast_path),
        "model_name": champion.name,
        "model_uri": champion.model_uri,
        "mlflow_run_id": champion.run_id,
        "evaluation": evaluation[champion.name],
        "row_counts": {
            "products": len(raw_data["products"]),
            "sales": len(raw_data["sales"]),
            "training": len(training_frame),
            "forecast": len(forecast_frame),
        },
    }
    write_json(manifest_path, manifest)
    logger.info(
        "write_outputs succeeded | run_id=%s dataset_version=%s forecast_path=%s audit_path=%s manifest_path=%s",
        run_id,
        params["dataset_version"],
        forecast_path,
        audit_path,
        manifest_path,
    )


def ensure_directories(paths) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def write_json(path: str | Path, payload: dict) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)


def build_run_id() -> str:
    return datetime.now(timezone.utc).strftime("fsf-%Y%m%d-%H%M%S")


def build_logger(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"future_sales_forecast.{path.stem}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        return logger

    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return logger


def now_in_timezone(timezone_name: str) -> datetime:
    return datetime.now(ZoneInfo(timezone_name))


def target_month_start(timezone_name: str):
    now = now_in_timezone(timezone_name)
    year = now.year + (1 if now.month == 12 else 0)
    month = 1 if now.month == 12 else now.month + 1
    return datetime(year=year, month=month, day=1, tzinfo=now.tzinfo).date()


def next_month_filename(timezone_name: str) -> str:
    return f"forecast-{target_month_start(timezone_name).strftime('%B').lower()}.csv"
