from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)
TRAINING_FRAME_FILENAME = "training_frame.csv"
FUTURE_FRAME_FILENAME = "future_frame.csv"
FEATURE_SELECTION_FILENAME = "feature_selection.json"
TARGET_COLUMN = "monthly_sales"

REQUIRED_SCHEMAS = {
    "products": {"product_id", "product_name", "category", "base_price", "seasonality_strength", "trend_strength"},
    "sales": {"date", "product_id", "quantity", "unit_price"},
    "inventory": {"product_id", "month_start", "inventory_units"},
    "promotions": {"product_id", "month_start", "promo_intensity", "supplier_delay_flag"},
}


def validate_raw_data(raw_data: dict[str, pd.DataFrame]) -> None:
    for name, required_columns in REQUIRED_SCHEMAS.items():
        frame = raw_data[name]
        missing = required_columns.difference(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")
        if frame.empty:
            raise ValueError(f"{name} is empty")
        if frame[list(required_columns)].isnull().any().any():
            raise ValueError(f"{name} contains nulls in required fields")

    logger.info("validated raw data tables: %s", {name: len(frame) for name, frame in raw_data.items()})


def prepare_model_data(raw_data: dict[str, pd.DataFrame], params: dict) -> dict[str, object]:
    prepared_dir = Path(params["paths"]["prepared_dir"])
    prepared_dir.mkdir(parents=True, exist_ok=True)
    paths = prepared_data_paths(prepared_dir)

    training_frame = build_training_frame(raw_data, params)
    future_frame = build_next_month_frame(training_frame)
    selected_features = select_features_by_correlation(training_frame, params)
    write_prepared_data(paths, training_frame, future_frame, selected_features)

    logger.info(
        "prepared model data | training_rows=%s future_rows=%s feature_count=%s selected_features=%s",
        len(training_frame),
        len(future_frame),
        len(selected_features),
        selected_features,
    )
    return {
        "training_frame": training_frame,
        "future_frame": future_frame,
        "selected_features": selected_features,
        **paths,
    }


def load_prepared_data(params: dict) -> dict[str, object]:
    paths = prepared_data_paths(Path(params["paths"]["prepared_dir"]))
    metadata = json.loads(paths["metadata_path"].read_text(encoding="utf-8"))
    prepared_data = {
        "training_frame": pd.read_csv(paths["training_path"], parse_dates=["month_start"]),
        "future_frame": pd.read_csv(paths["future_path"], parse_dates=["month_start"]),
        "selected_features": metadata["selected_features"],
        **paths,
    }
    logger.info(
        "loaded prepared data | training_rows=%s future_rows=%s feature_count=%s",
        len(prepared_data["training_frame"]),
        len(prepared_data["future_frame"]),
        len(prepared_data["selected_features"]),
    )
    return prepared_data


def build_training_frame(raw_data: dict[str, pd.DataFrame], params: dict) -> pd.DataFrame:
    monthly_sales = (
        raw_data["sales"]
        .assign(month_start=raw_data["sales"]["date"].dt.to_period("M").dt.to_timestamp())
        .groupby(["product_id", "month_start"], as_index=False)
        .agg(monthly_sales=("quantity", "sum"), average_price=("unit_price", "mean"))
    )

    frame = (
        monthly_sales.merge(raw_data["products"], on="product_id", how="left")
        .merge(raw_data["inventory"], on=["product_id", "month_start"], how="left")
        .merge(raw_data["promotions"], on=["product_id", "month_start"], how="left")
        .sort_values(["product_id", "month_start"])
        .reset_index(drop=True)
    )

    frame = add_temporal_features(frame)
    frame = frame[frame["history_rank"] >= int(params["training"]["min_history_months"])].copy()
    frame = frame.dropna(subset=["lag_1", "lag_2", "lag_3", "rolling_mean_3"]).reset_index(drop=True)
    logger.info(
        "built training frame | rows=%s columns=%s products=%s month_range=%s..%s",
        len(frame),
        len(frame.columns),
        frame["product_id"].nunique(),
        frame["month_start"].min().date(),
        frame["month_start"].max().date(),
    )
    return frame


def build_next_month_frame(training_frame: pd.DataFrame) -> pd.DataFrame:
    latest = (
        training_frame.sort_values(["product_id", "month_start"])
        .groupby("product_id", as_index=False)
        .tail(1)
        .copy()
    )
    latest["month_start"] = latest["month_start"] + pd.offsets.MonthBegin(1)
    latest["monthly_sales"] = latest["lag_1"]
    latest = add_temporal_features(latest)
    latest["promo_intensity"] = latest["promo_intensity"].fillna(0.0) * 0.8
    logger.info(
        "built next month frame | rows=%s forecast_month=%s",
        len(latest),
        latest["month_start"].iloc[0].date() if not latest.empty else None,
    )
    return latest.reset_index(drop=True)


def add_temporal_features(frame: pd.DataFrame) -> pd.DataFrame:
    enriched = frame.sort_values(["product_id", "month_start"]).copy()
    grouped = enriched.groupby("product_id", group_keys=False)["monthly_sales"]

    for lag in (1, 2, 3):
        enriched[f"lag_{lag}"] = grouped.shift(lag)

    lag_columns = ["lag_1", "lag_2", "lag_3"]
    enriched["rolling_mean_3"] = enriched[lag_columns].mean(axis=1)
    enriched["rolling_std_3"] = enriched[lag_columns].std(axis=1).fillna(0.0)
    enriched["month_number"] = enriched["month_start"].dt.month
    enriched["quarter"] = enriched["month_start"].dt.quarter
    enriched["inventory_units"] = enriched["inventory_units"].fillna(0)
    enriched["promo_intensity"] = enriched["promo_intensity"].fillna(0.0)
    enriched["supplier_delay_flag"] = enriched["supplier_delay_flag"].fillna(0).astype(int)
    enriched["stock_coverage_months"] = enriched["inventory_units"] / enriched["lag_1"].replace(0, np.nan)
    enriched["stock_coverage_months"] = enriched["stock_coverage_months"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    enriched["history_rank"] = enriched.groupby("product_id").cumcount() + 1
    return enriched


def select_features_by_correlation(training_frame: pd.DataFrame, params: dict) -> list[str]:
    feature_cfg = params["training"]["feature_selection"]
    threshold = float(feature_cfg["min_abs_correlation"])
    top_k = int(feature_cfg["max_features"])
    numeric_frame = training_frame.select_dtypes(include=["number"])
    candidate_columns = numeric_frame.columns.difference([TARGET_COLUMN, "history_rank"]).tolist()
    correlations = numeric_frame[candidate_columns + [TARGET_COLUMN]].corr(numeric_only=True)[TARGET_COLUMN].drop(TARGET_COLUMN)
    ranked = correlations.abs().sort_values(ascending=False)
    selected = ranked[ranked >= threshold].index.tolist() or ranked.head(top_k).index.tolist()
    selected = selected[:top_k]
    logger.info(
        "selected features by correlation | candidates=%s threshold=%s top_k=%s selected=%s",
        len(candidate_columns),
        threshold,
        top_k,
        {column: round(float(correlations[column]), 4) for column in selected},
    )
    return selected


def prepared_data_paths(prepared_dir: Path) -> dict[str, Path]:
    return {
        "training_path": prepared_dir / TRAINING_FRAME_FILENAME,
        "future_path": prepared_dir / FUTURE_FRAME_FILENAME,
        "metadata_path": prepared_dir / FEATURE_SELECTION_FILENAME,
    }


def write_prepared_data(
    paths: dict[str, Path],
    training_frame: pd.DataFrame,
    future_frame: pd.DataFrame,
    selected_features: list[str],
) -> None:
    training_frame.to_csv(paths["training_path"], index=False)
    future_frame.to_csv(paths["future_path"], index=False)
    paths["metadata_path"].write_text(
        json.dumps({"target_column": TARGET_COLUMN, "selected_features": selected_features}, indent=2),
        encoding="utf-8",
    )
