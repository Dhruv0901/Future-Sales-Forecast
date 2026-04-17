import logging
import os

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger("feature_selection")
logger.setLevel("DEBUG")
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)
console_handler = logging.StreamHandler()
console_handler.setLevel("DEBUG")
log_file_path = os.path.join(log_dir, "feature_selection.log")
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel("DEBUG")
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)
if not logger.handlers:
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

REQUIRED_SCHEMAS = {
    "products": {"product_id", "product_name", "category", "base_price", "seasonality_strength", "trend_strength"},
    "sales": {"date", "product_id", "quantity", "unit_price"},
    "inventory": {"product_id", "month_start", "inventory_units"},
    "promotions": {"product_id", "month_start", "promo_intensity", "supplier_delay_flag"},
}


def load_params(params_path: str) -> dict:
    try:
        with open(params_path, "r", encoding="utf-8") as file:
            params = yaml.safe_load(file)
        logger.debug("Parameters retrieved from %s", params_path)
        return params
    except FileNotFoundError:
        logger.error("File not found: %s", params_path)
        raise
    except yaml.YAMLError as error:
        logger.error("YAML error: %s", error)
        raise


def validate_raw_data(raw_data: dict[str, pd.DataFrame]) -> None:
    for name, required_columns in REQUIRED_SCHEMAS.items():
        frame = raw_data[name]
        missing = required_columns.difference(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")
        if frame.empty:
            raise ValueError(f"{name} is empty")
    logger.debug("Raw data validation completed")


def _build_monthly_transaction_features(sales: pd.DataFrame) -> pd.DataFrame:
    sales_frame = sales.copy()
    sales_frame["month_start"] = sales_frame["date"].dt.to_period("M").dt.to_timestamp()
    sales_frame["sales_value"] = sales_frame.get("sales_value", sales_frame["quantity"] * sales_frame["unit_price"])
    sales_frame["is_weekend"] = sales_frame["date"].dt.dayofweek.ge(5).astype(int)
    sales_frame["is_month_end_window"] = sales_frame["date"].dt.day.ge(25).astype(int)

    group_cols = ["product_id", "month_start"]
    monthly = (
        sales_frame.groupby(group_cols, as_index=False)
        .agg(
            monthly_sales=("quantity", "sum"),
            average_price=("unit_price", "mean"),
            sales_value=("sales_value", "sum"),
            active_days=("date", "nunique"),
            daily_qty_std=("quantity", "std"),
            daily_qty_max=("quantity", "max"),
            daily_qty_min=("quantity", "min"),
            price_std=("unit_price", "std"),
            price_min=("unit_price", "min"),
            price_max=("unit_price", "max"),
        )
        .sort_values(group_cols)
        .reset_index(drop=True)
    )

    weekend_units = (
        sales_frame[sales_frame["is_weekend"] == 1]
        .groupby(group_cols, as_index=False)["quantity"]
        .sum()
        .rename(columns={"quantity": "weekend_units"})
    )
    month_end_units = (
        sales_frame[sales_frame["is_month_end_window"] == 1]
        .groupby(group_cols, as_index=False)["quantity"]
        .sum()
        .rename(columns={"quantity": "month_end_units"})
    )
    monthly = monthly.merge(weekend_units, on=group_cols, how="left").merge(month_end_units, on=group_cols, how="left")

    if "store_id" in sales_frame.columns:
        store_monthly = sales_frame.groupby(group_cols + ["store_id"], as_index=False)["quantity"].sum().rename(columns={"quantity": "store_monthly_sales"})
        store_stats = (
            store_monthly.groupby(group_cols, as_index=False)
            .agg(
                active_store_count=("store_id", "nunique"),
                top_store_units=("store_monthly_sales", "max"),
                store_sales_std=("store_monthly_sales", "std"),
            )
        )
        monthly = monthly.merge(store_stats, on=group_cols, how="left")
    else:
        monthly["active_store_count"] = 1
        monthly["top_store_units"] = monthly["monthly_sales"]
        monthly["store_sales_std"] = 0.0

    if "promo_id" in sales_frame.columns:
        promo_events = (
            sales_frame[sales_frame["promo_id"].astype("string").fillna("").ne("")]
            .groupby(group_cols, as_index=False)
            .agg(promo_day_count=("date", "nunique"), promo_event_count=("promo_id", "nunique"))
        )
        monthly = monthly.merge(promo_events, on=group_cols, how="left")
    else:
        monthly["promo_day_count"] = 0.0
        monthly["promo_event_count"] = 0.0

    monthly["days_in_month"] = monthly["month_start"].dt.days_in_month
    monthly["avg_daily_units"] = monthly["monthly_sales"] / monthly["active_days"].replace(0, np.nan)
    monthly["avg_daily_sales_value"] = monthly["sales_value"] / monthly["active_days"].replace(0, np.nan)
    monthly["weekend_share"] = monthly["weekend_units"].fillna(0.0) / monthly["monthly_sales"].replace(0, np.nan)
    monthly["month_end_share"] = monthly["month_end_units"].fillna(0.0) / monthly["monthly_sales"].replace(0, np.nan)
    monthly["price_range"] = monthly["price_max"] - monthly["price_min"]
    monthly["price_cv"] = monthly["price_std"] / monthly["average_price"].replace(0, np.nan)
    monthly["active_day_ratio"] = monthly["active_days"] / monthly["days_in_month"].replace(0, np.nan)
    monthly["top_store_share"] = monthly["top_store_units"] / monthly["monthly_sales"].replace(0, np.nan)
    monthly["observed_days_in_month"] = monthly["active_days"]
    monthly["month_completeness_ratio"] = monthly["observed_days_in_month"] / monthly["days_in_month"].replace(0, np.nan)
    monthly["is_complete_month"] = (monthly["month_completeness_ratio"] >= 0.9).astype(int)

    numeric_columns = monthly.select_dtypes(include=["number"]).columns
    monthly[numeric_columns] = monthly[numeric_columns].replace([np.inf, -np.inf], np.nan)
    return monthly


def build_training_frame(raw_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    monthly_sales = _build_monthly_transaction_features(raw_data["sales"])

    frame = (
        monthly_sales.merge(raw_data["products"], on="product_id", how="left")
        .merge(raw_data["inventory"], on=["product_id", "month_start"], how="left")
        .merge(raw_data["promotions"], on=["product_id", "month_start"], how="left")
        .sort_values(["product_id", "month_start"])
        .reset_index(drop=True)
    )

    external_signals = raw_data.get("external_signals")
    if external_signals is not None and not external_signals.empty:
        join_keys = ["month_start"]
        if "product_id" in external_signals.columns:
            join_keys.insert(0, "product_id")
        external_feature_columns = [column for column in external_signals.columns if column not in join_keys]
        frame = frame.merge(external_signals, on=join_keys, how="left")
        for column in external_feature_columns:
            if pd.api.types.is_numeric_dtype(frame[column]):
                frame[column] = frame[column].fillna(0.0)

    grouped = frame.groupby("product_id", group_keys=False)["monthly_sales"]
    for lag in (1, 2, 3, 4, 5, 6):
        frame[f"lag_{lag}"] = grouped.shift(lag)

    lag_3_columns = ["lag_1", "lag_2", "lag_3"]
    lag_6_columns = ["lag_1", "lag_2", "lag_3", "lag_4", "lag_5", "lag_6"]
    frame["rolling_mean_3"] = frame[lag_3_columns].mean(axis=1)
    frame["rolling_std_3"] = frame[lag_3_columns].std(axis=1)
    frame["rolling_min_3"] = frame[lag_3_columns].min(axis=1)
    frame["rolling_max_3"] = frame[lag_3_columns].max(axis=1)
    frame["rolling_mean_6"] = frame[lag_6_columns].mean(axis=1)
    frame["rolling_std_6"] = frame[lag_6_columns].std(axis=1)
    frame["rolling_min_6"] = frame[lag_6_columns].min(axis=1)
    frame["rolling_max_6"] = frame[lag_6_columns].max(axis=1)
    frame["diff_1"] = frame["lag_1"] - frame["lag_2"]
    frame["diff_2"] = frame["lag_2"] - frame["lag_3"]
    frame["mom_ratio_1"] = frame["lag_1"] / frame["lag_2"].replace(0, np.nan)
    frame["mom_ratio_2"] = frame["lag_2"] / frame["lag_3"].replace(0, np.nan)
    frame["lag_1_share_of_6m"] = frame["lag_1"] / frame["rolling_mean_6"].replace(0, np.nan)
    frame["month_number"] = frame["month_start"].dt.month
    frame["quarter"] = frame["month_start"].dt.quarter
    frame["month_sin"] = np.sin(2 * np.pi * frame["month_number"] / 12)
    frame["month_cos"] = np.cos(2 * np.pi * frame["month_number"] / 12)
    frame["product_code"] = pd.factorize(frame["product_id"], sort=True)[0]
    frame["category_code"] = pd.factorize(frame["category"].fillna("General Merchandise"), sort=True)[0]
    frame["inventory_units"] = frame["inventory_units"].fillna(0.0)
    frame["promo_intensity"] = frame["promo_intensity"].fillna(0.0)
    frame["supplier_delay_flag"] = frame["supplier_delay_flag"].fillna(0).astype(int)
    frame["promo_day_count"] = frame["promo_day_count"].fillna(0.0)
    frame["promo_event_count"] = frame["promo_event_count"].fillna(0.0)
    frame["price_to_base_ratio"] = (frame["average_price"] / frame["base_price"].replace(0, np.nan)).fillna(1.0)
    frame["stock_coverage_months"] = frame["inventory_units"] / frame["lag_1"].replace(0, np.nan)
    frame["stock_coverage_rolling"] = frame["inventory_units"] / frame["rolling_mean_3"].replace(0, np.nan)
    frame["promo_x_lag1"] = frame["promo_intensity"] * frame["lag_1"]
    frame["promo_x_inventory"] = frame["promo_intensity"] * frame["inventory_units"]
    frame["price_x_trend"] = frame["price_to_base_ratio"] * frame["trend_strength"]
    frame["demand_to_value_ratio"] = frame["monthly_sales"] / frame["sales_value"].replace(0, np.nan)

    numeric_columns = frame.select_dtypes(include=["number"]).columns
    frame[numeric_columns] = frame[numeric_columns].replace([np.inf, -np.inf], np.nan)
    frame = frame.dropna(subset=["lag_1", "lag_2", "lag_3", "lag_4", "lag_5", "lag_6", "rolling_mean_6"]).reset_index(drop=True)
    logger.debug("Training frame prepared with shape %s", frame.shape)
    return frame


def data_selection(data_model_imputed: pd.DataFrame, target_variable: str, top_k: int, min_abs_corr: float, corr_method: str) -> list[str]:
    numeric_frame = data_model_imputed.select_dtypes(include=["number"])
    corr_series = numeric_frame.corr(method=corr_method)[target_variable].drop(labels=[target_variable]).dropna()
    corr_sorted = corr_series.reindex(corr_series.abs().sort_values(ascending=False).index)
    logger.debug("Correlation matrix has been calculated using %s", corr_method)
    selected_features = corr_sorted[corr_sorted.abs() >= min_abs_corr].index.tolist()
    if not selected_features:
        selected_features = corr_sorted.index.tolist()
    return selected_features[:top_k]


def save_data(train_data: pd.DataFrame, test_data: pd.DataFrame, data_path: str) -> None:
    try:
        processed_data_path = os.path.join(data_path, "processed")
        os.makedirs(processed_data_path, exist_ok=True)
        train_data.to_csv(os.path.join(processed_data_path, "train.csv"), index=False)
        test_data.to_csv(os.path.join(processed_data_path, "test.csv"), index=False)
        logger.debug("Train and test data saved to %s", processed_data_path)
    except Exception as error:
        logger.error("Unexpected error occurred while saving the data: %s", error)
        raise


def main():
    try:
        train_data = pd.read_csv("./data/raw/train.csv", parse_dates=["month_start"])
        test_data = pd.read_csv("./data/raw/test.csv", parse_dates=["month_start"])
        params = load_params(params_path="params.yaml")
        target_variable = params["data_ingestion"]["target_variable"]
        selected_features = data_selection(
            train_data,
            target_variable,
            params["feature_selection"]["TOP_K"],
            params["feature_selection"]["MIN_ABS_CORR"],
            params["feature_selection"]["CORR_METHOD"],
        )
        logger.info("Selected %s features from training data", len(selected_features))
        train_processed = train_data[selected_features].copy()
        test_processed = test_data[selected_features].copy()
        train_processed[target_variable] = train_data[target_variable]
        test_processed[target_variable] = test_data[target_variable]
        logger.debug("Target variable added back to the processed datasets")
        save_data(train_processed, test_processed, data_path="./data")
    except Exception as error:
        logger.error("Failed to complete the feature selection process: %s", error)
        print(f"Error: {error}")


if __name__ == "__main__":
    main()