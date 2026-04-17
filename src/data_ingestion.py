import logging
import os

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from feature_selection import build_training_frame, validate_raw_data
from ingest import ensure_dataset, load_external_signals, load_raw_data

log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)
logger = logging.getLogger("data_ingestion")
logger.setLevel("DEBUG")
console_handler = logging.StreamHandler()
console_handler.setLevel("DEBUG")
log_file_path = os.path.join(log_dir, "data_ingestion.log")
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel("DEBUG")
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)
if not logger.handlers:
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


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


def preprocess_data(df: pd.DataFrame, target_variable: str) -> pd.DataFrame:
    try:
        data_model = df.copy()
        numeric_columns = data_model.select_dtypes(include=["number"]).columns
        data_model[numeric_columns] = data_model[numeric_columns].fillna(data_model[numeric_columns].median())
        logger.debug("Missing numeric values have been imputed with median values")
        if target_variable not in data_model.columns:
            raise KeyError(target_variable)
        return data_model
    except KeyError as error:
        logger.error("Missing column in the dataframe: %s", error)
        raise
    except Exception as error:
        logger.error("Unexpected error during preprocessing: %s", error)
        raise


def save_data(train_data: pd.DataFrame, test_data: pd.DataFrame, data_path: str) -> None:
    try:
        raw_data_path = os.path.join(data_path, "raw")
        os.makedirs(raw_data_path, exist_ok=True)
        train_data.to_csv(os.path.join(raw_data_path, "train.csv"), index=False)
        test_data.to_csv(os.path.join(raw_data_path, "test.csv"), index=False)
        logger.debug("Train and test data saved to %s", raw_data_path)
    except Exception as error:
        logger.error("Unexpected error occurred while saving the data: %s", error)
        raise


def drop_incomplete_last_months(df: pd.DataFrame) -> pd.DataFrame:
    if "month_start" not in df.columns or "is_complete_month" not in df.columns:
        return df
    month_flags = df.groupby("month_start", as_index=False)["is_complete_month"].max().sort_values("month_start")
    if month_flags.empty:
        return df
    if int(month_flags.iloc[-1]["is_complete_month"]) == 0:
        last_month = month_flags.iloc[-1]["month_start"]
        logger.debug("Dropping incomplete last month from modeling frame: %s", last_month)
        return df[df["month_start"] != last_month].copy()
    return df


def split_data(
    df: pd.DataFrame,
    split_strategy: str,
    test_size: float,
    time_holdout_months: int,
    drop_incomplete_last_month: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if drop_incomplete_last_month:
        df = drop_incomplete_last_months(df)

    if split_strategy == "time_based":
        if "month_start" not in df.columns:
            raise KeyError("month_start")
        ordered_months = sorted(df["month_start"].dropna().unique())
        if len(ordered_months) <= time_holdout_months:
            raise ValueError("Not enough months available for time-based validation.")
        holdout_months = ordered_months[-time_holdout_months:]
        train_data = df[~df["month_start"].isin(holdout_months)].copy()
        test_data = df[df["month_start"].isin(holdout_months)].copy()
        logger.debug("Time-based split completed with holdout months: %s", holdout_months)
        return train_data, test_data

    train_data, test_data = train_test_split(df, test_size=test_size, random_state=42)
    logger.debug("Random split completed with test_size=%s", test_size)
    return train_data, test_data


def main():
    try:
        params = load_params(params_path="params.yaml")
        data_params = params["data_ingestion"]
        dataset_params = params["dataset"]
        training_params = params.get("training", {})
        test_size = data_params["test_size"]
        split_strategy = data_params.get("split_strategy", "random")
        time_holdout_months = data_params.get("time_holdout_months", 2)
        target_variable = data_params["target_variable"]
        drop_incomplete_last_month = data_params.get("drop_incomplete_last_month", False)
        raw_paths = ensure_dataset(
            {
                "paths": {"raw_dir": "data/raw"},
                "dataset_version": dataset_params["dataset_version"],
                "dataset": {
                    "source": dataset_params["source"],
                    "kaggle_dataset": "amirkhanh/synthetic-retail-dataset-1-2m-transactions",
                    "source_extract_dir": dataset_params.get("source_extract_dir", "kaggle-synthetic-retail"),
                    "product_limit": dataset_params.get("product_limit", 150),
                },
                "training": {"min_history_months": training_params.get("min_history_months", 6)},
            }
        )
        raw_data = load_raw_data(raw_paths)
        external_signals_path = dataset_params.get("external_signals_path")
        if external_signals_path:
            external_signals = load_external_signals(external_signals_path)
            if external_signals is not None:
                raw_data["external_signals"] = external_signals
        validate_raw_data(raw_data)
        frame = build_training_frame(raw_data)
        final_df = preprocess_data(frame, target_variable=target_variable)
        train_data, test_data = split_data(
            final_df,
            split_strategy=split_strategy,
            test_size=test_size,
            time_holdout_months=time_holdout_months,
            drop_incomplete_last_month=drop_incomplete_last_month,
        )
        save_data(train_data, test_data, data_path="./data")
    except Exception as error:
        logger.error("Failed to complete the data ingestion process: %s", error)
        print(f"Error: {error}")


if __name__ == "__main__":
    main()