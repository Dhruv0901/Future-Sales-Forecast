import json
import logging
import os
import pickle
import tempfile

import numpy as np
import pandas as pd
import mlflow
import yaml
from sklearn.metrics import mean_absolute_error as mae
from sklearn.metrics import mean_absolute_percentage_error as mape
from sklearn.metrics import r2_score as r2
from sklearn.metrics import root_mean_squared_error as rmse

log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)
logger = logging.getLogger("model_evaluation")
logger.setLevel("DEBUG")
console_handler = logging.StreamHandler()
console_handler.setLevel("DEBUG")
log_file_path = os.path.join(log_dir, "model_evaluation.log")
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel("DEBUG")
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)
if not logger.handlers:
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


def load_params(params_path: str) -> dict:
    """Load parameters from a YAML file."""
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


def load_model(file_path: str):
    """Load the trained model from a file."""
    try:
        with open(file_path, "rb") as file:
            model = pickle.load(file)
        logger.debug("Model loaded from %s", file_path)
        return model
    except FileNotFoundError:
        logger.error("File not found: %s", file_path)
        raise


def load_data(file_path: str) -> pd.DataFrame:
    """Load data from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        logger.debug("Data loaded from %s", file_path)
        return df
    except pd.errors.ParserError as error:
        logger.error("Failed to parse the CSV file: %s", error)
        raise


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Evaluate the model and return the evaluation metrics."""
    try:
        predictions = model.predict(X_test)
        metrics_dict = {
            "Val RMSE": float(rmse(y_test, predictions)),
            "Val R2": float(r2(y_test, predictions)),
            "Val MAE": float(mae(y_test, predictions)),
            "Val MAPE": float(mape(y_test, predictions)),
        }
        logger.debug("Model evaluation metrics calculated")
        return metrics_dict
    except Exception as error:
        logger.error("Error during model evaluation: %s", error)
        raise


def save_metrics(metrics: dict, file_path: str) -> None:
    """Save the evaluation metrics to a JSON file."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=4)
        logger.debug("Metrics saved to %s", file_path)
    except Exception as error:
        logger.error("Error occurred while saving the metrics: %s", error)
        raise


def log_experiment(model, metrics: dict, params: dict) -> None:
    temp_root = os.path.abspath(".mlflow_tmp")
    os.makedirs(temp_root, exist_ok=True)
    os.environ["TMP"] = temp_root
    os.environ["TEMP"] = temp_root
    tempfile.tempdir = temp_root

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name="xgboost") as run:
        mlflow.log_params(
            {
                "dataset_source": params["dataset"]["source"],
                "dataset_version": params["dataset"]["dataset_version"],
                **params["model_training"],
            }
        )
        mlflow.log_metrics(metrics)

        artifact_dir = os.path.join(temp_root, "artifacts")
        os.makedirs(artifact_dir, exist_ok=True)
        artifact_path = os.path.join(artifact_dir, "model.pkl")
        with open(artifact_path, "wb") as file:
            pickle.dump(model, file)
        mlflow.log_artifact(artifact_path, artifact_path="model")
        logger.debug("MLflow run completed with run_id=%s", run.info.run_id)


def main():
    try:
        params = load_params(params_path="params.yaml")
        model = load_model("./models/model.pkl")
        test_data = load_data("./data/processed/test.csv")
        X_test = test_data.iloc[:, :-1].values
        y_test = test_data.iloc[:, -1].values
        metrics = evaluate_model(model, X_test, y_test)
        log_experiment(model, metrics, params)
        save_metrics(metrics, "reports/metrics.json")
    except Exception as error:
        logger.error("Failed to complete the model evaluation process: %s", error)
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
