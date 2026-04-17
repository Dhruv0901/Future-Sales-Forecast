import logging
import os
import pickle

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)
logger = logging.getLogger("model_training")
logger.setLevel("DEBUG")
console_handler = logging.StreamHandler()
console_handler.setLevel("DEBUG")
log_file_path = os.path.join(log_dir, "model_training.log")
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


def load_data(file_path: str) -> pd.DataFrame:
    """Load data from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        logger.debug("Data loaded from %s with shape %s", file_path, df.shape)
        return df
    except pd.errors.ParserError as error:
        logger.error("Failed to parse the CSV file: %s", error)
        raise
    except FileNotFoundError as error:
        logger.error("File not found: %s", error)
        raise


def train_model(X_train: np.ndarray, y_train: np.ndarray, params: dict):
    """Train the forecasting model."""
    try:
        if X_train.shape[0] != y_train.shape[0]:
            raise ValueError("The number of samples in X_train and y_train must be the same.")
        logger.debug("Initializing scaled log-target XGBoost pipeline with parameters: %s", params)
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    TransformedTargetRegressor(
                        regressor=XGBRegressor(
                            n_estimators=params.get("model_n_estimators", 100),
                            max_depth=params.get("model_max_depth", 6),
                            learning_rate=params.get("model_learning_rate", 0.1),
                            subsample=params.get("model_subsample", 1.0),
                            colsample_bytree=params.get("model_colsample_bytree", 1.0),
                            min_child_weight=params.get("model_min_child_weight", 1),
                            random_state=params.get("random_state", 42),
                            n_jobs=params.get("n_jobs", 1),
                            objective="reg:squarederror",
                        ),
                        func=np.log1p,
                        inverse_func=np.expm1,
                    ),
                ),
            ]
        )
        logger.debug("Model training started with %d samples", X_train.shape[0])
        model.fit(X_train, y_train)
        logger.debug("Model training completed")
        return model
    except Exception as error:
        logger.error("Error during model training: %s", error)
        raise


def save_model(model, file_path: str) -> None:
    """Save the trained model to a file."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as file:
            pickle.dump(model, file)
        logger.debug("Model saved to %s", file_path)
    except Exception as error:
        logger.error("Error occurred while saving the model: %s", error)
        raise


def main():
    try:
        params = load_params(params_path="params.yaml")["model_training"]
        train_data = load_data("./data/processed/train.csv")
        X_train = train_data.iloc[:, :-1].values
        y_train = train_data.iloc[:, -1].values
        model = train_model(X_train, y_train, params)
        model_save_path = "models/model.pkl"
        save_model(model, model_save_path)
    except Exception as error:
        logger.error("Failed to complete the model building process: %s", error)
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
