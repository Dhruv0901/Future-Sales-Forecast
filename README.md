# Future Sales Forecast

This project analyses future retail sales demand with a focus on identifying patterns, key product indicators, and other factors influencing inventory planning. The goal is to provide insights into how sales, promotions, pricing, and inventory variables impact future demand.

## Project Structure

### Data Files

1. `data/raw/*.csv`
Contains product, sales, inventory, and promotion data used for forecasting future sales demand.

---

### Pipeline

1. `src/data_ingestion.py`
Loads the retail dataset, validates it, builds the modeling frame, and creates train/test splits.

2. `src/feature_selection.py`
Selects the most relevant numeric features using correlation-based filtering.

3. `src/model_training.py`
Trains the forecasting model and saves it under `models/model.pkl`.

4. `src/model_evaluation.py`
Evaluates the saved model, writes `reports/metrics.json`, and tracks the run with MLflow.

5. `data/raw/external_signals.csv`
Optional monthly external signal file. Add columns keyed by `month_start` and optionally `product_id` to extend the forecasting frame with richer history or outside signal.

---

## Tools and Technologies

- Python: For data processing and model training.
- Pandas: Data cleaning and manipulation.
- Scikit-learn: Data splitting and evaluation metrics.
- XGBoost: Regression model training.
- MLflow: Experiment tracking.
- DVC: Pipeline stage orchestration.

---

## Usage

### Prerequisites

1. Python 3.x installed on your system.
2. Required Python libraries:
   - `pandas`
   - `scikit-learn`
   - `xgboost`
   - `mlflow`
   - `pyyaml`

Install dependencies using:

```bash
pip install -r requirements.txt
```
