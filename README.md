<div align="center">

# Future Sales Forecast

**Product-level monthly demand forecasting for a retail catalogue, built as a reproducible DVC pipeline with XGBoost and MLflow tracking**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-regressor-189AB4)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-pipeline-13ADC7?logo=dvc&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

</div>

This project turns raw retail transactions into a forecast of **how many units each product will sell next month**. It starts from the Kaggle *Synthetic Retail Dataset (1.2M transactions)*, keeps the 150 products with the longest and largest sales history, rolls daily sales up to **product-month rows**, engineers lag, rolling, price, promotion, inventory and calendar features, and trains an **XGBoost** regressor on a log-transformed target. Every step is a **DVC** stage driven by `params.yaml`, and each evaluation run is logged to **MLflow**.

<table>
<tr>
<td align="center"><b>150</b><br>products modelled</td>
<td align="center"><b>12</b><br>complete months, Dec 2010 to Nov 2011</td>
<td align="center"><b>48 of 66</b><br>features kept by Spearman ranking</td>
<td align="center"><b>0.907</b><br>validation R² on the last two months</td>
</tr>
</table>

---

## The data

Daily sales for the 150 selected products total about 1.2 million units. Demand is broadly flat through the first half of 2011 and then climbs into the Christmas trading period, with November the biggest month by a wide margin. December 2011 is only partly recorded, so the pipeline drops it automatically (`drop_incomplete_last_month`).

<p align="center">
  <img src="assets/monthly_demand.png" width="95%" alt="Monthly units sold across the 150 modelled products, December 2010 to December 2011, shaded by how each month is used">
</p>

Each product needs six months of history before its lag features exist, so the first six months act as warm-up. The split is **time-based**: the last two complete months (October and November 2011) are held out for validation and everything before them is used for training. This mirrors how the model would be used in practice, forecasting forward from what has already happened.

## Results

| Metric | Validation (Oct and Nov 2011) |
|:--|--:|
| RMSE | **387.30** |
| MAE | **47.74** |
| MAPE | **1.79%** |
| R² | **0.9074** |

Most product-months are predicted very closely, which is why MAE and MAPE are low. RMSE is much higher than MAE because squared error is dominated by a handful of very large misses.

<p align="center">
  <img src="assets/actual_vs_predicted.png" width="60%" alt="Actual vs predicted monthly units for the 300 validation product-months on log scales">
</p>

The figure above comes from re-running the pipeline on the committed data snapshot. Points sit on the diagonal until actual demand passes the largest month seen in training (6,497 units). Three November product-months sold between 7,600 and 12,000 units, and the model predicted about 5,000 for each. Tree ensembles cannot predict beyond the range of targets they were trained on, so these three rows account for almost all of the squared error: without them, RMSE on that run falls from 467 to 72.

### What this says

- The model captures the broad demand pattern across products well, and the time series features carry real predictive signal.
- The large RMSE is a **seasonal spike problem**, not a general accuracy problem. November demand for a few best sellers was higher than anything in the June to September training window.
- Training on a window that includes a previous peak season, or modelling high-volume products separately, are the most direct ways to close that gap.

## Features

Daily sales are aggregated to one row per product per month, then joined with product, inventory, promotion and optional external signal tables.

| Group | Examples |
|:--|:--|
| Lags and rolling windows | `lag_1` to `lag_6`, 3 and 6 month rolling mean, std, min and max, month-on-month differences and ratios |
| Within-month activity | active days, daily quantity std / max / min, weekend share, month-end share, top store share |
| Price | average price, price range and coefficient of variation, price relative to the product's base price |
| Promotion and inventory | promotion intensity, promotion x lag, inventory units, months of stock cover |
| Product profile | seasonality strength, trend strength, product and category codes |
| Calendar | month number, quarter, month sine and cosine |

Feature selection ranks every numeric column by its absolute Spearman correlation with `monthly_sales` on the training set and keeps the top 48.

## Pipeline

```mermaid
flowchart LR
    K[(Kaggle extract<br/>sales, SKUs, stores<br/>inventory, promotions)] --> A[ingest.py<br/>clean tables<br/>top 150 products]
    A --> B[data_ingestion<br/>product-month frame<br/>time-based split]
    X[(external_signals.csv)] -.-> B
    B --> C[feature_selection<br/>Spearman ranking<br/>top 48 features]
    C --> D[model_training<br/>scaled, log1p target<br/>XGBRegressor]
    D --> E[model_evaluation<br/>RMSE, MAE, MAPE, R²]
    E --> F[[reports/metrics.json]]
    E --> M[[MLflow run<br/>params, metrics, model]]
```

| Stage | Script | Output |
|:--|:--|:--|
| Data ingestion | `src/data_ingestion.py` (uses `src/ingest.py`) | `data/raw/train.csv`, `data/raw/test.csv` |
| Feature selection | `src/feature_selection.py` | `data/processed/` |
| Model training | `src/model_training.py` | `models/model.pkl` |
| Model evaluation | `src/model_evaluation.py` | `reports/metrics.json`, MLflow run |

<details>
<summary><b>Pipeline parameters</b> (<code>params.yaml</code>)</summary>

```yaml
data_ingestion:
  split_strategy: "time_based"
  time_holdout_months: 2
  target_variable: "monthly_sales"
  drop_incomplete_last_month: true

feature_selection:
  TOP_K: 48
  MIN_ABS_CORR: 0.0
  CORR_METHOD: "spearman"

model_training:
  model_n_estimators: 1500
  model_max_depth: 4
  model_learning_rate: 0.03
  model_subsample: 1.0
  model_colsample_bytree: 1.0
  model_min_child_weight: 1
  random_state: 42

dataset:
  product_limit: 150

training:
  min_history_months: 6
```
</details>

## Repository structure

```
Future-Sales-Forecast/
├── src/
│   ├── ingest.py               # load and clean the Kaggle tables, select products
│   ├── data_ingestion.py       # build the product-month frame and split it
│   ├── feature_selection.py    # feature engineering and Spearman ranking
│   ├── model_training.py       # XGBoost pipeline with log1p target
│   └── model_evaluation.py     # metrics and MLflow logging
├── assets/                     # figures used in this README
├── dvc.yaml  dvc.lock          # pipeline definition and lock file
├── params.yaml                 # pipeline parameters
├── Dockerfile
└── requirements.txt
```

## Running it

The data is not stored in the repository. Download the [Kaggle dataset](https://www.kaggle.com/datasets/amirkhanh/synthetic-retail-dataset-1-2m-transactions) and extract `sales_transactions.csv`, `sku_master.csv`, `store_master.csv`, `inventory_snapshot.csv` and `promotions.csv` into `data/raw/kaggle-synthetic-retail/`.

```bash
git clone https://github.com/Dhruv0901/Future-Sales-Forecast.git
cd Future-Sales-Forecast
pip install -r requirements.txt

# optional external signals; a header-only file means "none"
echo "month_start,product_id,holiday_flag,major_event_flag,marketing_index,consumer_index,competitor_pressure" > data/raw/external_signals.csv

dvc repro            # run the full pipeline
dvc metrics show     # view evaluation metrics
mlflow ui            # browse logged runs
```

## Trade-offs

**Product-month aggregation vs richer granularity.** Forecasting at product-month level keeps the pipeline simple, fast and easy to engineer features for, but store-level patterns and short local spikes are smoothed away, which makes extreme months harder to explain.

**One global model vs segmented models.** A single model is easier to maintain and learns behaviour shared across products, but high-volume and low-volume products behave differently and a few extreme rows can dominate RMSE.

## Limitations and next steps

- The training window covers only June to September 2011, so the model has never seen a peak season. Training across a full prior year, or on seasonal segments, should reduce the November misses.
- Several selected features (such as within-month activity, top store units and sales value) are computed from the same month that is being predicted. That information would not be available when forecasting a future month, so the validation scores are best read as an upper bound. Restricting features to values known at the start of the month would give a stricter estimate.
- Separate models for high-volume and low-volume products, and a larger product set, are the next experiments.
