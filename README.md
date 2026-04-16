# Future Sales Forecast

This repository keeps the workflow simple:

- `src/ingest.py` extracts and reshapes the Kaggle source data
- `src/feature_selection.py` preprocesses the data, selects useful numeric features with a correlation matrix, and saves prepared datasets under `data/interim/`
- `src/model_training.py` trains models from the saved prepared data
- `src/model_evaluation.py` evaluates predictions and writes outputs
- `run_pipeline.py` runs the flow in order

## Data flow

1. Raw Kaggle files are transformed into `data/raw/*.csv`
2. Prepared modeling data is written to `data/interim/training_frame.csv` and `data/interim/future_frame.csv`
3. Selected columns are saved to `data/interim/feature_selection.json`
4. Training and evaluation read the prepared data and produce forecast outputs

## Data source

The project targets the Kaggle dataset [Synthetic Retail Dataset - 1.2M Transactions](https://www.kaggle.com/datasets/amirkhanh/synthetic-retail-dataset-1-2m-transactions). Extract these files under `data/raw/kaggle-synthetic-retail/`:

- `store_master.csv`
- `sku_master.csv`
- `sales_transactions.csv`
- `inventory_snapshot.csv`
- `promotions.csv`

## Output contract

Each successful run writes `outputs/csv/forecast-<next_month>.csv` with exactly two columns:

1. `product_name`
2. `amount_to_be_bought`
