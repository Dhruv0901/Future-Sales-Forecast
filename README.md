# Future Sales Forecast

An end-to-end retail demand forecasting project built on a synthetic Kaggle retail dataset with ~1.2M transactions.  
The goal of this project is to predict future product-level sales using historical demand, pricing, inventory, promotions, and calendar-aware time series features.

This project focuses on turning raw transactional retail data into a structured forecasting workflow that is reproducible, explainable, and suitable for experimentation with modern machine learning pipelines.

---

## Current Validation Metrics

The current best validation metrics are:

| Metric | Value |
|--------|-------|
| Val RMSE | **387.30** |
| Val R² | **0.9074** |
| Val MAE | **47.74** |
| Val MAPE | **0.0179** |

---


RMSE was really high but rest of the metrices were pretty ok implying there might be few outliners possibly because of seasonal spike in purchases.
In this project, that behaviour likely comes from:

- high-volume demand spikes
- rare promotion-driven sales jumps
- skewed product demand distribution
- a small number of difficult product-month combinations


### Strengths
- the model captures broad demand patterns very well
- time series features are contributing meaningful predictive power
- the forecasting setup is realistic enough to show business relevance
- the model clearly improves over weaker baselines

### Limitations affecting error behaviour
- the current pipeline aggregates rich transaction-level data into product-month rows
- some signal is lost during aggregation, especially store-level variation
- spike months are harder to forecast than normal-demand months

This means the current pipeline is already strong, but there is still room to reduce extreme misses.

---

## Trade-offs


### 1. Product-month aggregation vs richer granularity
The current setup forecasts at the **product-month** level.

#### Benefit:
- simpler pipeline
- faster experimentation
- smaller training set
- easier feature engineering

#### Cost:
- store-level demand patterns are lost
- local spikes and geographic variation are smoothed out
- extreme events become harder to explain

---

### 2. Global model vs segmented models
The current project uses a single forecasting model across products.

#### Benefit:
- easier to maintain
- learns shared behaviour across products
- simpler deployment path

#### Cost:
- high-volume and low-volume products behave differently
- one model may not fit all demand regimes equally well
- extreme rows can inflate RMSE

---

## Future Improvements

The next strongest directions for improvement are:

- given poor RMSE performance, the best course of action can be to train on different seasons to pin-point spikes
- training on a larger product set
- trying segmented models for high-volume vs low-volume products if different seasons aren't the right choice 

---
