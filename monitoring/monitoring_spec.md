# Monitoring Specification

## Scope (backtest, not live traffic)
This is a **demonstration of the monitoring pipeline**, not live production
monitoring — the application is not yet deployed, so there are no real
visitors. The "current" window stands in for incoming traffic in two ways:
the Evidently reports use the real Olist orders split by time (before vs.
after 2018-04-01) as a historical backtest, and the PSI drift check injects
a small simulated shift into a sample of the training data. Once the API is
live, real incoming orders would replace this window.

## Drift Detection
- **Method:** Population Stability Index (PSI) per feature
- **Threshold:** PSI > 0.25 triggers drift alert
- **Features monitored:** 182
- **Current drifted features:** 1

## Performance Monitoring
- **Metric:** Rolling 7-day WAPE
- **Threshold:** WAPE > 35.0% triggers retraining
- **Current status:** ⚠️ RETRAINING TRIGGERED

## Retraining Triggers
1. Any feature PSI > 0.25
2. Rolling 7-day WAPE > 35.0%
3. Manual trigger via pipeline script

## Top PSI Features
| Feature | PSI |
|---|---|
| n_product_views | 5.5803 |
| seller_item_count | 0.0985 |
| registration_channel_paid_ads | 0.0058 |
| operating_system_windows | 0.0055 |
| marital_status_married | 0.0053 |
| payment_type_credit_card | 0.0052 |
| operating_system_ios | 0.0051 |
| traffic_source_email | 0.0051 |
| is_logged_in | 0.0051 |
| customer_order_count | 0.0051 |
