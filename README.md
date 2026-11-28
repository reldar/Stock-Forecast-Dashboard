# Stock & Crypto Forecast Dashboard

An interactive Python and Streamlit project exploring short-term financial time-series forecasting, model evaluation and forecast tracking.

## Public dashboard

- Explore 15-minute price trends for NVDA, GOOGL, MU, SPY, BTC, ETH, ZEREBRO, TRX and HYPE.
- Retrieve market data from Yahoo Finance and Kraken where supported.
- Visualize historical prices, forecast paths and news markers with Plotly.
- Compare Ridge regression forecasts against an unchanged-price baseline using chronological training and evaluation periods.
- Record forecasts in SQLite and compare them with observed prices after the forecast horizon.
- Explore whether TF-IDF features from news headlines improve forecasting compared with a price-only control model.
- Display prices in USD or IDR.

## Research results

In a separate research implementation, Ridge regression and Random Forest were benchmarked against an unchanged-price baseline using 59 days of historical 15-minute bars. The evaluation covered seven asset/horizon combinations: SPY and NVDA at 1 and 2 hours, and BTC at 1, 2 and 24 hours.

| Evaluation | Historical result |
| --- | --- |
| Baseline | Unchanged price at forecast time |
| Metric | Mean absolute error (MAE) |
| Largest reported improvement | 2.67% lower MAE for the one-hour SPY Random Forest forecast |
| BTC results | Neither model beat the baseline at the three tested horizons |

Relative MAE improvement is calculated as (baseline MAE − model MAE) / baseline MAE × 100%. These retrospective findings are preliminary. The historical window is limited, overlapping forecast targets reduce the effective sample size, and the best result across several comparisons requires independent confirmation.

## Current development

A separate research implementation is developing a PostgreSQL-based Bitcoin market-data collection pipeline with timestamp preservation, data-quality checks, repeatable processing and automated regression testing. Local validation is ongoing, and hosted collector verification and production release remain pending. The public dashboard uses SQLite for its forecast archive.

## Technologies

Python, pandas, scikit-learn, Plotly, Streamlit, SQLite, Yahoo Finance and Kraken.

## Run locally

Python 3.11 or newer is required.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For Streamlit Community Cloud, select this repository and set the entry point to `app.py`. The dashboard checks for newer bars while the browser session is active.

This project is intended for financial data analysis and forecasting research. Model error improvements do not establish profitable trading performance.
