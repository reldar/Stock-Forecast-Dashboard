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
