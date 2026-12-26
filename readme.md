# Gold Price Prediction

A time-series regression pipeline that forecasts the **next-day price of gold** using historical multi-asset market indicators (**Gold**, **Crude Oil (`USO`)**, **S&P 500 (`SPX`)**, **Silver (`SLV`)**, and **`EUR/USD`**). Built with **Scikit-learn**, **XGBoost**, and **CatBoost**, this project emphasizes **leak-free chronological validation** and compares gradient-boosted models against a naive persistence baseline.

---

## Project Overview

* **Problem Type:** Supervised Time-Series Regression (next-day Gold price forecasting)
* **Data Sources (Automatic Priority Order):**
  1. Local CSV (`gold_price_data.csv` or Kaggle's `gld_price_data.csv`)
  2. Live historical market data via **`yfinance`** (`GC=F`, `USO`, `^GSPC`, `SLV`, `EURUSD=X` from 2015–present)
  3. Built-in synthetic fallback dataset (if offline or CSV is missing)
* **Models Benchmarked:**
  * **Persistence Baseline** (predicts tomorrow's price = today's price)
  * **XGBoost** (`XGBRegressor`)
  * **CatBoost** (`CatBoostRegressor`, optional if installed)
* **Evaluation Metrics:**
  * **RMSE** (Root Mean Squared Error)
  * **MAE** (Mean Absolute Error)
  * **MAPE (%)** (Mean Absolute Percentage Error)
  * **$R^2$ Score**
  * **Directional Accuracy (%)** (did the model correctly predict up vs. down?)

---

## Methodology & Leakage Prevention

Time-series models easily suffer from look-ahead bias if handled like tabular data. This pipeline prevents data leakage by design:

* **Feature Engineering:** Computes daily percentage returns, lagged prices and returns (`1, 2, 3, 5, 10` days), and rolling mean/volatility windows (`5, 20, 60` days).
* **Shift Before Rolling:** Rolling statistics are computed strictly on **shifted returns (`shift(1)`)** so today's target never leaks into today's features.
* **Chronological Splitting:** Uses an **80/20 chronological train/test split** (`shuffle=False`) and **`TimeSeriesSplit(n_splits=5)`** for cross-validation—never random shuffling.

---

## Project Structure

```text
gold-price-prediction/
├── .gitignore
├── README.md
├── requirements.txt
├── gold_price_prediction.py
├── gold_price_data.csv            # Optional local dataset (ignored by Git)
├── gold_price_best_model.joblib   # Generated best model artifact (ignored by Git)
└── gold_price_forecast.png        # Generated Actual vs. Predicted plot (ignored by Git)
```

---

## Setup & Installation (VS Code)

1. **Open the project folder** (`gold-price-prediction`) in VS Code and open the integrated terminal (`Ctrl + ~`).

2. **Create and activate a virtual environment (`.venv`):**

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   # On Linux/macOS: source .venv/bin/activate
   ```

   *(If PowerShell blocks activation, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once first.)*

3. **Select the `.venv` interpreter in VS Code:**

   * Press `Ctrl + Shift + P` and select **`Python: Select Interpreter`**.
   * Choose **`.venv\Scripts\python.exe`** so Pylance resolves all imports cleanly.

4. **Install dependencies:**

   ```powershell
   pip install -r requirements.txt
   ```

   *(Optional: run `pip freeze > requirements.txt` after installation to lock exact versions.)*

---

## Usage

Run the full time-series training, evaluation, and plotting pipeline with `(.venv)` active:

```powershell
python gold_price_prediction.py
```

The script will:

1. Load market data (local CSV → `yfinance` → synthetic fallback).
2. Engineer lag and rolling features for next-day forecasting.
3. Run 5-fold `TimeSeriesSplit` cross-validation and holdout test evaluation across **Persistence Baseline**, **XGBoost**, and **CatBoost**.
4. Print the benchmark table and save two artifacts:
   * `gold_price_best_model.joblib` (winning model, feature list, and model name)
   * `gold_price_forecast.png` (Actual vs. Predicted plot on the test set)

---

## Model Benchmark

Run `gold_price_prediction.py` and paste the printed results below:

| Model | CV RMSE | Test RMSE | MAE | MAPE (%) | $R^2$ | Dir Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence Baseline | N/A | *paste score* | *paste score* | *paste score* | *paste score* | *paste score* |
| XGBoost | *paste score* | *paste score* | *paste score* | *paste score* | *paste score* | *paste score* |
| CatBoost | *paste score* | *paste score* | *paste score* | *paste score* | *paste score* | *paste score* |