
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

try:
    from catboost import CatBoostRegressor

    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

DATA_PATH = Path("gold_price_data.csv")
MODEL_PATH = Path("gold_price_best_model.joblib")
PLOT_PATH = Path("gold_price_forecast.png")


def load_market_data() -> pd.DataFrame:
    """Load local CSV if present, else fetch via yfinance, else build synthetic data."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
        return df.sort_values("Date").reset_index(drop=True)

    # Fallback check for common Kaggle filename
    kaggle_path = Path("gld_price_data.csv")
    if kaggle_path.exists():
        df = pd.read_csv(kaggle_path, parse_dates=["Date"])
        rename_map = {"GLD": "Gold", "EUR/USD": "EURUSD"}
        df = df.rename(columns=rename_map)
        return df.sort_values("Date").reset_index(drop=True)

    try:
        import yfinance as yf

        tickers = {
            "Gold": "GC=F",
            "USO": "USO",
            "SPX": "^GSPC",
            "SLV": "SLV",
            "EURUSD": "EURUSD=X",
        }
        raw = yf.download(
            list(tickers.values()),
            start="2015-01-01",
            auto_adjust=True,
            progress=False,
        )["Close"]
        df = raw.rename(columns={v: k for k, v in tickers.items()}).reset_index()
        df = df.rename(columns={"index": "Date"})
        df = df.sort_values("Date").ffill().dropna()
        return df.reset_index(drop=True)
    except Exception:
        print("Local CSV and yfinance unavailable — using synthetic fallback dataset.")
        rng = np.random.default_rng(42)
        n = 600
        dates = pd.date_range("2023-01-01", periods=n, freq="B")
        rets = rng.normal(0.0003, 0.01, size=(n, 5))
        prices = 100 * np.exp(np.cumsum(rets, axis=0))
        return pd.DataFrame(
            {
                "Date": dates,
                "Gold": prices[:, 0] * 18,
                "USO": prices[:, 1] * 0.7,
                "SPX": prices[:, 2] * 45,
                "SLV": prices[:, 3] * 0.25,
                "EURUSD": 1.08 * np.exp(np.cumsum(rng.normal(0, 0.004, size=n))),
            }
        )


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free lag and rolling features for next-day Gold forecasting."""
    out = df.copy()
    asset_cols = [c for c in ["Gold", "USO", "SPX", "SLV", "EURUSD"] if c in out.columns]

    for col in asset_cols:
        ret = out[col].pct_change()
        out[f"{col}_ret_1d"] = ret
        for lag in (1, 2, 3, 5, 10):
            out[f"{col}_lag_{lag}"] = out[col].shift(lag)
            out[f"{col}_ret_lag_{lag}"] = ret.shift(lag)
        shifted_ret = ret.shift(1)
        for win in (5, 20, 60):
            out[f"{col}_roll_mean_{win}"] = shifted_ret.rolling(win).mean()
            out[f"{col}_roll_std_{win}"] = shifted_ret.rolling(win).std()

    out["target_next_gold"] = out["Gold"].shift(-1)
    return out.dropna().reset_index(drop=True)


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray, gold_today: pd.Series) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    r2 = float(r2_score(y_true, y_pred))

    actual_dir = np.sign(y_true.values - gold_today.values)
    pred_dir = np.sign(y_pred - gold_today.values)
    dir_acc = float(np.mean(actual_dir == pred_dir) * 100)

    return {"RMSE": rmse, "MAE": mae, "MAPE": mape, "R2": r2, "DirAcc": dir_acc}


def make_models() -> dict:
    models = {
        "XGBoost": lambda: XGBRegressor(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        )
    }
    if HAS_CATBOOST:
        models["CatBoost"] = lambda: CatBoostRegressor(
            iterations=400,
            learning_rate=0.03,
            depth=5,
            random_seed=42,
            verbose=0,
        )
    return models


def save_forecast_plot(
    dates: pd.Series, y_true: pd.Series, y_pred: np.ndarray, model_name: str
) -> None:
    plt.figure(figsize=(11, 5))
    plt.plot(dates, y_true.values, label="Actual Next-Day Gold", linewidth=1.8)
    plt.plot(dates, y_pred, label=f"Predicted ({model_name})", linestyle="--", linewidth=1.6)
    plt.title(f"Gold Price Prediction — {model_name} (Test Set)")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close()


def main() -> None:
    raw_df = load_market_data()
    feat_df = build_features(raw_df)

    feature_cols = [c for c in feat_df.columns if c not in {"Date", "target_next_gold"}]
    X = feat_df[feature_cols]
    y = feat_df["target_next_gold"]
    dates = feat_df["Date"]
    gold_today = feat_df["Gold"]

    split_idx = int(len(feat_df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    dates_test = dates.iloc[split_idx:]
    gold_today_test = gold_today.iloc[split_idx:]

    print(
        f"{'Model':22s} | {'CV RMSE':8s} | {'Test RMSE':9s} | "
        f"{'MAE':8s} | {'MAPE %':7s} | {'R2':7s} | {'Dir Acc %':9s}"
    )
    print("-" * 86)

    # Naive persistence baseline: tomorrow's price = today's price
    baseline_metrics = evaluate_predictions(y_test, gold_today_test.values, gold_today_test)
    print(
        f"{'Persistence Baseline':22s} | {'N/A':8s} | {baseline_metrics['RMSE']:9.4f} | "
        f"{baseline_metrics['MAE']:8.4f} | {baseline_metrics['MAPE']:7.2f} | "
        f"{baseline_metrics['R2']:7.4f} | {baseline_metrics['DirAcc']:9.2f}"
    )

    tscv = TimeSeriesSplit(n_splits=5)
    best_name = None
    best_rmse = float("inf")
    best_model = None
    best_preds = None

    for name, builder in make_models().items():
        cv_rmses = []
        for tr_idx, va_idx in tscv.split(X_train):
            cv_model = builder()
            cv_model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            va_preds = cv_model.predict(X_train.iloc[va_idx])
            cv_rmses.append(np.sqrt(mean_squared_error(y_train.iloc[va_idx], va_preds)))

        final_model = builder()
        final_model.fit(X_train, y_train)
        test_preds = final_model.predict(X_test)
        metrics = evaluate_predictions(y_test, test_preds, gold_today_test)

        print(
            f"{name:22s} | {np.mean(cv_rmses):8.4f} | {metrics['RMSE']:9.4f} | "
            f"{metrics['MAE']:8.4f} | {metrics['MAPE']:7.2f} | "
            f"{metrics['R2']:7.4f} | {metrics['DirAcc']:9.2f}"
        )

        if metrics["RMSE"] < best_rmse:
            best_rmse = metrics["RMSE"]
            best_name = name
            best_model = final_model
            best_preds = test_preds

    print(f"\nBest ML Model on Test RMSE: {best_name} ({best_rmse:.4f})")

    joblib.dump({"model": best_model, "features": feature_cols, "name": best_name}, MODEL_PATH)
    save_forecast_plot(dates_test, y_test, best_preds, best_name)
    print(f"Saved model artifact to {MODEL_PATH.resolve()}")
    print(f"Saved forecast plot  to {PLOT_PATH.resolve()}")


if __name__ == "__main__":
    main()
