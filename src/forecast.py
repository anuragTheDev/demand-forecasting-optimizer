import logging
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from s3_utils import read_csv_from_s3, upload_csv_to_s3

# Keep Prophet/Stan logs quiet so terminal output stays clean
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

FORECAST_HORIZON = 28


def run_forecasting_pipeline():
    print("1. Reading raw data from AWS S3...")
    df = read_csv_from_s3("raw/retail_store_inventory.csv")
    df["Date"] = pd.to_datetime(df["Date"])

    # Aggregate daily total units sold per product category
    daily = (
        df.groupby(["Category", "Date"], as_index=False)["Units Sold"]
        .sum()
        .sort_values(["Category", "Date"])
    )

    categories = sorted(daily["Category"].unique())
    print(f"2. Found {len(categories)} categories: {categories}")

    all_forecasts = []
    metrics_rows = []

    for cat in categories:
        print(f"   -> Training & validating Prophet for: {cat}...")
        cat_df = (
            daily[daily["Category"] == cat]
            .rename(columns={"Date": "ds", "Units Sold": "y"})[["ds", "y"]]
            .reset_index(drop=True)
        )

        # --- Train / Test Split (Hold out last 28 days) ---
        train = cat_df.iloc[:-FORECAST_HORIZON]
        test = cat_df.iloc[-FORECAST_HORIZON:]

        # Baseline: simple 28-day rolling mean from end of training set
        baseline_pred = np.full(len(test), train["y"].tail(FORECAST_HORIZON).mean())
        baseline_mape = mean_absolute_percentage_error(test["y"], baseline_pred) * 100
        baseline_mae = mean_absolute_error(test["y"], baseline_pred)

        # Prophet validation model
        m_val = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
        )
        m_val.fit(train)
        future_val = m_val.make_future_dataframe(periods=FORECAST_HORIZON)
        pred_val = m_val.predict(future_val).tail(FORECAST_HORIZON)["yhat"].values

        prophet_mape = mean_absolute_percentage_error(test["y"], pred_val) * 100
        prophet_mae = mean_absolute_error(test["y"], pred_val)

        metrics_rows.append(
            {
                "Category": cat,
                "Baseline_MAPE_Pct": round(baseline_mape, 2),
                "Prophet_MAPE_Pct": round(prophet_mape, 2),
                "Baseline_MAE": round(baseline_mae, 1),
                "Prophet_MAE": round(prophet_mae, 1),
            }
        )

        # --- Full Model: Forecast next 28 days beyond latest data ---
        m_full = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
        )
        m_full.fit(cat_df)
        future_full = m_full.make_future_dataframe(periods=FORECAST_HORIZON)
        fcst = m_full.predict(future_full)[["ds", "yhat", "yhat_lower", "yhat_upper"]]

        merged = fcst.merge(cat_df, on="ds", how="left").rename(columns={"y": "actual"})
        merged["Category"] = cat
        merged["is_future"] = merged["actual"].isna()
        all_forecasts.append(merged)

    forecasts_df = pd.concat(all_forecasts, ignore_index=True)
    metrics_df = pd.DataFrame(metrics_rows)

    # Save locally and upload to S3 processed/ folder
    forecasts_df.to_csv("data/forecasts.csv", index=False)
    metrics_df.to_csv("data/model_metrics.csv", index=False)

    print("\n3. Uploading processed outputs to AWS S3...")
    upload_csv_to_s3("data/forecasts.csv", "processed/forecasts.csv")
    upload_csv_to_s3("data/model_metrics.csv", "processed/model_metrics.csv")

    print("\n--- Model Validation Summary (Last 28 Days Holdout) ---")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    run_forecasting_pipeline()
