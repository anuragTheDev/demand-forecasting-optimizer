import boto3
import pandas as pd
from s3_utils import read_csv_from_s3, upload_csv_to_s3

LEAD_TIME_DAYS = 7  # Target days of inventory coverage per reorder cycle


def build_inventory_recommendations():
    print("1. Reading raw inventory and processed forecasts from S3...")
    raw_df = read_csv_from_s3("raw/retail_store_inventory.csv")
    fcst_df = read_csv_from_s3("processed/forecasts.csv")
    metrics_df = read_csv_from_s3("processed/model_metrics.csv")

    raw_df["Date"] = pd.to_datetime(raw_df["Date"])
    fcst_df["ds"] = pd.to_datetime(fcst_df["ds"])

    # Get the most recent day's stock on hand & average unit price per category
    latest_date = raw_df["Date"].max()
    latest_stock = (
        raw_df[raw_df["Date"] == latest_date]
        .groupby("Category", as_index=False)
        .agg(
            Current_Stock=("Inventory Level", "sum"),
            Avg_Unit_Price=("Price", "mean"),
        )
    )

    # Filter to future 28-day predictions
    future_df = fcst_df[fcst_df["is_future"] == True].sort_values(["Category", "ds"])

    rows = []
    for _, stock_row in latest_stock.iterrows():
        cat = stock_row["Category"]
        current_stock = int(stock_row["Current_Stock"])
        avg_price = round(float(stock_row["Avg_Unit_Price"]), 2)

        cat_future = future_df[future_df["Category"] == cat]
        next_7d = cat_future.head(LEAD_TIME_DAYS)

        demand_7d = round(float(next_7d["yhat"].sum()))
        demand_7d_upper = round(float(next_7d["yhat_upper"].sum()))
        demand_28d = round(float(cat_future["yhat"].sum()))
        avg_daily_demand = demand_28d / 28.0

        days_of_supply = round(current_stock / avg_daily_demand, 1) if avg_daily_demand > 0 else 0.0

        # Inventory health classification
        if days_of_supply < 2.0:
            status = "Reorder Now"
        elif days_of_supply > 5.0:
            status = "Overstocked"
        else:
            status = "Healthy"

        # Suggested reorder quantity to safely cover the next 7-day cycle (using upper bound buffer)
        reorder_qty = max(0, int(demand_7d_upper - current_stock))
        revenue_protected = round(reorder_qty * avg_price, 2)

        rows.append(
            {
                "Category": cat,
                "Current_Stock": current_stock,
                "Avg_Daily_Demand": round(avg_daily_demand, 1),
                "Days_of_Supply": days_of_supply,
                "Forecast_7D_Demand": demand_7d,
                "Forecast_28D_Demand": demand_28d,
                "Status": status,
                "Recommended_7D_Reorder_Qty": reorder_qty,
                "Avg_Unit_Price": avg_price,
                "Est_Revenue_Protected": revenue_protected,
            }
        )

    rec_df = pd.DataFrame(rows).merge(
        metrics_df[["Category", "Prophet_MAPE_Pct"]], on="Category", how="left"
    )
    rec_df = rec_df.sort_values("Days_of_Supply").reset_index(drop=True)
    return rec_df, latest_date.strftime("%Y-%m-%d")


def generate_executive_memo(rec_df: pd.DataFrame, as_of_date: str) -> str:
    table_text = rec_df[
        [
            "Category",
            "Current_Stock",
            "Days_of_Supply",
            "Forecast_7D_Demand",
            "Status",
            "Recommended_7D_Reorder_Qty",
            "Est_Revenue_Protected",
        ]
    ].to_string(index=False)

    prompt = (
        f"You are a retail supply chain strategist. Based on this inventory snapshot "
        f"(as of {as_of_date}), write a crisp Executive Action Memo (under 150 words) "
        f"highlighting the top 3 reorder priorities, estimated revenue protected, and "
        f"2 concrete actions for store managers this week:\n\n{table_text}"
    )

    # Try Amazon Bedrock first; fall back cleanly if Bedrock permissions/access aren't set up yet
    try:
        bedrock = boto3.client("bedrock-runtime", region_name="ap-south-1")
        response = bedrock.converse(
            modelId="apac.amazon.nova-micro-v1:0",
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": 300, "temperature": 0.3},
        )
        print("   -> Generated Executive Memo using Amazon Bedrock!")
        return response["output"]["message"]["content"][0]["text"]
    except Exception:
        print("   -> Bedrock not enabled on this IAM user yet; using rule-based Executive Memo fallback.")
        top_3 = rec_df.head(3)
        total_rev = rec_df["Est_Revenue_Protected"].sum()
        total_units = rec_df["Recommended_7D_Reorder_Qty"].sum()

        lines = [
            f"WEEKLY INVENTORY STRATEGY MEMO (As of {as_of_date})",
            "",
            f"Overview: Across all {len(rec_df)} categories, ordering {total_units:,} units "
            f"for the upcoming 7-day cycle protects an estimated ${total_rev:,.0f} in retail revenue.",
            "",
            "Top 3 Immediate Priorities:",
        ]
        for _, r in top_3.iterrows():
            lines.append(
                f"- {r['Category']} ({r['Status']}): Only {r['Days_of_Supply']} days of supply left "
                f"({r['Current_Stock']:,} units on hand). Recommend ordering {r['Recommended_7D_Reorder_Qty']:,} "
                f"units (~${r['Est_Revenue_Protected']:,.0f} revenue protected)."
            )
        lines.extend(
            [
                "",
                "Recommended Manager Actions:",
                "1. Expedite purchase orders for categories below 2.0 days of supply to prevent weekend stockouts.",
                "2. Monitor high-volatility categories (Clothing & Toys) closely using upper-bound safety stock.",
            ]
        )
        return "\n".join(lines)


if __name__ == "__main__":
    rec_df, as_of_date = build_inventory_recommendations()
    memo = generate_executive_memo(rec_df, as_of_date)

    rec_df.to_csv("data/inventory_recommendations.csv", index=False)
    with open("data/executive_memo.txt", "w") as f:
        f.write(memo)

    print("\n2. Uploading strategy outputs to AWS S3...")
    upload_csv_to_s3("data/inventory_recommendations.csv", "processed/inventory_recommendations.csv")
    upload_csv_to_s3("data/executive_memo.txt", "processed/executive_memo.txt")

    print("\n--- Inventory Recommendations Table ---")
    print(rec_df[["Category", "Current_Stock", "Days_of_Supply", "Status", "Recommended_7D_Reorder_Qty", "Est_Revenue_Protected"]].to_string(index=False))
    print("\n--- Executive Memo ---")
    print(memo)
