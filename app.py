import io
import boto3
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BUCKET_NAME = "anurag-demand-forecast-2026"

st.set_page_config(
    page_title="AI Demand Forecasting & Inventory Optimizer",
    page_icon="📦",
    layout="wide",
)


@st.cache_data(ttl=600)
def load_data():
    """Load processed outputs from AWS S3, with automatic local fallback."""
    source = "AWS S3"
    try:
        s3 = boto3.client("s3")

        def read_s3_csv(key):
            obj = s3.get_object(Bucket=BUCKET_NAME, Key=key)
            return pd.read_csv(io.BytesIO(obj["Body"].read()))

        forecasts = read_s3_csv("processed/forecasts.csv")
        metrics = read_s3_csv("processed/model_metrics.csv")
        recs = read_s3_csv("processed/inventory_recommendations.csv")
        memo = s3.get_object(
            Bucket=BUCKET_NAME, Key="processed/executive_memo.txt"
        )["Body"].read().decode("utf-8")
    except Exception:
        source = "Local Cache"
        forecasts = pd.read_csv("data/forecasts.csv")
        metrics = pd.read_csv("data/model_metrics.csv")
        recs = pd.read_csv("data/inventory_recommendations.csv")
        with open("data/executive_memo.txt", "r") as f:
            memo = f.read()

    forecasts["ds"] = pd.to_datetime(forecasts["ds"])
    return forecasts, metrics, recs, memo, source


forecasts_df, metrics_df, recs_df, memo_text, data_source = load_data()

# --- Header ---
st.title("📦 AI-Driven Demand Forecasting & Inventory Optimizer")
st.caption(
    f"End-to-End Cloud Analytics Pipeline: AWS S3 → Prophet Time-Series Forecasting → "
    f"Inventory Strategy Engine  |  Data Source: **{data_source}**"
)

# --- Top KPI Row ---
total_28d_demand = int(recs_df["Forecast_28D_Demand"].sum())
reorder_count = int((recs_df["Status"] == "Reorder Now").sum())
total_reorder_units = int(recs_df["Recommended_7D_Reorder_Qty"].sum())
total_rev_protected = float(recs_df["Est_Revenue_Protected"].sum())
avg_mape = float(metrics_df["Prophet_MAPE_Pct"].mean())

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("28-Day Forecasted Demand", f"{total_28d_demand:,} units")
k2.metric("Urgent Stockout Risks", f"{reorder_count} / {len(recs_df)} categories")
k3.metric("7-Day Reorder Needed", f"{total_reorder_units:,} units")
k4.metric("Est. Revenue Protected", f"${total_rev_protected / 1e6:.2f}M")
k5.metric("Avg Prophet MAPE", f"{avg_mape:.1f}%")

st.divider()

# --- Executive Strategy Memo ---
st.subheader("Weekly Executive Action Memo")
st.info(memo_text)

st.divider()

# --- Interactive Forecast Chart ---
st.subheader("Category Demand Forecast (Actuals vs. 28-Day Prophet Prediction)")

ctrl1, ctrl2 = st.columns([2, 1])
selected_cat = ctrl1.selectbox(
    "Select Product Category", sorted(forecasts_df["Category"].unique())
)
history_days = ctrl2.slider(
    "Historical Window (Days)", min_value=30, max_value=365, value=90, step=15
)

cat_fcst = forecasts_df[forecasts_df["Category"] == selected_cat].sort_values("ds")
last_actual_date = cat_fcst[cat_fcst["is_future"] == False]["ds"].max()
cutoff_date = last_actual_date - pd.Timedelta(days=history_days)
plot_df = cat_fcst[cat_fcst["ds"] >= cutoff_date]

cat_metric = metrics_df[metrics_df["Category"] == selected_cat].iloc[0]
mape_diff = round(cat_metric["Baseline_MAPE_Pct"] - cat_metric["Prophet_MAPE_Pct"], 2)

m1, m2, m3 = st.columns(3)
m1.metric("Prophet Validation MAPE", f"{cat_metric['Prophet_MAPE_Pct']:.2f}%")
m2.metric("Baseline (28D Avg) MAPE", f"{cat_metric['Baseline_MAPE_Pct']:.2f}%")
m3.metric(
    "Error Reduction vs. Baseline",
    f"{mape_diff:+.2f} pts",
    delta=f"{mape_diff:+.2f}% pts",
)

fig = go.Figure()

# Confidence interval band
fig.add_trace(
    go.Scatter(
        x=pd.concat([plot_df["ds"], plot_df["ds"][::-1]]),
        y=pd.concat([plot_df["yhat_upper"], plot_df["yhat_lower"][::-1]]),
        fill="toself",
        fillcolor="rgba(31, 119, 180, 0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        name="80% Confidence Interval",
    )
)

# Actual historical sales
actuals = plot_df[plot_df["is_future"] == False]
fig.add_trace(
    go.Scatter(
        x=actuals["ds"],
        y=actuals["actual"],
        mode="lines+markers",
        name="Actual Units Sold",
        line=dict(color="#1f77b4", width=2),
        marker=dict(size=4),
    )
)

# Prophet forecast line (future 28 days)
future_only = plot_df[plot_df["is_future"] == True]
fig.add_trace(
    go.Scatter(
        x=future_only["ds"],
        y=future_only["yhat"],
        mode="lines+markers",
        name="Prophet 28-Day Forecast",
        line=dict(color="#ff7f0e", width=3, dash="dash"),
        marker=dict(size=5),
    )
)

# Vertical divider between historical data and future forecast
split_str = last_actual_date.strftime("%Y-%m-%d")
fig.add_shape(
    type="line",
    x0=split_str,
    x1=split_str,
    y0=0,
    y1=1,
    yref="paper",
    line=dict(color="gray", width=1.5, dash="dot"),
)
fig.add_annotation(
    x=split_str,
    y=1.02,
    yref="paper",
    text="Forecast Start",
    showarrow=False,
    font=dict(color="gray", size=12),
)

fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Daily Units Sold",
    hovermode="x unified",
    height=430,
    margin=dict(l=20, r=20, t=30, b=20),
    legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# --- Action Table & Model Comparison ---
col_left, col_right = st.columns([3, 2])

with col_left:
    st.subheader("Inventory Reorder Action Table")

    display_recs = recs_df[
        [
            "Category",
            "Current_Stock",
            "Days_of_Supply",
            "Status",
            "Recommended_7D_Reorder_Qty",
            "Est_Revenue_Protected",
        ]
    ].rename(
        columns={
            "Current_Stock": "Stock on Hand",
            "Days_of_Supply": "Days of Supply",
            "Recommended_7D_Reorder_Qty": "7D Reorder Qty",
            "Est_Revenue_Protected": "Est. Revenue Protected ($)",
        }
    )

    def highlight_status(val):
        if val == "Reorder Now":
            return "background-color: #ffcccc; color: #900000; font-weight: bold;"
        if val == "Overstocked":
            return "background-color: #fff3cd; color: #856404; font-weight: bold;"
        return "background-color: #d4edda; color: #155724; font-weight: bold;"

    styled_df = display_recs.style.map(highlight_status, subset=["Status"]).format(
        {
            "Stock on Hand": "{:,}",
            "Days of Supply": "{:.1f}",
            "7D Reorder Qty": "{:,}",
            "Est. Revenue Protected ($)": "${:,.0f}",
        }
    )
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

with col_right:
    st.subheader("Model Accuracy: Prophet vs. Baseline")
    bar_fig = go.Figure()
    bar_fig.add_trace(
        go.Bar(
            name="28D Moving Avg Baseline",
            x=metrics_df["Category"],
            y=metrics_df["Baseline_MAPE_Pct"],
            marker_color="#adb5bd",
        )
    )
    bar_fig.add_trace(
        go.Bar(
            name="Prophet Model",
            x=metrics_df["Category"],
            y=metrics_df["Prophet_MAPE_Pct"],
            marker_color="#1f77b4",
        )
    )
    bar_fig.update_layout(
        barmode="group",
        yaxis_title="Validation MAPE % (Lower is Better)",
        height=320,
        margin=dict(l=20, r=20, t=20, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(bar_fig, use_container_width=True)
