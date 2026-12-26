# AI-Driven Demand Forecasting & Inventory Optimizer

An end-to-end cloud analytics and business strategy pipeline that predicts 28-day retail demand using **Prophet**, stores raw and processed datasets in **Amazon S3**, and translates forecasts into actionable inventory reorder recommendations and executive memos via **Streamlit**.

## Business Problem
Retailers lose significant margin from two opposite failures: **stockouts** (lost revenue during demand spikes) and **overstocking** (cash tied up in slow-moving inventory). This tool bridges predictive analytics and supply chain decision-making by converting daily unit forecasts into exact 7-day reorder quantities and revenue-at-risk estimates.

## Architecture

    Kaggle Retail CSV (73,100 rows)
            │
            ▼
      [ Amazon S3 (raw/) ]
            │
            ▼
      Python + Prophet Forecasting (src/forecast.py)
      • 28-day holdout validation vs. moving-average baseline
      • 28-day future forecast with 80% confidence intervals
            │
            ▼
      Inventory Strategy Engine (src/insights.py)
      • Days of Supply & Stockout Classification
      • 7-Day Safety-Stock Reorder Quantities & Revenue Protected
      • Executive Action Memo (Amazon Bedrock / Rule-Based Fallback)
            │
            ▼
      [ Amazon S3 (processed/) ] ──► Interactive Streamlit Dashboard (app.py)

## Key Results
* **Forecasting Accuracy:** Beat the 28-day moving-average baseline on **4 out of 5 product categories**, reducing MAPE by **5.5 percentage points on Clothing** (35.47% to 29.97%) and **5.1 percentage points on Toys** (24.11% to 18.99%).
* **Business Impact:** Identified **3 urgent stockout risks** (Clothing, Groceries, Furniture under 2.0 days of supply) and recommended **99,375 reorder units** protecting an estimated **$5.34M** in 7-day retail revenue.
* **Cloud Cost Efficiency:** Serverless S3 storage + free-tier Streamlit hosting runs for **< $1/month**.

## Tech Stack
* **Cloud:** AWS S3, AWS IAM, Boto3, Amazon Bedrock (optional GenAI memo layer)
* **Data Science & ML:** Python, Pandas, Prophet, Scikit-learn
* **Visualization:** Streamlit, Plotly

## How to Run Locally

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt prophet scikit-learn
    python src/s3_utils.py
    python src/forecast.py
    python src/insights.py
    streamlit run app.py
