

import json
import pandas as pd

from app.analytics import build_analytics_context

sales = pd.read_csv(
    "data/processed/clean_sales.csv",
    dtype={"Invoice": str},
    parse_dates=["InvoiceDate"]
)

segments = pd.read_csv(
    "data/processed/customer_segments.csv",
    index_col="Customer ID"
)

analytics_context = build_analytics_context(
    sales, segments
)

print("\n===== REVENUE ANOMALIES IN ANALYTICS CONTEXT =====\n")

print(
    pd.DataFrame(
        analytics_context["revenue_anomalies"]
    ).to_string(index=False)
)

print("\n===== ANALYTICS CONTEXT FOR GEMINI =====\n")

print(
    json.dumps(
        analytics_context,
        indent=4
    )
)
