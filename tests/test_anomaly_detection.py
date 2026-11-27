
import pandas as pd

from app.analytics import detect_revenue_anomalies


sales = pd.read_csv(
    "data/processed/clean_sales.csv",
    parse_dates=["InvoiceDate"],
    low_memory=False
)

anomalies = detect_revenue_anomalies(sales)

print("\n===== MONTHLY REVENUE ANOMALY ANALYSIS =====\n")

print(anomalies.to_string(index=False))

print("\n===== FLAGGED MONTHS =====\n")

flagged = anomalies[
    anomalies["Anomaly"].isin(
        ["Positive Anomaly", "Negative Anomaly"]
    )
]

print(flagged.to_string(index=False))