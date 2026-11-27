

import pandas as pd

from app.analytics import (
    calculate_country_performance,
    calculate_segment_country_revenue,
    calculate_repeat_customer_rate
)


# Load cleaned sales data
sales = pd.read_csv(
    "data/processed/clean_sales.csv",
    dtype={"Invoice": str},
    parse_dates=["InvoiceDate"]
)

# Load customer segmentation data
segments = pd.read_csv(
    "data/processed/customer_segments.csv",
    index_col="Customer ID"
)


# 1. Country performance
country_performance = calculate_country_performance(sales)

print("\n===== COUNTRY PERFORMANCE =====\n")
print(country_performance.head(10).round(2).to_string(index=False))


# 2. Customer segment revenue by country
segment_country = calculate_segment_country_revenue(
    sales,
    segments
)

print("\n===== CUSTOMER SEGMENT REVENUE BY COUNTRY =====\n")
print(segment_country.head(15).round(2).to_string(index=False))


# 3. Repeat customer rate by country
repeat_rate = calculate_repeat_customer_rate(sales)

print("\n===== REPEAT CUSTOMER RATE BY COUNTRY =====\n")
print(repeat_rate.head(10).round(2).to_string(index=False))
