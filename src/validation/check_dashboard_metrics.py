

import pandas as pd
import sqlite3

# Load CSV and explicitly treat Invoice as text
df = pd.read_csv(
    "data/processed/clean_sales.csv",
    dtype={"Invoice": str},
    low_memory=False
)

# Connect to the existing SQLite database
conn = sqlite3.connect("data/business_analytics.db")

# Compare order counts
csv_orders = df["Invoice"].nunique()

sql_result = pd.read_sql_query(
    'SELECT COUNT(DISTINCT Invoice) AS total_orders FROM sales',
    conn
)

sql_orders = sql_result.loc[0, "total_orders"]

print("CSV UNIQUE ORDERS:", csv_orders)
print("SQL UNIQUE ORDERS:", sql_orders)
print("DIFFERENCE:", csv_orders - sql_orders)

# Compare revenue
sql_revenue = pd.read_sql_query(
    "SELECT SUM(Revenue) AS total_revenue FROM sales",
    conn
).loc[0, "total_revenue"]

print("\nCSV REVENUE:", round(df["Revenue"].sum(), 2))
print("SQL REVENUE:", round(sql_revenue, 2))

conn.close()
