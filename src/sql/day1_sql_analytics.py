

import pandas as pd
from sqlalchemy import create_engine

engine = create_engine(
    "sqlite:///data/business_analytics.db"
)

# 1. Total revenue
query1 = """
SELECT SUM(Revenue) AS total_revenue
FROM sales;
"""

# 2. Total orders
query2 = """
SELECT COUNT(DISTINCT Invoice) AS total_orders
FROM sales;
"""

# 3. Top 10 products by revenue
query3 = """
SELECT
    StockCode,
    Description,
    SUM(Revenue) AS total_revenue
FROM sales
GROUP BY StockCode, Description
ORDER BY total_revenue DESC
LIMIT 10;
"""

# 4. Country-wise revenue
query4 = """
SELECT
    Country,
    ROUND(SUM(Revenue), 2) AS total_revenue
FROM sales
GROUP BY Country
ORDER BY total_revenue DESC
LIMIT 10;
"""

# 5. Monthly revenue
query5 = """
SELECT
    YearMonth,
    ROUND(SUM(Revenue), 2) AS monthly_revenue
FROM sales
GROUP BY YearMonth
ORDER BY YearMonth;
"""

# Execute queries
queries = [
    query1,
    query2,
    query3,
    query4,
    query5
]

for i, query in enumerate(queries, start=1):

    print(f"\n========== QUERY {i} ==========")

    result = pd.read_sql(query, engine)

    print(result.to_string(index=False))
