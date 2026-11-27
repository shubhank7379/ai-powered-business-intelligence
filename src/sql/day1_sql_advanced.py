

import pandas as pd
from sqlalchemy import create_engine

# Connect to SQLite database
engine = create_engine(
    "sqlite:///data/business_analytics.db"
)

# QUERY 6: Top 10 physical products
query6 = """
SELECT
    StockCode,
    Description,
    ROUND(SUM(Revenue), 2) AS total_revenue
FROM sales
WHERE Description NOT IN (
    'Manual',
    'DOTCOM POSTAGE',
    'POSTAGE'
)
GROUP BY StockCode, Description
ORDER BY total_revenue DESC
LIMIT 10;
"""

# QUERY 7: Number of repeat customers
query7 = """
SELECT
    COUNT(*) AS repeat_customers
FROM (
    SELECT
        "Customer ID",
        COUNT(DISTINCT Invoice) AS order_count
    FROM sales
    WHERE "Customer ID" IS NOT NULL
    GROUP BY "Customer ID"
    HAVING COUNT(DISTINCT Invoice) > 1
);
"""

# QUERY 8: Monthly revenue growth
query8 = """
WITH monthly_sales AS (
    SELECT
        YearMonth,
        SUM(Revenue) AS revenue
    FROM sales
    GROUP BY YearMonth
)

SELECT
    YearMonth,
    ROUND(revenue, 2) AS revenue,

    ROUND(
        LAG(revenue) OVER (ORDER BY YearMonth),
        2
    ) AS previous_month_revenue,

    ROUND(
        (
            revenue - LAG(revenue) OVER (ORDER BY YearMonth)
        ) * 100.0 /
        NULLIF(LAG(revenue) OVER (ORDER BY YearMonth), 0),
        2
    ) AS growth_percentage

FROM monthly_sales
ORDER BY YearMonth;
"""

# Execute queries
queries = {
    "QUERY 6: TOP 10 PHYSICAL PRODUCTS": query6,
    "QUERY 7: REPEAT CUSTOMERS": query7,
    "QUERY 8: MONTHLY REVENUE GROWTH": query8
}

for title, query in queries.items():

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    result = pd.read_sql(query, engine)

    print(result.to_string(index=False))
