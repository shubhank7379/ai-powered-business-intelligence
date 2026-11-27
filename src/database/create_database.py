

import pandas as pd
from sqlalchemy import create_engine

# Step 1: Load cleaned sales data
df = pd.read_csv("data/processed/clean_sales.csv")

print("Dataset loaded:", df.shape)

# Step 2: Create SQLite database
engine = create_engine(
    "sqlite:///data/business_analytics.db"
)

# Step 3: Store data in database
df.to_sql(
    "sales",
    con=engine,
    if_exists="replace",
    index=False,
    chunksize=10000
)

print("Database created successfully!")

# Step 4: Verify database records
result = pd.read_sql(
    "SELECT COUNT(*) AS total_records FROM sales",
    engine
)

print(result)

# Step 5: Preview database records
preview = pd.read_sql(
    "SELECT * FROM sales LIMIT 5",
    engine
)

print(preview)
