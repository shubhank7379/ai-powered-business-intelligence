

import pandas as pd

# ==========================================
# STEP 1: LOAD ORIGINAL DATASET
# ==========================================

file_path = "data/raw/online_retail_II.xlsx"

excel = pd.ExcelFile(file_path)

df = pd.concat(
    [
        pd.read_excel(file_path, sheet_name=sheet)
        for sheet in excel.sheet_names
    ],
    ignore_index=True
)

print("Original dataset shape:", df.shape)


# ==========================================
# STEP 2: REMOVE EXACT DUPLICATES
# ==========================================

df = df.drop_duplicates().copy()

print("After removing duplicates:", df.shape)


# ==========================================
# STEP 3: CREATE REVENUE COLUMN
# ==========================================

df["Revenue"] = df["Quantity"] * df["Price"]


# ==========================================
# STEP 4: SEPARATE SALES AND EXCEPTIONS
# ==========================================

# Normal product sales:
# Positive quantity and positive price

is_not_cancelled = ~df["Invoice"].astype(str).str.startswith("C")

sales_df = df[
    (df["Quantity"] > 0) &
    (df["Price"] > 0) &
    is_not_cancelled
].copy()

# Operational exceptions:
# Negative quantities, zero prices or negative prices

exceptions_df = df[
    (df["Quantity"] <= 0) |
    (df["Price"] <= 0)
].copy()


# ==========================================
# STEP 5: CREATE CUSTOMER DATASET
# ==========================================

customer_df = sales_df[
    sales_df["Customer ID"].notna()
].copy()


# ==========================================
# STEP 6: CREATE DATE FEATURES
# ==========================================

for dataset in [sales_df, customer_df]:

    dataset["Year"] = dataset["InvoiceDate"].dt.year

    dataset["Month"] = dataset["InvoiceDate"].dt.month

    dataset["YearMonth"] = (
        dataset["InvoiceDate"].dt.to_period("M").astype(str)
    )

    dataset["Day"] = dataset["InvoiceDate"].dt.day

    dataset["DayOfWeek"] = (
        dataset["InvoiceDate"].dt.day_name()
    )


# ==========================================
# STEP 7: DISPLAY CLEANING RESULTS
# ==========================================

print("\n--- CLEANING SUMMARY ---")

print("Original records:", 1067371)

print("Cleaned records:", len(df))

print("Sales records:", len(sales_df))

print("Exception records:", len(exceptions_df))

print("Customer-level records:", len(customer_df))

print("Missing customer IDs in sales:",
      sales_df["Customer ID"].isna().sum())

print("Missing customer IDs in customer dataset:",
      customer_df["Customer ID"].isna().sum())


# ==========================================
# STEP 8: CALCULATE BASIC SALES METRICS
# ==========================================

total_revenue = sales_df["Revenue"].sum()

total_orders = sales_df["Invoice"].nunique()

total_customers = customer_df["Customer ID"].nunique()

average_order_value = total_revenue / total_orders

print("\n--- BASIC BUSINESS METRICS ---")

print("Total Revenue:", round(total_revenue, 2))

print("Total Orders:", total_orders)

print("Total Customers:", total_customers)

print("Average Order Value:", round(average_order_value, 2))


# ==========================================
# STEP 9: SAVE PROCESSED DATASETS
# ==========================================

sales_df.to_csv(
    "data/processed/clean_sales.csv",
    index=False
)

customer_df.to_csv(
    "data/processed/customer_transactions.csv",
    index=False
)

exceptions_df.to_csv(
    "data/processed/exceptions.csv",
    index=False
)

print("\nAll datasets saved successfully!")
