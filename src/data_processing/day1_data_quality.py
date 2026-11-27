
import pandas as pd

# Load both Excel sheets
file_path = "data/raw/online_retail_II.xlsx"

excel = pd.ExcelFile(file_path)

df = pd.concat(
    [pd.read_excel(file_path, sheet_name=sheet)
     for sheet in excel.sheet_names],
    ignore_index=True
)

# 1. Check duplicate records
print("\n--- DUPLICATE ANALYSIS ---")

print("Total duplicate rows:", df.duplicated().sum())


# 2. Check negative quantities
print("\n--- NEGATIVE QUANTITY ANALYSIS ---")

negative_quantity = df[df["Quantity"] < 0]

print("Negative quantity records:",
      len(negative_quantity))

print(negative_quantity.head(10))


# 3. Check negative prices
print("\n--- NEGATIVE PRICE ANALYSIS ---")

negative_price = df[df["Price"] < 0]

print("Negative price records:",
      len(negative_price))

print(negative_price.head(10))


# 4. Check cancelled invoices
print("\n--- CANCELLED INVOICE ANALYSIS ---")

cancelled_invoices = df[
    df["Invoice"].astype(str).str.startswith("C")
]

print("Cancelled invoice records:",
      len(cancelled_invoices))

print(cancelled_invoices.head(10))


# 5. Missing customer IDs
print("\n--- CUSTOMER ID ANALYSIS ---")

missing_customers = df[df["Customer ID"].isnull()]

print("Missing Customer ID records:",
      len(missing_customers))

print(missing_customers.head(10))


# 6. Check unique customers and products
print("\n--- UNIQUE VALUE ANALYSIS ---")

print("Unique customers:",
      df["Customer ID"].nunique())

print("Unique products:",
      df["StockCode"].nunique())

print("Unique countries:",
      df["Country"].nunique())
