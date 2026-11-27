

import pandas as pd

# Load both Excel sheets
file_path = "data/raw/online_retail_II.xlsx"

excel = pd.ExcelFile(file_path)

df = pd.concat(
    [
        pd.read_excel(file_path, sheet_name=sheet)
        for sheet in excel.sheet_names
    ],
    ignore_index=True
)

# Create conditions
cancelled = df["Invoice"].astype(str).str.startswith("C")
negative_qty = df["Quantity"] < 0
negative_price = df["Price"] < 0
zero_price = df["Price"] == 0

# 1. Compare cancellation and negative quantity records
print("\n--- CANCELLATION RELATIONSHIP ---")

print("Total cancelled invoice rows:", cancelled.sum())
print("Total negative quantity rows:", negative_qty.sum())

print("Both cancelled and negative quantity:",
      (cancelled & negative_qty).sum())

print("Negative quantity without C prefix:",
      (~cancelled & negative_qty).sum())

print("C-prefixed invoice with positive quantity:",
      (cancelled & (df["Quantity"] > 0)).sum())


# 2. Investigate negative quantity without C prefix
print("\n--- NEGATIVE QUANTITY WITHOUT C PREFIX ---")

print(
    df.loc[
        ~cancelled & negative_qty,
        ["Invoice", "StockCode", "Description",
         "Quantity", "Price", "Customer ID"]
    ].head(10)
)


# 3. Investigate zero-price records
print("\n--- ZERO PRICE ANALYSIS ---")

print("Zero price records:", zero_price.sum())

print(
    df.loc[
        zero_price,
        ["Invoice", "StockCode", "Description",
         "Quantity", "Price", "Customer ID"]
    ].head(10)
)


# 4. Investigate duplicate records
print("\n--- DUPLICATE BREAKDOWN ---")

duplicate_rows = df[df.duplicated(keep=False)]

print("Rows belonging to duplicate groups:",
      len(duplicate_rows))

print("Duplicate rows with cancellation prefix:",
      duplicate_rows["Invoice"].astype(str)
      .str.startswith("C").sum())

print("Duplicate rows with negative quantity:",
      (duplicate_rows["Quantity"] < 0).sum())


# 5. Investigate bad debt adjustments
print("\n--- NEGATIVE PRICE RECORDS ---")

print(
    df.loc[
        negative_price,
        ["Invoice", "Description", "Quantity",
         "Price", "Customer ID"]
    ]
)


# 6. Final summary
print("\n--- DATA QUALITY SUMMARY ---")

print("Total records:", len(df))
print("Duplicate records:", df.duplicated().sum())
print("Missing customer IDs:", df["Customer ID"].isnull().sum())
print("Missing descriptions:", df["Description"].isnull().sum())
print("Negative quantities:", negative_qty.sum())
print("Negative prices:", negative_price.sum())
print("Zero prices:", zero_price.sum())
