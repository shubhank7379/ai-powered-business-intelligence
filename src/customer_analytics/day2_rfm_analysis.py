

import pandas as pd

# Step 1: Load customer transaction data
df = pd.read_csv(
    "data/processed/customer_transactions.csv",
    parse_dates=["InvoiceDate"]
)

print("Dataset shape:", df.shape)
print("\nFirst five records:")
print(df.head())

# Step 2: Set the reference date
# One day after the latest transaction in the dataset
reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

print("\nReference date:", reference_date)

# Step 3: Calculate RFM metrics
rfm = df.groupby("Customer ID").agg({
    "InvoiceDate": lambda x: (reference_date - x.max()).days,
    "Invoice": "nunique",
    "Revenue": "sum"
})

# Step 4: Rename columns
rfm.rename(columns={
    "InvoiceDate": "Recency",
    "Invoice": "Frequency",
    "Revenue": "Monetary"
}, inplace=True)

# Step 5: Round monetary values
rfm["Monetary"] = rfm["Monetary"].round(2)

# Step 6: Display results
print("\nRFM Analysis - First 10 Customers:")
print(rfm.head(10))

print("\nRFM Statistical Summary:")
print(rfm.describe())

print("\nTotal customers analysed:", len(rfm))

# Step 7: Save results
rfm.to_csv("data/processed/customer_rfm.csv", index=True)

print("\nRFM analysis saved successfully!")
