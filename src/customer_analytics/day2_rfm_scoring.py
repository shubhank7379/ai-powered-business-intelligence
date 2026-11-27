

import pandas as pd

# Step 1: Load RFM data
rfm = pd.read_csv(
    "data/processed/customer_rfm.csv",
    index_col="Customer ID"
)

print("Original RFM data:")
print(rfm.head())

# Step 2: Assign Recency scores
# Lower Recency = Higher score
rfm["R_Score"] = pd.qcut(
    rfm["Recency"].rank(method="first"),
    q=5,
    labels=[5, 4, 3, 2, 1]
)

# Step 3: Assign Frequency scores
# Higher Frequency = Higher score
rfm["F_Score"] = pd.qcut(
    rfm["Frequency"].rank(method="first"),
    q=5,
    labels=[1, 2, 3, 4, 5]
)

# Step 4: Assign Monetary scores
# Higher Monetary = Higher score
rfm["M_Score"] = pd.qcut(
    rfm["Monetary"].rank(method="first"),
    q=5,
    labels=[1, 2, 3, 4, 5]
)

# Step 5: Convert scores into integers
rfm["R_Score"] = rfm["R_Score"].astype(int)
rfm["F_Score"] = rfm["F_Score"].astype(int)
rfm["M_Score"] = rfm["M_Score"].astype(int)

# Step 6: Combine RFM scores
rfm["RFM_Score"] = (
    rfm["R_Score"].astype(str)
    + rfm["F_Score"].astype(str)
    + rfm["M_Score"].astype(str)
)

# Step 7: Calculate total RFM score
rfm["RFM_Total"] = (
    rfm["R_Score"] +
    rfm["F_Score"] +
    rfm["M_Score"]
)

# Step 8: Display results
print("\nRFM Scoring Results:")
print(rfm.head(10))

print("\nScore distribution:")
print(rfm[["R_Score", "F_Score", "M_Score"]].describe())

# Step 9: Save scored data
rfm.to_csv("data/processed/customer_rfm_scored.csv")

print("\nScored RFM data saved successfully!")
