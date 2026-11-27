

import pandas as pd
import numpy as np

# Step 1: Load scored RFM dataset
rfm = pd.read_csv(
    "data/processed/customer_rfm_scored.csv",
    index_col="Customer ID"
)

# Step 2: Define customer segment conditions
conditions = [
    # High-value customers
    (
        (rfm["R_Score"] >= 4) &
        (rfm["F_Score"] >= 4) &
        (rfm["M_Score"] >= 4)
    ),

    # Frequent purchasers
    (
        (rfm["F_Score"] >= 4) &
        (rfm["R_Score"] >= 3)
    ),

    # Recent customers with growth potential
    (
        (rfm["R_Score"] >= 4) &
        (rfm["F_Score"].between(2, 3))
    ),

    # Recently acquired or one-time customers
    (
        (rfm["R_Score"] >= 4) &
        (rfm["F_Score"] == 1)
    ),

    # Previously valuable customers who are now inactive
    (
        (rfm["R_Score"] <= 2) &
        (rfm["F_Score"] >= 4) &
        (rfm["M_Score"] >= 4)
    ),

    # Customers showing signs of inactivity
    (
        (rfm["R_Score"] <= 2) &
        (rfm["F_Score"] >= 3)
    ),

    # Inactive customers with low frequency
    (
        (rfm["R_Score"] <= 2) &
        (rfm["F_Score"] <= 2)
    )
]

# Step 3: Define corresponding segment names
segment_names = [
    "Champions",
    "Loyal Customers",
    "Potential Loyalists",
    "Recent Customers",
    "Can't Lose Them",
    "At Risk",
    "Hibernating"
]

# Step 4: Assign customer segments
rfm["Customer_Segment"] = np.select(
    conditions,
    segment_names,
    default="Needs Attention"
)

# Step 5: Display customer-level results
print("\nCustomer Segmentation Results:")
print(rfm[[
    "Recency",
    "Frequency",
    "Monetary",
    "RFM_Score",
    "Customer_Segment"
]].head(15))

# Step 6: Count customers in each segment
segment_counts = (
    rfm["Customer_Segment"]
    .value_counts()
    .reset_index()
)

segment_counts.columns = ["Customer_Segment", "Customer_Count"]

print("\nCustomer Segment Distribution:")
print(segment_counts.to_string(index=False))

# Step 7: Calculate segment-level business metrics
segment_summary = (
    rfm.groupby("Customer_Segment")
    .agg(
        Customer_Count=("Recency", "count"),
        Average_Recency=("Recency", "mean"),
        Average_Frequency=("Frequency", "mean"),
        Average_Monetary=("Monetary", "mean"),
        Total_Revenue=("Monetary", "sum")
    )
    .round(2)
    .sort_values("Total_Revenue", ascending=False)
)

print("\nSegment Business Summary:")
print(segment_summary)

# Step 8: Save results
rfm.to_csv("data/processed/customer_segments.csv")
segment_summary.to_csv("data/processed/segment_summary.csv")

print("\nCustomer segmentation files saved successfully!")
