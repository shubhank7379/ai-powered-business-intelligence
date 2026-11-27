

import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# STEP 1: Load RFM data
rfm = pd.read_csv(
    "data/processed/customer_rfm.csv",
    index_col="Customer ID"
)

# STEP 2: Select features
features = rfm[["Recency", "Frequency", "Monetary"]].copy()

# STEP 3: Log transformation
features_log = np.log1p(features)

# STEP 4: Feature scaling
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features_log)

# STEP 5: Train K-Means model
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

rfm["Cluster"] = kmeans.fit_predict(features_scaled)

# STEP 6: Check number of customers in each cluster
print("\nCustomer Count per Cluster:")
print(rfm["Cluster"].value_counts().sort_index())

# STEP 7: Calculate cluster-level metrics
cluster_summary = (
    rfm.groupby("Cluster")
    .agg(
        Customer_Count=("Recency", "count"),
        Average_Recency=("Recency", "mean"),
        Median_Recency=("Recency", "median"),
        Average_Frequency=("Frequency", "mean"),
        Median_Frequency=("Frequency", "median"),
        Average_Monetary=("Monetary", "mean"),
        Median_Monetary=("Monetary", "median"),
        Total_Revenue=("Monetary", "sum")
    )
    .round(2)
)

print("\nCluster Business Summary:")
print(cluster_summary)

# STEP 8: Calculate percentage of customers
cluster_summary["Customer_Percentage"] = (
    cluster_summary["Customer_Count"]
    / len(rfm) * 100
).round(2)

print("\nFinal Cluster Summary:")
print(cluster_summary)

# STEP 9: Save customer-level results
rfm.to_csv("data/processed/customer_clusters.csv")

# STEP 10: Save cluster summary
cluster_summary.to_csv(
    "data/processed/cluster_summary.csv"
)

print("\nK-Means model results saved successfully!")
