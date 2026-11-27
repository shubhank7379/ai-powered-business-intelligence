

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# STEP 1: Load original RFM data
rfm = pd.read_csv(
    "data/processed/customer_rfm.csv",
    index_col="Customer ID"
)

# STEP 2: Select RFM features
features = rfm[["Recency", "Frequency", "Monetary"]].copy()

# STEP 3: Apply log transformation
features_log = np.log1p(features)

# STEP 4: Standardise the features
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features_log)

# STEP 5: Evaluate different K values
inertia_values = []
silhouette_values = []
k_values = range(2, 9)

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(features_scaled)

    inertia_values.append(kmeans.inertia_)

    silhouette = silhouette_score(
        features_scaled,
        cluster_labels
    )

    silhouette_values.append(silhouette)

    print(
        f"K = {k} | "
        f"Inertia = {kmeans.inertia_:.2f} | "
        f"Silhouette Score = {silhouette:.4f}"
    )

# STEP 6: Plot the Elbow Method
plt.figure(figsize=(8, 5))
plt.plot(list(k_values), inertia_values, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.grid(True)

plt.savefig(
    "data/processed/elbow_method.png",
    bbox_inches="tight"
)

plt.show()

# STEP 7: Plot Silhouette Scores
plt.figure(figsize=(8, 5))
plt.plot(list(k_values), silhouette_values, marker="o")
plt.title("Silhouette Score Analysis")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(k_values))
plt.grid(True)

plt.savefig(
    "data/processed/silhouette_analysis.png",
    bbox_inches="tight"
)

plt.show()

print("\nClustering evaluation completed!")
