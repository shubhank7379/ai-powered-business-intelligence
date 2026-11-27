

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Step 1: Load RFM data
rfm = pd.read_csv(
    "data/processed/customer_rfm.csv",
    index_col="Customer ID"
)

# Step 2: Prepare features
features = rfm[["Recency", "Frequency", "Monetary"]]
features_log = np.log1p(features)

scaler = StandardScaler()
features_scaled = scaler.fit_transform(features_log)

# Step 3: Train K-Means with 4 clusters
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(features_scaled)

# Step 4: Apply PCA to reduce 3 dimensions to 2
pca = PCA(n_components=2)
pca_results = pca.fit_transform(features_scaled)

# Step 5: Create plotting dataset
plot_df = pd.DataFrame({
    "PCA1": pca_results[:, 0],
    "PCA2": pca_results[:, 1],
    "Cluster": clusters
})

# Step 6: Plot clusters
plt.figure(figsize=(10, 7))

for cluster in sorted(plot_df["Cluster"].unique()):
    cluster_data = plot_df[
        plot_df["Cluster"] == cluster
    ]

    plt.scatter(
        cluster_data["PCA1"],
        cluster_data["PCA2"],
        label=f"Cluster {cluster}",
        alpha=0.5,
        s=15
    )

plt.title("Customer Segmentation Using K-Means")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.grid(True)

plt.savefig(
    "data/processed/customer_clusters_visualization.png",
    bbox_inches="tight"
)

plt.show()

print(
    "\nPCA explained variance:",
    pca.explained_variance_ratio_.sum().round(4)
)

print("\nCluster visualization completed!")
