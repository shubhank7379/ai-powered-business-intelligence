

import os
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# STEP 1: Create models folder if it does not exist
os.makedirs("models", exist_ok=True)

# STEP 2: Load original RFM data
rfm = pd.read_csv(
    "data/processed/customer_rfm.csv",
    index_col="Customer ID"
)

print("RFM dataset shape:", rfm.shape)

# STEP 3: Select the original RFM features
feature_columns = ["Recency", "Frequency", "Monetary"]
features = rfm[feature_columns].copy()

# STEP 4: Apply log transformation
features_log = np.log1p(features)

# STEP 5: Fit the scaler
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features_log)

# STEP 6: Train K-Means model
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

cluster_labels = kmeans.fit_predict(features_scaled)

# STEP 7: Save trained model
joblib.dump(
    kmeans,
    "models/kmeans_customer_model.joblib"
)

# STEP 8: Save fitted scaler
joblib.dump(
    scaler,
    "models/customer_scaler.joblib"
)

# STEP 9: Save model configuration
model_config = {
    "algorithm": "KMeans",
    "n_clusters": 4,
    "random_state": 42,
    "n_init": 10,
    "features": feature_columns,
    "transformation": "numpy.log1p",
    "scaling": "StandardScaler"
}

with open("models/model_config.json", "w") as file:
    json.dump(model_config, file, indent=4)

# STEP 10: Save customer cluster assignments
rfm["Cluster"] = cluster_labels

rfm.to_csv(
    "data/processed/customer_clusters.csv"
)

# STEP 11: Verify saved files
print("\nModel files saved successfully!")

print("\nSaved files:")
for filename in os.listdir("models"):
    print("-", filename)

print("\nCustomer count per cluster:")
print(rfm["Cluster"].value_counts().sort_index())

print("\nModel persistence completed!")
