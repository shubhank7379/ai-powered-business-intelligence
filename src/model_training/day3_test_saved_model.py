

import joblib
import pandas as pd
import numpy as np

# STEP 1: Load saved model and scaler
kmeans = joblib.load(
    "models/kmeans_customer_model.joblib"
)

scaler = joblib.load(
    "models/customer_scaler.joblib"
)

# STEP 2: Load original RFM data
rfm = pd.read_csv(
    "data/processed/customer_rfm.csv",
    index_col="Customer ID"
)

# STEP 3: Select the same features used during training
features = rfm[["Recency", "Frequency", "Monetary"]]

# STEP 4: Apply the same log transformation
features_log = np.log1p(features)

# STEP 5: Apply the saved scaler
features_scaled = scaler.transform(features_log)

# STEP 6: Predict clusters without retraining
predictions = kmeans.predict(features_scaled)

# STEP 7: Compare with previously saved cluster assignments
saved_clusters = pd.read_csv(
    "data/processed/customer_clusters.csv",
    index_col="Customer ID"
)

comparison = pd.DataFrame({
    "Original_Cluster": saved_clusters["Cluster"],
    "Predicted_Cluster": predictions
}, index=rfm.index)

print("\nFirst 10 Predictions:")
print(comparison.head(10))

# STEP 8: Verify predictions
matches = (
    comparison["Original_Cluster"]
    == comparison["Predicted_Cluster"]
)

print("\nModel Verification:")
print("Total customers:", len(comparison))
print("Matching predictions:", matches.sum())
print("Mismatched predictions:", (~matches).sum())

if matches.all():
    print("\nSUCCESS: Saved model predictions match!")
else:
    print("\nWARNING: Some predictions do not match.")
