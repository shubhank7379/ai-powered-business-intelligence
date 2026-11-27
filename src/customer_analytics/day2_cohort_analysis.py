

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# STEP 1: Load customer transaction data
df = pd.read_csv(
    "data/processed/customer_transactions.csv",
    parse_dates=["InvoiceDate"]
)

print("Dataset shape:", df.shape)

# STEP 2: Extract transaction month
df["InvoiceMonth"] = (
    df["InvoiceDate"].dt.to_period("M")
)

# STEP 3: Find each customer's first purchase month
df["CohortMonth"] = (
    df.groupby("Customer ID")["InvoiceDate"]
    .transform("min")
    .dt.to_period("M")
)

# STEP 4: Calculate cohort index
df["CohortIndex"] = (
    (df["InvoiceMonth"].dt.year - df["CohortMonth"].dt.year) * 12
    +
    (df["InvoiceMonth"].dt.month - df["CohortMonth"].dt.month)
    + 1
)

# STEP 5: Count unique customers per cohort and month
cohort_data = (
    df.groupby(["CohortMonth", "CohortIndex"])["Customer ID"]
    .nunique()
    .reset_index()
)

cohort_data.rename(
    columns={"Customer ID": "CustomerCount"},
    inplace=True
)

# STEP 6: Create customer retention matrix
cohort_pivot = cohort_data.pivot(
    index="CohortMonth",
    columns="CohortIndex",
    values="CustomerCount"
)

# STEP 7: Calculate cohort sizes
cohort_sizes = cohort_pivot.iloc[:, 0]

# STEP 8: Calculate retention percentages
retention_matrix = (
    cohort_pivot.divide(cohort_sizes, axis=0) * 100
).round(2)

# STEP 9: Display results
print("\nCohort Customer Count:")
print(cohort_pivot)

print("\nCustomer Retention Matrix (%):")
print(retention_matrix)

# STEP 10: Plot retention heatmap
plt.figure(figsize=(16, 9))

sns.heatmap(
    retention_matrix,
    annot=True,
    fmt=".1f",
    cmap="YlGnBu",
    linewidths=0.5
)

plt.title("Monthly Customer Retention Cohort Analysis")
plt.xlabel("Months Since First Purchase")
plt.ylabel("Customer Acquisition Cohort")

plt.savefig(
    "data/processed/cohort_retention_heatmap.png",
    bbox_inches="tight"
)

plt.show()

# STEP 11: Save results
cohort_pivot.to_csv(
    "data/processed/cohort_customer_counts.csv"
)

retention_matrix.to_csv(
    "data/processed/cohort_retention_matrix.csv"
)

print("\nCohort analysis completed successfully!")
