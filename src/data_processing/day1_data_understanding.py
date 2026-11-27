
import pandas as pd

# Step 1: Define dataset path
file_path = "data/raw/online_retail_II.xlsx"

# Step 2: Read Excel workbook
excel = pd.ExcelFile(file_path)

print("Available Excel Sheets:")
print(excel.sheet_names)

# Step 3: Load all sheets
dataframes = []

for sheet in excel.sheet_names:
    temp_df = pd.read_excel(file_path, sheet_name=sheet)
    dataframes.append(temp_df)

# Combine both sheets
df = pd.concat(dataframes, ignore_index=True)

# Step 4: Display first five rows
print("\nFirst Five Records:")
print(df.head())

# Step 5: Dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Step 6: Column information
print("\nDataset Information:")
df.info()

# Step 7: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 8: Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Step 9: Column names
print("\nColumn Names:")
print(df.columns.tolist())
