import pandas as pd
from pathlib import Path

base_path = Path(__file__).resolve().parent.parent
file_path = base_path / "data" / "career_dataset.csv"

data = pd.read_csv(file_path)

print("Original Dataset:")
print(data.head())

print("Total Records:", len(data))

print("Dataset Columns:")
print(data.columns)

print("Dataset Shape:", data.shape)

print("Missing Values:")
print(data.isnull().sum())

data = data.drop_duplicates()

output_path = base_path / "data" / "cleaned_career_dataset.csv"
data.to_csv(output_path, index=False)

print("Data Preprocessing Completed!")
print("Cleaned Dataset Saved Successfully!")