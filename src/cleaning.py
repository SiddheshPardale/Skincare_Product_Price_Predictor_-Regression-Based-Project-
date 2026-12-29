import os
from pathlib import Path
import pandas as pd


# Get project root directory (regression folder)
BASE_DIR = Path(__file__).resolve().parent.parent

# 1. Loading data to perform the data cleaning 
DATA_PATH = BASE_DIR / "data" / "raw" / "product_info_Updated.csv"

df = pd.read_csv(DATA_PATH)

# 2. Keep only skincare products 
df = df[df["primary_category"] == "Skincare"]

# 3. Remove duplicate rows
df = df.drop_duplicates()

# 4. Drop columns we don't need it 
df = df.drop(columns=["variation_desc", "new"])

# 5. Get size as a number: take mL or g, otherwise convert oz
ml = df["size"].str.extract(r"(\d*\.?\d+)\s*(?:mL|ml|g)\b")[0].astype(float)
oz = df["size"].str.extract(r"(\d*\.?\d+)\s*(?:fl\.?\s*)?oz")[0].astype(float)
df["size_value"] = ml.fillna(oz * 29.57)
df = df.drop(columns=["size"])

# 6. Fill missing text values
for col in ["tertiary_category", "variation_type", "variation_value"]:
    df[col] = df[col].fillna("Unknown")

# 7. Save cleaned data
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_DIR / "cleaned.csv", index=False)
print("Saved to:", OUTPUT_DIR / "cleaned.csv")

print("Shape:", df.shape)
print(df.head())
print(df.isnull().sum())