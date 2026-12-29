from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Get project root directory (regression folder)
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset and graph locations
DATA_PATH = BASE_DIR / "data" / "raw" / "product_info_Updated.csv"
GRAPH_DIR = BASE_DIR / "outputs" / "graphs"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset and keep only skincare
df = pd.read_csv(DATA_PATH)
df = df[df["primary_category"] == "Skincare"]

line = "-----" * 20

# ---------- Basic understanding ----------
print("How Big is the Data:- \n\n", df.shape)
print(line)
print("How Does the data Look Like:- \n\n", df.head())
print(line)
print("What is the Data Types Of the Cols:- \n\n")
df.info()
print(line)
print("Are There Any Missing Values in Dataset:- \n\n", df.isnull().sum())
print(line)
print("How Does the Data Looks Mathematically:- \n\n", df.describe())
print(line)
print("Are There Any Duplicates Records in Dataset:- \n\n", df.duplicated().sum())
print(line)
print("How is the Correaltion between Cols:- \n\n", df.corr(numeric_only=True))
print(line)
print("Skew:", df["price_usd"].skew())

def save(name):
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / f"{name}.png")
    plt.show()
    plt.close()

# 1. Price distribution
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
sns.histplot(df["price_usd"], bins=50)
plt.title("Price")
plt.subplot(1, 2, 2)
sns.histplot(np.log1p(df["price_usd"]), bins=50)
plt.title("Log of price")
plt.xlabel("log(1 + price)")
save("price_distribution")

# 2. Price by category
plt.figure(figsize=(10, 5))
sns.boxplot(data=df, x="price_usd", y="secondary_category")
plt.xscale("log")
save("price_by_category")
print(df["secondary_category"].value_counts())

# 3. Price by the 10 most common brands
top = df["brand_name"].value_counts().head(10).index
plt.figure(figsize=(10, 5))
sns.boxplot(data=df[df["brand_name"].isin(top)], x="price_usd", y="brand_name")
plt.xscale("log")
save("price_by_brand")

# 4. Price by flags
for col in ["limited_edition", "online_only", "sephora_exclusive"]:
    print(df.groupby(col)["price_usd"].agg(["count", "median"]))

# 5. Missing values (%)
missing = df.isnull().mean() * 100
missing = missing[missing > 0].sort_values()
plt.figure(figsize=(8, 5))
missing.plot(kind="barh")
plt.xlabel("Missing %")
save("missing_values")

# 6. Text formats
print(df["size"].dropna().sample(20, random_state=42))
print(df["ingredients"].dropna().head(3))


