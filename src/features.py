from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"

df = pd.read_csv(DATA_DIR / "cleaned.csv")

# 1. Count ingredients (stays blank if ingredients are missing)
df["ingredient_count"] = df["ingredients"].str.count(",") + 1

# 2. Mark products whose size is unknown
df["size_missing"] = df["size_value"].isnull().astype(int)

# 3. Turn claims into 0/1 columns
text = df["highlights"].fillna("").str.lower()
claims = {
    "vegan": "vegan",
    "cruelty_free": "cruelty-free",
    "fragrance_free": "fragrance free",
    "for_dryness": "good for: dryness|best for dry",
    "anti_aging": "anti-aging",
    "hyaluronic": "hyaluronic",
}
for column, word in claims.items():
    df[column] = text.str.contains(word).astype(int)

df.to_csv(DATA_DIR / "featured.csv", index=False)
print("Shape:", df.shape)
print(df[["ingredient_count", "size_missing"] + list(claims)].head())