from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[1]
TEXT_COLS = ["brand_name", "variation_type", "secondary_category", "tertiary_category"]
DROP_COLS = ["price_usd", "primary_category", "ingredients", "highlights", "variation_value"]


def prepare_data():
    # 1. Load data
    df = pd.read_csv(BASE_DIR / "data" / "processed" / "featured.csv")

    # 2. Input (X) and output (y)
    X = df.drop(columns=DROP_COLS)
    y = df["price_usd"]

    # 3. Convert text columns into 0/1 columns
    X = pd.get_dummies(X, columns=TEXT_COLS, dtype=int)

    # 4. Split into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # 5. Fill missing numbers using the training median
    median = X_train.median()
    X_train = X_train.fillna(median)
    X_test = X_test.fillna(median)

    # Remember these for predicting new products
    preprocessor = {"median": median, "columns": list(X_train.columns)}

    return X_train, X_test, y_train, y_test, preprocessor