
from pathlib import Path
import joblib
import pandas as pd

from preprocessing import prepare_data


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models"


# --------------------------------------------------
# AVAILABLE MODELS
# --------------------------------------------------

MODEL_FILES = {
    "Linear Regression": "linear_regression.pkl",
    "Decision Tree Regression": "decision_tree_regression.pkl",
    "Random Forest Regression": "random_forest_regression.pkl",
    "Support Vector Regression": "support_vector_regression.pkl",
    "XGBoost Regression": "xgboost_regression.pkl"
}


# --------------------------------------------------
# CATEGORICAL FEATURES
# --------------------------------------------------

TEXT_COLS = [
    "brand_name",
    "variation_type",
    "secondary_category",
    "tertiary_category"
]


# --------------------------------------------------
# PREDICT PRODUCT PRICE
# --------------------------------------------------

def predict_price(input_data, model_name):

    # 1. Load selected trained model
    model = joblib.load(
        MODEL_DIR / MODEL_FILES[model_name]
    )

    # 2. Get training columns and median values
    _, _, _, _, preprocessor = prepare_data()

    # 3. Add an empty variation type
    # User does not need to enter this feature
    input_data["variation_type"] = ""

    # 4. Convert input dictionary into DataFrame
    input_df = pd.DataFrame([input_data])

    # 5. Convert categorical features into dummy columns
    input_df = pd.get_dummies(
        input_df,
        columns=TEXT_COLS,
        dtype=int
    )

    # 6. Match the columns used during training
    input_df = input_df.reindex(
        columns=preprocessor["columns"],
        fill_value=0
    )

    # 7. Fill remaining missing features using training medians
    input_df = input_df.fillna(
        preprocessor["median"]
    )

    # 8. Predict product price
    predicted_price = model.predict(input_df)[0]

    return predicted_price
