
from pathlib import Path
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from xgboost import XGBRegressor

from preprocessing import prepare_data


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models"


# --------------------------------------------------
# 1. GET REGRESSION MODELS
# --------------------------------------------------

def get_regression_models():

    models = {

        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),

        "Decision Tree Regression": DecisionTreeRegressor(
            random_state=42
        ),

        "Random Forest Regression": RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ),

        "Support Vector Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVR(
                kernel="rbf",
                C=10,
                epsilon=0.1
            ))
        ]),

        "XGBoost Regression": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=1
        )

    }

    return models


# --------------------------------------------------
# 2. TRAIN REGRESSION MODELS
# --------------------------------------------------

def train_models():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load preprocessed data

    X_train, _, y_train, _, _ = prepare_data()
    
    models = get_regression_models()

    trained_models = {}

    for name, model in models.items():

        print("\n" + "=" * 60)
        print(f"Training: {name}")
        print("=" * 60)

        # Train model

        model.fit(
            X_train,
            y_train
        )

        trained_models[name] = model

        # Save individual model

        model_filename = (
            name.lower()
            .replace(" ", "_")
            + ".pkl"
        )

        joblib.dump(
            model,
            MODEL_DIR / model_filename
        )

        print("Training completed!")
        print("Model saved:", model_filename)

    

    print("\n" + "=" * 65)
    print("ALL REGRESSION MODELS TRAINED SUCCESSFULLY!")
    print("=" * 65)

    print("\nTotal Models Trained:", len(trained_models))

    print("\nSaved Models:")

    for name in trained_models:

        print(
            name.lower().replace(" ", "_") + ".pkl"
        )

    return trained_models


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    train_models()
