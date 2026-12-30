
from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from preprocessing import prepare_data


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models"

GRAPH_DIR = BASE_DIR / "graphs"


# --------------------------------------------------
# 1. EVALUATE MODEL
# --------------------------------------------------

def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)

    mse = mean_squared_error(y_test, y_pred)

    r2 = r2_score(y_test, y_pred)

    return mae, mse, r2


# --------------------------------------------------
# 2. COMPARE MODELS
# --------------------------------------------------


def compare_models():

    _, X_test, _, y_test, _ = prepare_data()

    model_names = [
        "linear_regression",
        "decision_tree_regression",
        "random_forest_regression",
        "support_vector_regression",
        "xgboost_regression"
    ]

    results = []

    for name in model_names:

        # Load trained model
        model = joblib.load(
            MODEL_DIR / f"{name}.pkl"
        )

        # Evaluate model
        mae, mse, r2 = evaluate_model(
            model,
            X_test,
            y_test
        )

        results.append({
            "Algorithm": name.replace("_", " ").title(),
            "MAE": mae,
            "MSE": mse,
            "R2": r2
        })

    comparison_df = pd.DataFrame(results)

    # Rank models based on evaluation metrics
    comparison_df["MAE Rank"] = comparison_df["MAE"].rank(
        ascending=True,
        method="min"
    )

    comparison_df["MSE Rank"] = comparison_df["MSE"].rank(
        ascending=True,
        method="min"
    )

    comparison_df["R2 Rank"] = comparison_df["R2"].rank(
        ascending=False,
        method="min"
    )

    # Calculate total ranking
    comparison_df["Total Rank"] = (
        comparison_df["MAE Rank"]
        + comparison_df["MSE Rank"]
        + comparison_df["R2 Rank"]
    )

    # Sort models by overall ranking
    comparison_df = comparison_df.sort_values(
        by="Total Rank"
    ).reset_index(drop=True)

    print("\nMODEL COMPARISON")
    print("=" * 110)

    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
            formatters={
                "MAE Rank": lambda x: f"{x:.0f}",
                "MSE Rank": lambda x: f"{x:.0f}",
                "R2 Rank": lambda x: f"{x:.0f}",
                "Total Rank": lambda x: f"{x:.0f}"
            }
        )
    )

    # Display best model
    best_model = comparison_df.iloc[0]

    print("\n" + "=" * 65)
    print("BEST PERFORMING REGRESSION MODEL")
    print("=" * 65)

    print("Algorithm:", best_model["Algorithm"])
    print(f"MAE:       {best_model['MAE']:.4f}")
    print(f"MSE:       {best_model['MSE']:.4f}")
    print(f"R2 Score:  {best_model['R2']:.4f}")
    print(f"Total Rank: {best_model['Total Rank']:.0f}")

    return comparison_df


# --------------------------------------------------
# 3. PLOT MODEL COMPARISON
# --------------------------------------------------

def plot_model_comparison(comparison_df):

    GRAPH_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Delete old comparison graph

    graph_path = GRAPH_DIR / "model_comparison.png"

    if graph_path.exists():
        graph_path.unlink()

    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 6)
    )

    metrics = ["MAE", "MSE", "R2"]

    for ax, metric in zip(axes, metrics):

        data = comparison_df.sort_values(
            by=metric,
            ascending=(metric != "R2")
        )

        ax.bar(
            data["Algorithm"],
            data[metric]
        )

        ax.set_title(metric)

        ax.set_ylabel(metric)

        ax.tick_params(
            axis="x",
            rotation=45
        )

        ax.grid(
            axis="y",
            alpha=0.3
        )

    plt.suptitle("Regression Model Comparison")

    plt.tight_layout()

    plt.savefig(
        graph_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nGraph saved:", graph_path)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    comparison_df = compare_models()

    plot_model_comparison(comparison_df)

