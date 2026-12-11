"""
Generate evaluation and EDA charts (.png) for the Used Car Price Prediction project.
"""

from __future__ import annotations

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from features import FEATURE_COLS, REFERENCE_YEAR, add_domain_features

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "hatla2ee_cleaned.csv"
RESULTS_PATH = BASE_DIR / "model_comparison.csv"
MODEL_PATH = BASE_DIR / "best_car_price_model.joblib"
PLOTS_DIR = BASE_DIR / "plots"

plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3


def generate_all_plots() -> None:
    """Create comparison, prediction, brand, and residual diagnostic charts."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Model Comparison Plot (Test R2 & Test MAE)
    res = pd.read_csv(RESULTS_PATH).sort_values("Test_R2", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    colors = ["#4C78A8"] * (len(res) - 1) + ["#E45756"]
    axes[0].barh(res["Model"], res["Test_R2"], color=colors)
    axes[0].set_title("Model Comparison - Test R² (Higher is Better)")
    axes[0].set_xlabel("R² Score")
    axes[0].set_xlim(max(0.0, float(res["Test_R2"].min()) - 0.05), min(1.0, float(res["Test_R2"].max()) + 0.06))
    for i, v in enumerate(res["Test_R2"]):
        axes[0].text(v + 0.003, i, f"{v:.4f}", va="center", fontsize=8)

    res_mae = res.sort_values("Test_MAE_EGP", ascending=False)
    axes[1].barh(res_mae["Model"], res_mae["Test_MAE_EGP"] / 1000, color="#72B7B2")
    axes[1].set_title("Model Comparison - Test MAE (Lower is Better)")
    axes[1].set_xlabel("MAE (Thousand EGP)")
    for i, v in enumerate(res_mae["Test_MAE_EGP"] / 1000):
        axes[1].text(v + 1.5, i, f"{v:.1f}k", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "model_comparison.png", bbox_inches="tight")
    plt.close()

    # 2. Actual vs Predicted & Residuals on Test Set
    df = pd.read_csv(DATA_PATH)
    df_feat = add_domain_features(df, reference_year=REFERENCE_YEAR)
    X = df_feat[FEATURE_COLS]
    y = df_feat["Price_EGP"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    artifact = joblib.load(MODEL_PATH)
    y_pred = artifact["model"].predict(X_test)

    fig, ax = plt.subplots(figsize=(7, 6))
    mask = (y_test <= 5_000_000) & (y_pred <= 5_000_000)
    ax.scatter(y_test[mask] / 1e6, y_pred[mask] / 1e6, alpha=0.25, s=12, color="#4C78A8")
    ax.plot([0, 5], [0, 5], "r--", linewidth=1.5, label="Perfect Prediction (y = x)")
    ax.set_title(f"Actual vs Predicted Price ({artifact['model_name']})")
    ax.set_xlabel("Actual Price (Million EGP)")
    ax.set_ylabel("Predicted Price (Million EGP)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "actual_vs_predicted.png", bbox_inches="tight")
    plt.close()

    # 3. Residual Analysis Plot
    residuals_k = (y_test - y_pred) / 1000.0
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_pred[mask] / 1e6, residuals_k[mask], alpha=0.25, s=12, color="#4C78A8")
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1.5)
    axes[0].set_title("Residuals vs Predicted Price (Up to 5M EGP)")
    axes[0].set_xlabel("Predicted Price (Million EGP)")
    axes[0].set_ylabel("Residual (Actual - Predicted, k EGP)")

    clipped_res = np.clip(residuals_k, -1000, 1000)
    axes[1].hist(clipped_res, bins=50, color="#72B7B2", edgecolor="white")
    axes[1].axvline(0, color="red", linestyle="--", linewidth=1.5)
    axes[1].set_title("Residual Error Distribution (Clipped ±1,000k EGP)")
    axes[1].set_xlabel("Error (Thousand EGP)")
    axes[1].set_ylabel("Count")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "residuals_analysis.png", bbox_inches="tight")
    plt.close()

    # 4. Top 12 Brands by Listing Count & Median Price
    top_makes = (
        df.groupby("Make")["Price_EGP"]
        .agg(["count", "median"])
        .sort_values("count", ascending=False)
        .head(12)
        .sort_values("median", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(top_makes.index, top_makes["median"] / 1000, color="#F58518")
    ax.set_title("Median Price of Top 12 Most Listed Car Brands")
    ax.set_xlabel("Median Price (Thousand EGP)")
    for i, (m, cnt) in enumerate(zip(top_makes["median"] / 1000, top_makes["count"])):
        ax.text(m + 10, i, f"{m:,.0f}k ({cnt:,} cars)", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "top_brands_median_price.png", bbox_inches="tight")
    plt.close()

    print(f"Generated 4 plots in: {PLOTS_DIR}")


if __name__ == "__main__":
    generate_all_plots()
