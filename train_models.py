"""
Training and benchmarking pipeline for Used Car Price Prediction (Regression).

Incorporates concepts from Week 5 Regularization (PolynomialFeatures, Ridge L2,
Lasso L1, ElasticNet) alongside Tree & Boosting models:
1. Ridge Regression (Polynomial degree=2 + L2)
2. Lasso Regression (L1)
3. ElasticNet Regression (L1 + L2)
4. Decision Tree Regressor
5. Random Forest Regressor
6. Extra Trees Regressor
7. Gradient Boosting (HistGradientBoostingRegressor)
8. Gradient Boosting (XGBoost)
9. Voting Ensemble (XGBoost + HistGBM + Poly2 Ridge)

All preprocessing is strictly encapsulated inside Pipelines to prevent data leakage.
"""

from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from features import CAT_COLS, FEATURE_COLS, NUM_COLS, REFERENCE_YEAR, add_domain_features

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "hatla2ee_cleaned.csv"
MODEL_PATH = BASE_DIR / "best_car_price_model.joblib"
RESULTS_PATH = BASE_DIR / "model_comparison.csv"

RANDOM_STATE = 42


def build_ohe_preprocessor(min_freq: int = 2, poly_degree: int = 1) -> ColumnTransformer:
    """Preprocessor with scaled numerics (optionally polynomial) + OneHotEncoder."""
    if poly_degree > 1:
        num_pipe = make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=poly_degree, include_bias=False),
            StandardScaler(),
        )
    else:
        num_pipe = StandardScaler()

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=min_freq), CAT_COLS),
        ]
    )


def build_target_encoded_preprocessor() -> ColumnTransformer:
    """Preprocessor using leak-free 5-fold TargetEncoder for dense tree models."""
    te_cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUM_COLS),
            ("cat", TargetEncoder(target_type="continuous", smooth="auto", cv=te_cv), CAT_COLS),
        ]
    )


def wrap_log_target(estimator):
    """Wrap regressor with log1p/expm1 target transform for skewed car prices."""
    return TransformedTargetRegressor(
        regressor=estimator,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def build_models() -> dict:
    """Build all leak-free regression pipelines and the winning voting ensemble."""
    xgb_pipe = Pipeline(
        [
            ("prep", build_target_encoded_preprocessor()),
            (
                "reg",
                wrap_log_target(
                    XGBRegressor(
                        n_estimators=1000,
                        learning_rate=0.04,
                        max_depth=7,
                        min_child_weight=3,
                        subsample=0.85,
                        colsample_bytree=0.8,
                        reg_lambda=2.0,
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    )
                ),
            ),
        ]
    )

    et_pipe = Pipeline(
        [
            ("prep", build_target_encoded_preprocessor()),
            (
                "reg",
                wrap_log_target(
                    ExtraTreesRegressor(
                        n_estimators=220,
                        max_depth=26,
                        min_samples_leaf=2,
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    )
                ),
            ),
        ]
    )

    hist_pipe = Pipeline(
        [
            ("prep", build_target_encoded_preprocessor()),
            (
                "reg",
                wrap_log_target(
                    HistGradientBoostingRegressor(
                        max_iter=700,
                        learning_rate=0.04,
                        max_leaf_nodes=95,
                        min_samples_leaf=10,
                        l2_regularization=1.0,
                        random_state=RANDOM_STATE,
                    )
                ),
            ),
        ]
    )

    poly_ridge_pipe = Pipeline(
        [
            ("prep", build_ohe_preprocessor(min_freq=2, poly_degree=2)),
            ("reg", wrap_log_target(Ridge(alpha=1.4, random_state=RANDOM_STATE))),
        ]
    )

    return {
        "Poly(2) + Ridge": poly_ridge_pipe,
        "Lasso": Pipeline(
            [
                ("prep", build_ohe_preprocessor(min_freq=2)),
                (
                    "reg",
                    wrap_log_target(Lasso(alpha=0.0002, max_iter=5000, random_state=RANDOM_STATE)),
                ),
            ]
        ),
        "ElasticNet": Pipeline(
            [
                ("prep", build_ohe_preprocessor(min_freq=2)),
                (
                    "reg",
                    wrap_log_target(
                        ElasticNet(alpha=0.0003, l1_ratio=0.5, max_iter=5000, random_state=RANDOM_STATE)
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("prep", build_target_encoded_preprocessor()),
                (
                    "reg",
                    wrap_log_target(
                        DecisionTreeRegressor(
                            max_depth=14,
                            min_samples_leaf=5,
                            random_state=RANDOM_STATE,
                        )
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", build_target_encoded_preprocessor()),
                (
                    "reg",
                    wrap_log_target(
                        RandomForestRegressor(
                            n_estimators=250,
                            max_depth=26,
                            min_samples_leaf=2,
                            n_jobs=-1,
                            random_state=RANDOM_STATE,
                        )
                    ),
                ),
            ]
        ),
        "Extra Trees": et_pipe,
        "Gradient Boosting (HistGBM)": hist_pipe,
        "Gradient Boosting (XGBoost)": xgb_pipe,
        "Ensemble (XGB + HistGBM + Poly2 Ridge)": VotingRegressor(
            estimators=[
                ("xgb", xgb_pipe),
                ("hist", hist_pipe),
                ("ridge", poly_ridge_pipe),
            ],
            weights=[0.35, 0.15, 0.50],
        ),
    }


def train_and_evaluate(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    results_path: Path = RESULTS_PATH,
) -> tuple[pd.DataFrame, dict]:
    """Train all models with 5-fold CV, evaluate on hold-out test set, and save best model."""
    df = pd.read_csv(data_path)
    df = add_domain_features(df, reference_year=REFERENCE_YEAR)

    X = df[FEATURE_COLS]
    y = df["Price_EGP"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    models = build_models()
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "r2": "r2",
        "neg_rmse": "neg_root_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
    }

    results = []
    best_model_name = None
    best_cv_r2 = -np.inf
    best_test_metrics: dict[str, float] = {}
    best_pipeline = None

    print(f"Training on {len(X_train):,} rows, testing on {len(X_test):,} rows...\n")

    for name, pipeline in models.items():
        print(f"Running 5-fold CV for {name}...", flush=True)
        cv_scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)

        cv_r2_mean = float(cv_scores["test_r2"].mean())
        cv_r2_std = float(cv_scores["test_r2"].std())
        cv_rmse_mean = float((-cv_scores["test_neg_rmse"]).mean())
        cv_mae_mean = float((-cv_scores["test_neg_mae"]).mean())

        pipeline.fit(X_train, y_train)
        y_train_pred = np.clip(pipeline.predict(X_train), 0.0, None)
        y_pred = np.clip(pipeline.predict(X_test), 0.0, None)

        train_r2 = float(r2_score(y_train, y_train_pred))
        test_r2 = float(r2_score(y_test, y_pred))
        test_log_r2 = float(r2_score(np.log1p(y_test), np.log1p(y_pred)))
        test_rmse = float(root_mean_squared_error(y_test, y_pred))
        test_mae = float(mean_absolute_error(y_test, y_pred))
        test_mdape = float(np.median(np.abs(y_test - y_pred) / y_test) * 100.0)

        results.append(
            {
                "Model": name,
                "CV_R2_Mean": round(cv_r2_mean, 4),
                "CV_R2_Std": round(cv_r2_std, 4),
                "CV_RMSE_EGP": round(cv_rmse_mean, 0),
                "CV_MAE_EGP": round(cv_mae_mean, 0),
                "Train_R2": round(train_r2, 4),
                "Test_R2": round(test_r2, 4),
                "Test_Log_R2": round(test_log_r2, 4),
                "Test_RMSE_EGP": round(test_rmse, 0),
                "Test_MAE_EGP": round(test_mae, 0),
                "Test_MdAPE_Pct": round(test_mdape, 2),
            }
        )

        if cv_r2_mean > best_cv_r2:
            best_cv_r2 = cv_r2_mean
            best_model_name = name
            best_pipeline = pipeline
            best_test_metrics = {
                "test_r2": round(test_r2, 4),
                "test_log_r2": round(test_log_r2, 4),
                "test_rmse": round(test_rmse, 0),
                "test_mae": round(test_mae, 0),
                "test_mdape": round(test_mdape, 2),
            }

    results_df = pd.DataFrame(results).sort_values(by="Test_R2", ascending=False).reset_index(drop=True)
    results_df.to_csv(results_path, index=False)

    artifact = {
        "model": best_pipeline,
        "model_name": best_model_name,
        "feature_columns": FEATURE_COLS,
        "dataset_reference_year": REFERENCE_YEAR,
        "cv_r2_mean": round(best_cv_r2, 4),
        **best_test_metrics,
    }
    joblib.dump(artifact, model_path)

    print("\n=== Model Comparison (Sorted by Test R2) ===")
    print(results_df.to_string(index=False))
    print(
        f"\nBest Model (selected by CV R2): {best_model_name} "
        f"(CV R2 = {best_cv_r2:.4f}, Test R2 = {best_test_metrics['test_r2']:.4f}, "
        f"Log R2 = {best_test_metrics['test_log_r2']:.4f})"
    )
    print(f"Saved best model to: {model_path}")
    print(f"Saved comparison to: {results_path}")
    return results_df, artifact


if __name__ == "__main__":
    train_and_evaluate()
