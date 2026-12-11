"""
Inference script for Used Car Price Prediction using the trained regression model.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from features import FEATURE_COLS, REFERENCE_YEAR, add_domain_features, build_feature_row

MODEL_PATH = Path(__file__).resolve().parent / "best_car_price_model.joblib"


@lru_cache(maxsize=1)
def load_artifact(model_path: str = str(MODEL_PATH)) -> dict:
    """Load and cache the saved model artifact."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at: {path}\n"
            "Run `python train_models.py` first to train and save the model."
        )
    return joblib.load(path)


def predict_price(
    make: str,
    model: str,
    year: int,
    mileage_km: int,
    city: str = "Cairo",
    color: str = "Silver",
    automatic: int = 1,
    ac: int = 1,
    power_steering: int = 1,
    remote_control: int = 1,
    model_path: Path = MODEL_PATH,
) -> float:
    """Predict the used car price in EGP using the saved best regression pipeline."""
    artifact = load_artifact(str(model_path))
    pipeline = artifact["model"]
    ref_year = artifact.get("dataset_reference_year", REFERENCE_YEAR)

    input_df = build_feature_row(
        make=make,
        model=model,
        year=year,
        mileage_km=mileage_km,
        city=city,
        color=color,
        automatic=automatic,
        ac=ac,
        power_steering=power_steering,
        remote_control=remote_control,
        reference_year=ref_year,
    )
    predicted_price = float(pipeline.predict(input_df)[0])
    return round(max(0.0, predicted_price), 0)


def predict_prices_df(df: pd.DataFrame, model_path: Path = MODEL_PATH) -> np.ndarray:
    """Batch-predict car prices in EGP for a DataFrame of raw car attributes."""
    artifact = load_artifact(str(model_path))
    ref_year = artifact.get("dataset_reference_year", REFERENCE_YEAR)
    features_df = add_domain_features(df, reference_year=ref_year)[FEATURE_COLS]
    preds = artifact["model"].predict(features_df)
    return np.clip(np.round(preds, 0), 0.0, None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Used Car Price (EGP)")
    parser.add_argument("--make", type=str, help="Car brand (e.g., Hyundai, Kia, Nissan)")
    parser.add_argument("--model", type=str, help="Car model (e.g., Sunny, Sportage, Corolla)")
    parser.add_argument("--year", type=int, help="Manufacturing year (e.g., 2020)")
    parser.add_argument("--mileage", type=int, help="Mileage in KM (e.g., 85000)")
    parser.add_argument("--city", type=str, default="Cairo")
    parser.add_argument("--color", type=str, default="Silver")
    parser.add_argument("--auto", type=int, default=1, choices=[0, 1])
    parser.add_argument("--ac", type=int, default=1, choices=[0, 1])
    parser.add_argument("--ps", type=int, default=1, choices=[0, 1])
    parser.add_argument("--rc", type=int, default=1, choices=[0, 1])

    args = parser.parse_args()

    if args.make and args.model and args.year is not None and args.mileage is not None:
        price = predict_price(
            make=args.make,
            model=args.model,
            year=args.year,
            mileage_km=args.mileage,
            city=args.city,
            color=args.color,
            automatic=args.auto,
            ac=args.ac,
            power_steering=args.ps,
            remote_control=args.rc,
        )
        print(f"Predicted Price: {price:,.0f} EGP")
    else:
        samples = [
            ("Nissan", "Sunny", 2022, 65000, "Cairo", "Red", 1),
            ("Kia", "Sportage", 2021, 70000, "Giza", "Black", 1),
            ("Toyota", "Corolla", 2018, 120000, "Alexandria", "Silver", 1),
            ("Hyundai", "Verna", 2014, 190000, "Cairo", "White", 0),
        ]
        print("=== Sample Predictions ===")
        for make, mdl, yr, km, city, color, auto in samples:
            p = predict_price(make, mdl, yr, km, city, color, auto)
            trans = "Auto" if auto else "Manual"
            print(f"{make} {mdl} {yr} ({km:,} km, {trans}, {city}) -> {p:,.0f} EGP")


if __name__ == "__main__":
    main()
