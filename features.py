"""
Shared domain feature engineering and input validation for Used Car Price Prediction.

All training, plotting, CLI inference, and web app code import from this module
to guarantee identical feature computation between training and inference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REFERENCE_YEAR = 2024
MIN_YEAR = 1950
MAX_YEAR = 2030
MAX_MILEAGE_KM = 1_500_000

NUM_COLS = [
    "Year",
    "Car_Age",
    "Mileage_KM",
    "Log_Mileage",
    "KM_Per_Year",
    "Is_Zero_KM",
    "Options_Count",
    "Automatic_Transmission",
    "Air_Conditioner",
    "Power_Steering",
    "Remote_Control",
]

CAT_COLS = ["Make", "Model", "Make_Model", "Make_Era", "Model_Era", "City", "Color"]

FEATURE_COLS = NUM_COLS + CAT_COLS


def add_domain_features(
    df: pd.DataFrame,
    reference_year: int = REFERENCE_YEAR,
) -> pd.DataFrame:
    """Create deterministic, row-level domain features without target leakage."""
    out = df.copy()
    if "Car_Age" not in out.columns:
        out["Car_Age"] = np.maximum(0, reference_year - out["Year"].astype(int))

    out["Make"] = out["Make"].astype(str).str.strip()
    out["Model"] = out["Model"].astype(str).str.strip()
    out["City"] = out["City"].astype(str).str.strip()
    out["Color"] = out["Color"].astype(str).str.strip()

    year_int = out["Year"].astype(int)
    out["Make_Model"] = out["Make"] + " | " + out["Model"]
    out["Make_Era"] = out["Make"] + " | " + ((year_int // 5) * 5).astype(str)
    out["Model_Era"] = out["Make_Model"] + " | " + ((year_int // 3) * 3).astype(str)
    out["KM_Per_Year"] = out["Mileage_KM"] / (out["Car_Age"] + 1.0)
    out["Log_Mileage"] = np.log1p(out["Mileage_KM"])
    out["Is_Zero_KM"] = (out["Mileage_KM"] <= 1000).astype(int)
    out["Options_Count"] = (
        out["Automatic_Transmission"].astype(int)
        + out["Air_Conditioner"].astype(int)
        + out["Power_Steering"].astype(int)
        + out["Remote_Control"].astype(int)
    )
    return out


def build_feature_row(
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
    reference_year: int = REFERENCE_YEAR,
) -> pd.DataFrame:
    """Validate single-car inputs and return a 1-row feature DataFrame matching FEATURE_COLS."""
    make_clean = str(make).strip()
    model_clean = str(model).strip()
    city_clean = str(city).strip() or "Cairo"
    color_clean = str(color).strip() or "Silver"

    if not make_clean:
        raise ValueError("Car make must be a non-empty string.")
    if not model_clean:
        raise ValueError("Car model must be a non-empty string.")
    if not (MIN_YEAR <= int(year) <= MAX_YEAR):
        raise ValueError(f"Year must be between {MIN_YEAR} and {MAX_YEAR}, got {year}.")
    if int(mileage_km) < 0 or int(mileage_km) > MAX_MILEAGE_KM:
        raise ValueError(
            f"Mileage must be between 0 and {MAX_MILEAGE_KM:,} km, got {mileage_km}."
        )

    binary_flags = {
        "automatic": automatic,
        "ac": ac,
        "power_steering": power_steering,
        "remote_control": remote_control,
    }
    for name, val in binary_flags.items():
        if int(val) not in (0, 1):
            raise ValueError(f"Binary flag '{name}' must be 0 or 1, got {val}.")

    raw_df = pd.DataFrame(
        [
            {
                "Make": make_clean,
                "Model": model_clean,
                "Year": int(year),
                "Car_Age": max(0, int(reference_year) - int(year)),
                "Mileage_KM": int(mileage_km),
                "City": city_clean,
                "Color": color_clean,
                "Automatic_Transmission": int(automatic),
                "Air_Conditioner": int(ac),
                "Power_Steering": int(power_steering),
                "Remote_Control": int(remote_control),
            }
        ]
    )
    return add_domain_features(raw_df, reference_year=reference_year)[FEATURE_COLS]
