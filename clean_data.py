"""
Data cleaning and preparation script for Used Car Price Prediction (Regression).

Selected dataset: hatla2ee_scraped_data.csv (Egyptian used car market, 2024).
Excluded datasets:
- BMW_Car_Sales_Classification.csv / car_dataset_clean.csv: Classification-oriented synthetic BMW-only data.
- Cars.csv: Older Egyptian market data with range-based mileage/engine strings.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from features import REFERENCE_YEAR

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_DATA_PATH = BASE_DIR / "hatla2ee_scraped_data.csv"
DEFAULT_OUTPUT_PATH = BASE_DIR / "hatla2ee_cleaned.csv"

MIN_REALISTIC_PRICE_EGP = 20_000
MAX_REALISTIC_MILEAGE_KM = 600_000


def clean_hatla2ee_dataset(raw_path: Path, output_path: Path) -> pd.DataFrame:
    """Load, deduplicate, parse, clean, and save the Hatla2ee used car dataset."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at: {raw_path}\n"
            "Pass --input <path_to_hatla2ee_scraped_data.csv> or use the pre-cleaned "
            f"dataset at: {DEFAULT_OUTPUT_PATH}"
        )

    df = pd.read_csv(raw_path)
    initial_rows = len(df)

    # 1. Remove duplicate listings (by unique listing URL)
    df = df.drop_duplicates(subset=["Item URL"]).copy()
    after_url_dedup = len(df)

    # 2. Parse numeric Price_EGP and Mileage_KM
    df["Price_EGP"] = pd.to_numeric(
        df["Price"]
        .astype(str)
        .str.replace("EGP", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip(),
        errors="coerce",
    )

    df["Mileage_KM"] = pd.to_numeric(
        df["Mileage"]
        .astype(str)
        .str.replace("Km", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip(),
        errors="coerce",
    )

    # 3. Extract manufacturing Year from Name and compute Car_Age
    df["Year"] = pd.to_numeric(
        df["Name"].astype(str).str.extract(r"\b(19\d{2}|20\d{2})\b")[0],
        errors="coerce",
    )

    # 4. Drop rows missing essential core fields (Price_EGP, Year, Mileage_KM)
    df = df.dropna(subset=["Price_EGP", "Year", "Mileage_KM"]).copy()
    after_dropna = len(df)

    # 5. Remove clear data-entry outliers/typos
    df = df[
        (df["Price_EGP"] >= MIN_REALISTIC_PRICE_EGP)
        & (df["Mileage_KM"] >= 0)
        & (df["Mileage_KM"] <= MAX_REALISTIC_MILEAGE_KM)
        & (df["Year"] <= REFERENCE_YEAR)
    ].copy()

    # Statistical typo filter: remove extreme price typos (e.g. down-payments or extra zeros)
    # using log-price z-score within each Make (for Makes with >= 10 listings)
    df["_log_price"] = np.log1p(df["Price_EGP"])
    make_stats = df.groupby("Make")["_log_price"].agg(["count", "median", "std"])
    df = df.join(make_stats, on="Make", suffixes=("", "_make"))
    valid_std = df["std"].fillna(0) > 0.15
    z_make = (df["_log_price"] - df["median"]).abs() / df["std"].where(valid_std, 1.0)
    is_make_typo = (df["count"] >= 10) & valid_std & (z_make > 2.8)
    df = df[~is_make_typo].drop(columns=["_log_price", "count", "median", "std"]).copy()
    after_outliers = len(df)

    # 6. Cast numeric types cleanly
    df["Year"] = df["Year"].astype(int)
    df["Car_Age"] = (REFERENCE_YEAR - df["Year"]).astype(int)
    df["Mileage_KM"] = df["Mileage_KM"].astype(int)
    df["Price_EGP"] = df["Price_EGP"].astype(int)

    # 7. Standardize categorical text columns
    for col in ["Make", "Model", "City", "Color"]:
        df[col] = df[col].astype(str).str.strip()

    # 8. Encode binary Yes/No columns as 1/0
    binary_col_map = {
        "Automatic Transmission": "Automatic_Transmission",
        "Air Conditioner": "Air_Conditioner",
        "Power Steering": "Power_Steering",
        "Remote Control": "Remote_Control",
    }
    for src_col, dst_col in binary_col_map.items():
        df[dst_col] = (df[src_col].astype(str).str.strip().str.lower() == "yes").astype(int)

    # 9. Select final modeling columns and drop any exact feature+price duplicates
    final_columns = [
        "Make",
        "Model",
        "Year",
        "Car_Age",
        "Mileage_KM",
        "City",
        "Color",
        "Automatic_Transmission",
        "Air_Conditioner",
        "Power_Steering",
        "Remote_Control",
        "Price_EGP",
    ]
    df_clean = df[final_columns].drop_duplicates().reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("=== Cleaning Summary ===")
    print(f"Initial raw rows:            {initial_rows:,}")
    print(f"After URL deduplication:     {after_url_dedup:,}")
    print(f"After dropping missing core: {after_dropna:,}")
    print(f"After outlier filtering:     {after_outliers:,}")
    print(f"Final clean unique rows:     {len(df_clean):,}")
    print(f"Remaining NaN values:        {int(df_clean.isna().sum().sum())}")
    print(f"Saved cleaned dataset to:    {output_path}")
    print("\n=== Numeric Summary ===")
    print(df_clean[["Year", "Car_Age", "Mileage_KM", "Price_EGP"]].describe().round(1))
    print("\n=== Categorical Cardinality ===")
    for col in ["Make", "Model", "City", "Color"]:
        print(f"  {col}: {df_clean[col].nunique()} unique values")

    return df_clean


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean Hatla2ee used car dataset.")
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW_DATA_PATH, help="Path to raw CSV")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Path to cleaned CSV")
    args = parser.parse_args()
    clean_hatla2ee_dataset(args.input, args.output)


if __name__ == "__main__":
    main()
