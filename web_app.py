"""
Flask Web Server for AutoValue Egypt (Used Car Price Regression).
Serves the interactive valuation studio, models & segments directory, model comparison, and analytics charts.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from flask import Flask, jsonify, render_template, request, send_from_directory
import pandas as pd

from predict import MODEL_PATH, load_artifact, predict_price

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "hatla2ee_cleaned.csv"
RESULTS_PATH = BASE_DIR / "model_comparison.csv"
PLOTS_DIR = BASE_DIR / "plots"

LUXURY_MAKES = {
    "Mercedes", "BMW", "Porsche", "Audi", "Lexus", "Land Rover", "Jaguar", "Volvo", "Maserati"
}
SUV_KEYWORDS = (
    "sportage", "tucson", "tiguan", "cayenne", "range rover", "qashqai", "kuga",
    "x3", "x5", "glc", "g class", "captiva", "ix35", "kadjar", "duster", "compass",
    "grand cherokee", "pajero", "fortuner", "cx", "rav", "cr-v", "x-trail",
    "3008", "5008", "2008", "tiggo", "kodiaq", "zs", "rush", "juke", "ecosport",
    "terios", "crv", "rx", "lx", "x1", "x4", "x6", "q3", "q5", "q7", "glk", "gla",
)
HATCHBACK_KEYWORDS = (
    "picanto", "swift", "alto", "ibiza", "golf", "punto", "yaris", "i10", "spark",
    "sandero", "clio", "208", "308", "corsa", "fabia", "leon", "march", "tiida",
    "getz", "i20", "uno", "panda", "polo", "a1", "a3", "116", "118",
)
FAMILY_KEYWORDS = ("carens", "matrix", "ertiga", "avanza", "innova", "touran", "zafira", "jogger")

app = Flask(__name__, template_folder=".", static_folder="static")
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0


@lru_cache(maxsize=1)
def get_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def classify_segment(make: str, model: str) -> str:
    """Return a clean Arabic category/segment label based on Make and Model."""
    model_l = model.strip().lower()
    if any(kw in model_l for kw in SUV_KEYWORDS):
        return "SUV وكروس أوفر"
    if make.strip() in LUXURY_MAKES:
        return "سيارات فاخرة"
    if any(kw in model_l for kw in FAMILY_KEYWORDS):
        return "عائلية"
    if any(kw in model_l for kw in HATCHBACK_KEYWORDS):
        return "هاتشباك"
    return "سيدان"


@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/plots/<path:filename>")
def serve_plot(filename: str):
    return send_from_directory(PLOTS_DIR, filename)


@app.get("/api/metadata")
def api_metadata():
    df = get_dataset()
    artifact = load_artifact(str(MODEL_PATH))
    comparison = pd.read_csv(RESULTS_PATH).to_dict(orient="records") if RESULTS_PATH.exists() else []

    makes = sorted(df["Make"].unique().tolist())
    make_models = {mk: sorted(grp["Model"].unique().tolist()) for mk, grp in df.groupby("Make")}

    return jsonify(
        {
            "stats": {
                "clean_rows": int(len(df)),
                "makes_count": int(df["Make"].nunique()),
                "models_count": int(df["Model"].nunique()),
                "min_year": int(df["Year"].min()),
                "max_year": int(df["Year"].max()),
            },
            "artifact": {
                "model_name": artifact.get("model_name"),
                "cv_r2_mean": artifact.get("cv_r2_mean"),
                "test_r2": artifact.get("test_r2"),
                "test_log_r2": artifact.get("test_log_r2"),
                "test_mae": artifact.get("test_mae"),
                "test_rmse": artifact.get("test_rmse"),
            },
            "makes": makes,
            "make_models": make_models,
            "cities": sorted(df["City"].unique().tolist()),
            "colors": sorted(df["Color"].unique().tolist()),
            "comparison": comparison,
        }
    )


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True) or {}
    required = ["make", "model", "year", "mileage_km"]
    missing = [k for k in required if k not in payload or payload[k] in ("", None)]
    if missing:
        return jsonify({"error": f"حقول مطلوبة ناقصة: {', '.join(missing)}"}), 400

    try:
        make = str(payload["make"]).strip()
        model = str(payload["model"]).strip()
        year = int(payload["year"])
        mileage_km = int(payload["mileage_km"])
        city = str(payload.get("city", "Cairo")).strip()
        color = str(payload.get("color", "Silver")).strip()
        automatic = int(payload.get("automatic", 1))
        ac = int(payload.get("ac", 1))
        power_steering = int(payload.get("power_steering", 1))
        remote_control = int(payload.get("remote_control", 1))

        pred = predict_price(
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
        )
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400

    df = get_dataset()
    subset = df[(df["Make"] == make) & (df["Model"] == model)]
    market_count = int(len(subset))
    market_median = int(round(subset["Price_EGP"].median(), 0)) if market_count > 0 else None
    segment_label = f"فئة {classify_segment(make, model)}"

    return jsonify(
        {
            "predicted_price_egp": int(pred),
            "price_range_low": int(round(pred * 0.88, -2)),
            "price_range_high": int(round(pred * 1.12, -2)),
            "segment_label": segment_label,
            "market_count": market_count,
            "market_median_egp": market_median,
        }
    )


@app.get("/api/gallery")
def api_gallery():
    """Return photo-free directory of popular car models by name, segment, and market stats."""
    df = get_dataset()
    grouped = (
        df.groupby(["Make", "Model"])
        .agg(
            listings_count=("Price_EGP", "count"),
            median_price_egp=("Price_EGP", "median"),
            min_year=("Year", "min"),
            max_year=("Year", "max"),
            median_year=("Year", "median"),
            median_km=("Mileage_KM", "median"),
            auto_mean=("Automatic_Transmission", "mean"),
        )
        .sort_values("listings_count", ascending=False)
        .head(150)
        .reset_index()
    )

    items = []
    for _, row in grouped.iterrows():
        make = str(row["Make"])
        model = str(row["Model"])
        segment = classify_segment(make, model)
        median_km = int(round(float(row["median_km"]), -3))

        items.append(
            {
                "make": make,
                "model": model,
                "segment": segment,
                "listings_count": int(row["listings_count"]),
                "median_price_egp": int(round(float(row["median_price_egp"]), 0)),
                "min_year": int(row["min_year"]),
                "max_year": int(row["max_year"]),
                "preset": {
                    "make": make,
                    "model": model,
                    "year": int(round(float(row["median_year"]))),
                    "mileage": min(max(median_km, 0), 300000),
                    "city": "Cairo",
                    "color": "Silver",
                    "auto": bool(float(row["auto_mean"]) >= 0.5),
                },
            }
        )

    return jsonify({"items": items})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AutoValue Egypt Flask Web App")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
