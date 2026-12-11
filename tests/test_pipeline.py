"""Unit and integration tests for Used Car Price Prediction pipeline and Flask Web App."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from clean_data import clean_hatla2ee_dataset
from features import FEATURE_COLS, add_domain_features, build_feature_row
from predict import predict_price, predict_prices_df
from web_app import app as flask_app

BASE_DIR = Path(__file__).resolve().parent.parent


class TestFeatures(unittest.TestCase):
    def test_add_domain_features_columns_and_values(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "Make": " Nissan ",
                    "Model": " Sunny ",
                    "Year": 2022,
                    "Mileage_KM": 500,
                    "City": "Cairo",
                    "Color": "Red",
                    "Automatic_Transmission": 1,
                    "Air_Conditioner": 1,
                    "Power_Steering": 1,
                    "Remote_Control": 0,
                }
            ]
        )
        feat = add_domain_features(raw, reference_year=2024)
        for col in FEATURE_COLS:
            self.assertIn(col, feat.columns)
        self.assertEqual(feat.loc[0, "Car_Age"], 2)
        self.assertEqual(feat.loc[0, "Make_Model"], "Nissan | Sunny")
        self.assertEqual(feat.loc[0, "Make_Era"], "Nissan | 2020")
        self.assertEqual(feat.loc[0, "Model_Era"], "Nissan | Sunny | 2022")
        self.assertEqual(feat.loc[0, "Is_Zero_KM"], 1)
        self.assertEqual(feat.loc[0, "Options_Count"], 3)
        self.assertAlmostEqual(feat.loc[0, "KM_Per_Year"], 500 / 3.0)

    def test_build_feature_row_validation(self) -> None:
        with self.assertRaises(ValueError):
            build_feature_row("", "Sunny", 2020, 50000)
        with self.assertRaises(ValueError):
            build_feature_row("Nissan", "Sunny", 1900, 50000)
        with self.assertRaises(ValueError):
            build_feature_row("Nissan", "Sunny", 2020, -10)
        with self.assertRaises(ValueError):
            build_feature_row("Nissan", "Sunny", 2020, 50000, automatic=2)


class TestCleaning(unittest.TestCase):
    def test_clean_hatla2ee_dataset_dedup_and_outliers(self) -> None:
        raw_df = pd.DataFrame(
            [
                {
                    "Item URL": "https://example.com/1",
                    "Name": "Nissan Sunny 2022",
                    "Price": "650,000 EGP",
                    "Mileage": "45,000 Km",
                    "Make": "Nissan",
                    "Model": "Sunny",
                    "City": "Cairo",
                    "Color": "Silver",
                    "Automatic Transmission": "Yes",
                    "Air Conditioner": "Yes",
                    "Power Steering": "Yes",
                    "Remote Control": "No",
                },
                {
                    "Item URL": "https://example.com/1",
                    "Name": "Nissan Sunny 2022",
                    "Price": "650,000 EGP",
                    "Mileage": "45,000 Km",
                    "Make": "Nissan",
                    "Model": "Sunny",
                    "City": "Cairo",
                    "Color": "Silver",
                    "Automatic Transmission": "Yes",
                    "Air Conditioner": "Yes",
                    "Power Steering": "Yes",
                    "Remote Control": "No",
                },
                {
                    "Item URL": "https://example.com/2",
                    "Name": "Nissan Sunny 2020",
                    "Price": "5,000 EGP",
                    "Mileage": "80,000 Km",
                    "Make": "Nissan",
                    "Model": "Sunny",
                    "City": "Giza",
                    "Color": "Black",
                    "Automatic Transmission": "Yes",
                    "Air Conditioner": "Yes",
                    "Power Steering": "No",
                    "Remote Control": "No",
                },
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            raw_path = Path(tmp) / "raw.csv"
            out_path = Path(tmp) / "cleaned.csv"
            raw_df.to_csv(raw_path, index=False)
            cleaned = clean_hatla2ee_dataset(raw_path, out_path)
            self.assertEqual(len(cleaned), 1)
            self.assertEqual(cleaned.loc[0, "Price_EGP"], 650000)
            self.assertEqual(cleaned.loc[0, "Mileage_KM"], 45000)
            self.assertEqual(cleaned.loc[0, "Year"], 2022)
            self.assertEqual(cleaned.loc[0, "Remote_Control"], 0)
            self.assertTrue(out_path.exists())


class TestInferenceAndWebApp(unittest.TestCase):
    def test_predict_price_and_batch(self) -> None:
        price = predict_price("Nissan", "Sunny", 2022, 65000, "Cairo", "Red", 1)
        self.assertGreater(price, 100_000)
        self.assertLess(price, 3_000_000)

        df = pd.read_csv(BASE_DIR / "hatla2ee_cleaned.csv").head(5)
        preds = predict_prices_df(df)
        self.assertEqual(len(preds), 5)
        self.assertTrue((preds > 0).all())

    def test_flask_web_app_routes(self) -> None:
        client = flask_app.test_client()
        r_home = client.get("/")
        self.assertEqual(r_home.status_code, 200)
        html = r_home.get_data(as_text=True)
        self.assertNotIn("guide.pdf", html)
        self.assertNotIn("أسئلة المناقشة", html)

        r_guide = client.get("/guide.pdf")
        self.assertEqual(r_guide.status_code, 404)

        r_meta = client.get("/api/metadata")
        self.assertEqual(r_meta.status_code, 200)
        meta = r_meta.get_json()
        self.assertIn("Nissan", meta["makes"])

        r_gal = client.get("/api/gallery")
        self.assertEqual(r_gal.status_code, 200)
        items = r_gal.get_json()["items"]
        self.assertGreaterEqual(len(items), 100)
        self.assertNotIn("image_url", items[0])

        r_pred = client.post(
            "/api/predict",
            json={"make": "Kia", "model": "Sportage", "year": 2021, "mileage_km": 70000},
        )
        self.assertEqual(r_pred.status_code, 200)
        pred_data = r_pred.get_json()
        self.assertGreater(pred_data["predicted_price_egp"], 500_000)
        self.assertIn("SUV", pred_data["segment_label"])
        self.assertNotIn("image_url", pred_data)

        r_bad = client.post("/api/predict", json={"make": "Kia"})
        self.assertEqual(r_bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
