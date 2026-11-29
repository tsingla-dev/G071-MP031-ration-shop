import pandas as pd

from src.mp031.cleaning import clean_data


def test_clean_data_repairs_known_data_issues_and_keeps_api_features():
    rows = [
        {
            "record_id": "a",
            "date": "2026-03-30",
            "cards_attached": -999,
            "working_hours": 8,
            "biometric_failures": 64,
            "temp_c": 25.0,
            "stock_kg_morning": 200000,
            "days_to_month_end": 10,
            "shop_area": "urban",
            "block": "Block North",
            "grain_kg": 1000.0,
        },
        {
            "record_id": "b",
            "date": "2026-04-18",
            "cards_attached": 1000,
            "working_hours": 8,
            "biometric_failures": 20,
            "temp_c": 25.0,
            "stock_kg_morning": 200000,
            "days_to_month_end": 10,
            "shop_area": "rural",
            "block": "Block North",
            "grain_kg": 1000.0,
        },
    ]
    frame = pd.DataFrame(rows + [rows[1]])

    cleaned = clean_data(frame)

    assert len(cleaned) == 2
    assert pd.isna(cleaned.loc[0, "cards_attached"])
    assert pd.isna(cleaned.loc[0, "biometric_failures"])
    assert cleaned.loc[1, "stock_kg_morning"] == 200
    assert "date" not in cleaned.columns
    assert "record_id" not in cleaned.columns
