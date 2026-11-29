
import pandas as pd


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean records and retain only features available to the prediction API."""
    df = df.copy().drop_duplicates()

    df["stock_kg_morning"] = pd.to_numeric(
        df["stock_kg_morning"], errors="coerce"
    ).astype(float)
    north = df["block"].eq("Block North")
    df.loc[north, "stock_kg_morning"] /= 1000

    df["cards_attached"] = pd.to_numeric(
        df["cards_attached"], errors="coerce"
    ).astype(float)
    df.loc[df["cards_attached"].eq(-999), "cards_attached"] = float("nan")

    dates = pd.to_datetime(df["date"], errors="coerce")
    stuck = (
        df["biometric_failures"].eq(64)
        & dates.between("2026-03-30", "2026-04-17")
    )
    df.loc[stuck, "biometric_failures"] = float("nan")

    return df.drop(columns=["date", "record_id"], errors="ignore")
