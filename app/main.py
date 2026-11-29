import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"
model = joblib.load(MODEL_PATH)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cards_attached: int = Field(..., ge=100)
    working_hours: float = Field(..., le=20)
    biometric_failures: int
    temp_c: float
    stock_kg_morning: float
    days_to_month_end: int
    shop_area: str
    block: str


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        prediction = getattr(record, "prediction", None)
        if prediction is not None:
            payload["prediction"] = prediction
        return json.dumps(payload, separators=(",", ":"))


logger = logging.getLogger("mp031.api")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)

app = FastAPI(title="MP031 Ration Distribution API")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictRequest) -> dict[str, float]:
    features = pd.DataFrame([request.model_dump()])
    prediction = float(model.predict(features)[0])
    logger.info("prediction_completed", extra={"prediction": prediction})
    return {"prediction": prediction}
