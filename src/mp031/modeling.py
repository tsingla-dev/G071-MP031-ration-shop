
import hashlib
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.mp031.cleaning import clean_data


ROOT = Path(__file__).resolve().parents[2]
with (ROOT / "params.yaml").open() as params_file:
    PARAMS = yaml.safe_load(params_file)

TRAIN_PATH = ROOT / PARAMS["data"]["train"]
TARGET = PARAMS["model"]["target"]
MODEL_NAME = PARAMS["mlflow"]["registered_model_name"]

mlflow.set_tracking_uri(PARAMS["mlflow"]["tracking_uri"])
mlflow.set_experiment(PARAMS["mlflow"]["experiment_name"])


def build_pipeline(X, depth, trees):
    categorical = X.select_dtypes(include=["object", "string"]).columns.tolist()
    numerical = X.columns.difference(categorical).tolist()
    preprocessing = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                numerical,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=trees,
                    max_depth=depth,
                    random_state=PARAMS["model"]["random_state"],
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_v1():
    original = pd.read_csv(TRAIN_PATH)
    data_hash = hashlib.sha256(TRAIN_PATH.read_bytes()).hexdigest()
    data = clean_data(original)
    X = data.drop(columns=[TARGET])
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=PARAMS["model"]["test_size"],
        random_state=PARAMS["model"]["random_state"],
    )

    candidates = [(5, 100), (10, 150), (None, 200)]
    best_mae = float("inf")
    best_model = None
    best_run_id = None

    for depth, trees in candidates:
        model = build_pipeline(X_train, depth, trees)
        model.fit(X_train, y_train)
        mae = mean_absolute_error(y_test, model.predict(X_test))
        with mlflow.start_run(run_name=f"v1_depth_{depth}_trees_{trees}") as run:
            mlflow.log_param("max_depth", str(depth))
            mlflow.log_param("n_estimators", trees)
            mlflow.log_param("data_sha256", data_hash)
            mlflow.log_metric("mae", mae)
            mlflow.sklearn.log_model(model, name="model")
            print(f"run_id={run.info.run_id} max_depth={depth} trees={trees} mae={mae:.4f}")
            if mae < best_mae:
                best_mae = mae
                best_model = model
                best_run_id = run.info.run_id

    if best_model is None or best_run_id is None:
        raise RuntimeError("No v1 model was trained")

    client = MlflowClient()
    if any(item.name == MODEL_NAME for item in client.search_registered_models()):
        raise RuntimeError(
            f"Registered model {MODEL_NAME!r} already exists; refusing to "
            "create an unexpected model version."
        )
    version = mlflow.register_model(f"runs:/{best_run_id}/model", MODEL_NAME)
    client.set_registered_model_alias(MODEL_NAME, "champion", version.version)
    print(
        f"best_run_id={best_run_id} best_mae={best_mae:.4f} "
        f"registered_model={MODEL_NAME} version={version.version}"
    )
    return best_model, best_run_id, version.version


if __name__ == "__main__":
    train_v1()
