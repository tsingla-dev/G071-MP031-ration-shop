import hashlib
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error

from src.mp031.cleaning import clean_data
from src.mp031.modeling import MODEL_NAME, ROOT, build_pipeline
from src.mp031.monitoring import calculate_psi


with (ROOT / "params.yaml").open() as params_file:
    PARAMS = yaml.safe_load(params_file)


def run_stage4():
    train_path = ROOT / PARAMS["data"]["train"]
    later_path = ROOT / PARAMS["data"]["later"]
    holdout_path = ROOT / PARAMS["data"]["holdout"]
    target = PARAMS["model"]["target"]
    data_hash = hashlib.sha256(train_path.read_bytes()).hexdigest()

    train_raw = pd.read_csv(train_path)
    later_raw = pd.read_csv(later_path)
    later_raw["date"] = pd.to_datetime(later_raw["date"])
    later_raw = later_raw.sort_values("date", kind="stable").reset_index(drop=True)

    train = clean_data(train_raw)
    later = clean_data(later_raw)
    numeric_features = [
        "cards_attached",
        "working_hours",
        "biometric_failures",
        "temp_c",
        "stock_kg_morning",
        "days_to_month_end",
    ]
    psi = {
        column: calculate_psi(train[column], later[column], bins=10)
        for column in numeric_features
    }

    client = MlflowClient()
    v1 = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/1")
    later_X = later.drop(columns=[target])
    later_scored = later.assign(prediction=v1.predict(later_X))
    mae_by_group = {
        str(block): float(mean_absolute_error(group[target], group["prediction"]))
        for block, group in later_scored.groupby("block")
    }
    worst_group = max(mae_by_group, key=mae_by_group.get)

    split = int(len(later_raw) * 0.70)
    first_70 = clean_data(later_raw.iloc[:split].copy())
    last_30 = clean_data(later_raw.iloc[split:].copy())
    combined_train = pd.concat([train, first_70], ignore_index=True)
    X_train = combined_train.drop(columns=[target])
    y_train = combined_train[target]
    X_check = last_30.drop(columns=[target])
    y_check = last_30[target]

    v1_mae = float(mean_absolute_error(y_check, v1.predict(X_check)))
    v2 = build_pipeline(X_train, depth=None, trees=200)
    v2.fit(X_train, y_train)
    v2_mae = float(mean_absolute_error(y_check, v2.predict(X_check)))
    improvement = (v1_mae - v2_mae) / v1_mae if v1_mae else 0.0
    promote = improvement >= 0.08

    mlflow.set_tracking_uri(PARAMS["mlflow"]["tracking_uri"])
    mlflow.set_experiment(PARAMS["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name="v2_retrained") as run:
        mlflow.log_param("data_sha256", data_hash)
        mlflow.log_param("max_depth", "None")
        mlflow.log_param("n_estimators", 200)
        mlflow.log_param("training_rows", len(combined_train))
        mlflow.log_metric("mae", v2_mae)
        mlflow.log_metric("v1_mae_last_30", v1_mae)
        mlflow.log_metric("v2_mae_last_30", v2_mae)
        mlflow.log_metric("improvement_fraction", improvement)
        for column, score in psi.items():
            mlflow.log_metric(f"psi_{column}", score)
        for block, score in mae_by_group.items():
            mlflow.log_metric(f"mae_{block.lower().replace(' ', '_')}", score)
        mlflow.sklearn.log_model(
            v2, name="model", registered_model_name=MODEL_NAME
        )
        v2_run_id = run.info.run_id

    if promote:
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        matching = [version for version in versions if version.run_id == v2_run_id]
        if len(matching) != 1:
            raise RuntimeError("Could not uniquely identify the registered v2 model")
        client.set_registered_model_alias(
            MODEL_NAME, "champion", matching[0].version
        )

    champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion, models_dir / "model.joblib")

    holdout_raw = pd.read_csv(holdout_path)
    predictions = champion.predict(clean_data(holdout_raw))
    prediction_path = ROOT / "predictions" / "holdout_predictions.csv"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"record_id": holdout_raw["record_id"], "prediction": predictions}
    ).to_csv(prediction_path, index=False)

    model_v1 = client.get_model_version(MODEL_NAME, "1")
    champion_version = client.get_model_version_by_alias(
        MODEL_NAME, "champion"
    ).version
    for findings_path in (
        ROOT / "findings.yaml",
        ROOT / "reports" / "findings.yaml",
    ):
        findings = yaml.safe_load(findings_path.read_text())
        findings["tracking"].update(
            {
                "experiment_name": PARAMS["mlflow"]["experiment_name"],
                "best_run_id": model_v1.run_id,
                "registered_model_name": MODEL_NAME,
                "champion_version": int(champion_version),
            }
        )
        monitoring = findings["monitoring"]
        monitoring["psi"].update(psi)
        monitoring["most_drifted_feature"] = max(psi, key=psi.get)
        monitoring["mae_by_group"].update(mae_by_group)
        monitoring["worst_served_group"] = worst_group
        monitoring["mae_v1_on_check"] = v1_mae
        monitoring["mae_v2_on_check"] = v2_mae
        monitoring["decision"] = "promote" if promote else "keep"
        findings_path.write_text(yaml.safe_dump(findings, sort_keys=False))

    report = {
        "psi": psi,
        "most_drifted_feature": max(psi, key=psi.get),
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_group,
        "mae_v1_on_check": v1_mae,
        "mae_v2_on_check": v2_mae,
        "improvement_fraction": improvement,
        "decision": "promote" if promote else "keep",
        "champion_version": int(champion_version),
    }
    report_path = ROOT / "reports" / "drift_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"v2_run_id={v2_run_id}")
    print(f"holdout_rows={len(predictions)} prediction_file={prediction_path}")


if __name__ == "__main__":
    run_stage4()
