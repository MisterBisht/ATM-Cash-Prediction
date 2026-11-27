"""
Stage 2 - Train model v1.

1. Load train.csv and clean it
2. Split by date: first 80% to train, last 20% to validate
3. Train 3 Random Forest settings (from params.yaml), each one an MLflow run
4. Register the best one (lowest MAE) as version 1 with alias @champion
5. Save it to models/model.joblib so the API can load it

Run from the repo root:  python -m src.atm_prediction.train
"""
import joblib
import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import mean_absolute_error

from src.atm_prediction.cleaning import clean_train
from src.atm_prediction.model import build_pipeline, split_data, log_model
from src.atm_prediction.utils import file_sha256, load_params


params = load_params()
train_path = params["data"]["train_path"]

data_sha256 = file_sha256(train_path)   # hash of the ORIGINAL file

df = clean_train(pd.read_csv(train_path))
X_train, X_valid, y_train, y_valid = split_data(
    df, test_size=params["data"]["test_size"]
)

mlflow.set_tracking_uri(params["tracking"]["uri"])
mlflow.set_experiment(params["experiment"]["name"])

results = []

for config in params["model"]["configurations"]:
    config = config.copy()
    config_name = config.pop("name")
    print(f"\nTraining: {config_name}")

    pipeline = build_pipeline(config, random_state=params["data"]["random_state"])

    with mlflow.start_run(run_name=config_name) as run:
        mlflow.log_param("model_type", params["model"]["type"])
        mlflow.log_param("configuration", config_name)
        mlflow.log_params(config)
        mlflow.log_param("data_sha256", data_sha256)

        pipeline.fit(X_train, y_train)
        mae = mean_absolute_error(y_valid, pipeline.predict(X_valid))
        mlflow.log_metric("validation_mae", mae)

        model_uri = log_model(pipeline)

        results.append({"run_id": run.info.run_id, "name": config_name,
                        "mae": mae, "pipeline": pipeline, "uri": model_uri})
        print("Validation MAE:", round(mae, 2))


# Pick the configuration with the lowest MAE
best = min(results, key=lambda r: r["mae"])
print(f"\nBest: {best['name']}  MAE={best['mae']:.2f}  run_id={best['run_id']}")

# Register it (this becomes version 1 = v1) and call it @champion
model_name = params["tracking"]["registered_model_name"]
version = mlflow.register_model(best["uri"], model_name).version
MlflowClient().set_registered_model_alias(model_name, "champion", version)
print(f"Registered {model_name} version {version} as @champion")

# Copy of the champion for the API / Docker image
joblib.dump(best["pipeline"], params["model"]["serving_path"])
print("Saved", params["model"]["serving_path"])
