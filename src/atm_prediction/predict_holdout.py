"""
Stage 4 - Final prediction (PROBLEM.md section 8).

Load the @champion model from the MLflow registry and predict every row of
holdout_features.csv. Output: predictions/holdout_predictions.csv with
exactly two columns: record_id, prediction.

Run from the repo root:  python -m src.atm_prediction.predict_holdout
"""
import os

import mlflow
import pandas as pd

from src.atm_prediction.cleaning import clean_later
from src.atm_prediction.model import FEATURE_COLUMNS
from src.atm_prediction.utils import load_params

params = load_params()
mlflow.set_tracking_uri(params["tracking"]["uri"])

model_name = params["tracking"]["registered_model_name"]
champion = mlflow.sklearn.load_model(f"models:/{model_name}@champion")

# holdout is clean like later.csv; clean_later only standardises atm_type
holdout = clean_later(pd.read_csv(params["data"]["holdout_path"]))

predictions = pd.DataFrame({
    "record_id": holdout["record_id"],
    "prediction": champion.predict(holdout[FEATURE_COLUMNS]).round(2),
})

out = params["prediction"]["output_path"]
os.makedirs(os.path.dirname(out), exist_ok=True)
predictions.to_csv(out, index=False)
print(f"Saved {len(predictions)} predictions to {out}")
