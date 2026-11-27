"""
Stage 4 - Monitoring and retraining (PROBLEM.md section 7).

later.csv arrived two months after v1 went live. We answer 4 questions:

1. Drift:   PSI of every numeric column, cleaned train.csv vs later.csv
2. Groups:  v1's MAE on later.csv for each area -> which area is served worst?
3. Retrain: v2 = trained on cleaned train.csv + FIRST 70% of later.csv (by date)
            compare v1 and v2 on the LAST 30% of later.csv
4. Rule:    promote v2 only if its MAE is at least 8% lower than v1's

Results are printed and saved to reports/monitoring.json.
Run from the repo root:  python -m src.atm_prediction.monitor
"""
import json

import joblib
import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import mean_absolute_error

from src.atm_prediction.cleaning import clean_later, clean_train
from src.atm_prediction.model import (FEATURE_COLUMNS, NUMERIC_FEATURES,
                                      build_pipeline, log_model)
from src.atm_prediction.utils import file_sha256, load_params, psi

TARGET = "withdrawal_thousand_rs"


params = load_params()
mon = params["monitoring"]
model_name = params["tracking"]["registered_model_name"]

train = clean_train(pd.read_csv(params["data"]["train_path"]))
later = clean_later(pd.read_csv(params["data"]["later_path"]))

mlflow.set_tracking_uri(params["tracking"]["uri"])
mlflow.set_experiment(params["experiment"]["name"])
client = MlflowClient()

# v1 = version 1 in the MLflow registry
v1 = mlflow.sklearn.load_model(f"models:/{model_name}/1")


# ---------- 1. Drift (PSI per numeric column) ----------
psi_values = {
    col: round(psi(train[col], later[col], bins=mon["psi_bins"]), 4)
    for col in NUMERIC_FEATURES
}
most_drifted = max(psi_values, key=psi_values.get)

print("PSI (train vs later):")
for col, value in psi_values.items():
    print(f"  {col:24s} {value}")
print("Most drifted feature:", most_drifted)


# ---------- 2. v1's MAE on later.csv per area ----------
later["v1_pred"] = v1.predict(later[FEATURE_COLUMNS])
mae_by_group = {
    area: round(mean_absolute_error(rows[TARGET], rows["v1_pred"]), 2)
    for area, rows in later.groupby("area")
}
worst_group = max(mae_by_group, key=mae_by_group.get)

print("\nv1 MAE on later.csv by area:", mae_by_group)
print("Worst served group:", worst_group)


# ---------- 3. Retrain v2 and compare on the last 30% ----------
later = later.sort_values("date").reset_index(drop=True)
cut = int(len(later) * mon["later_train_fraction"])
later_first, later_check = later.iloc[:cut], later.iloc[cut:]

v2_data = pd.concat([train, later_first], ignore_index=True)

# v2 uses the same settings as the champion v1 run
v1_run_id = client.get_model_version(model_name, "1").run_id
v1_params = client.get_run(v1_run_id).data.params
v2_settings = {
    "n_estimators": int(v1_params["n_estimators"]),
    "max_depth": int(v1_params["max_depth"]),
    "min_samples_split": int(v1_params["min_samples_split"]),
}
v2 = build_pipeline(v2_settings, random_state=params["data"]["random_state"])

mae_v1 = mean_absolute_error(later_check[TARGET], v1.predict(later_check[FEATURE_COLUMNS]))

with mlflow.start_run(run_name="v2_retrain_train_plus_later70"):
    mlflow.log_params(v2_settings)
    mlflow.log_param("data_sha256", file_sha256(params["data"]["train_path"]))
    mlflow.log_param("trained_on", "train.csv + first 70% of later.csv")

    v2.fit(v2_data[FEATURE_COLUMNS], v2_data[TARGET])
    mae_v2 = mean_absolute_error(later_check[TARGET], v2.predict(later_check[FEATURE_COLUMNS]))

    mlflow.log_metric("mae_v1_on_check", mae_v1)
    mlflow.log_metric("mae_v2_on_check", mae_v2)
    v2_uri = log_model(v2)

# v2 is always registered (version 2); only the alias decides who serves
v2_version = mlflow.register_model(v2_uri, model_name).version

print(f"\nMAE on last 30% of later.csv:  v1={mae_v1:.2f}  v2={mae_v2:.2f}")


# ---------- 4. The client's promotion rule ----------
improvement = (mae_v1 - mae_v2) / mae_v1
if improvement >= mon["min_improvement"]:
    decision = "promote"
    client.set_registered_model_alias(model_name, "champion", v2_version)
    joblib.dump(v2, params["model"]["serving_path"])   # the API now serves v2
else:
    decision = "keep"

print(f"v2 is {improvement:.1%} better (needs {mon['min_improvement']:.0%}) -> {decision}")


results = {
    "psi": psi_values,
    "most_drifted_feature": most_drifted,
    "mae_by_group": mae_by_group,
    "worst_served_group": worst_group,
    "mae_v1_on_check": round(mae_v1, 2),
    "mae_v2_on_check": round(mae_v2, 2),
    "improvement": round(improvement, 4),
    "decision": decision,
    "v2_version": int(v2_version),
}
with open("reports/monitoring.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved reports/monitoring.json")
