# G114 | MP107 — ATM Cash Demand Prediction

## Project Overview
This project is part of the SCSE3040 MLOps Mini Project. We are building an end-to-end machine learning pipeline to predict daily ATM cash withdrawals for Bhopal Cooperative Bank.

## Problem Statement
The bank needs to estimate the cash required at each ATM for the next day. Accurate predictions can help reduce cash shortages and avoid keeping unnecessary idle cash.

## Machine Learning Task
- **Task:** Regression
- **Target column:** `withdrawal_thousand_rs`
- **Evaluation metric:** Mean Absolute Error (MAE)
- **Dataset location:** Bhopal ATM cash demand dataset provided for MP107

## Group Details
- **Group ID:** G114
- **Problem ID:** MP107
- **Faculty:** Pulkit Dwivedi
- **Batch:** 40

## Team Members
| Enrollment Number | Name |
|---|---|
| S24CSEU0096 | UTKARSHSINGH |
| S24CSEU0170 | VarunSharma |
| S24CSEU0208 | MRIDULBISHT |

## The pipeline (what each file does)
| Step | File | What it does |
|---|---|---|
| 1. Data audit | `src/atm_prediction/data_audit.py` | Checks `train.csv` for the 7 kinds of data problem → `reports/audit_output_final.txt` |
| 2. Cleaning | `src/atm_prediction/cleaning.py` | Fixes the 3 problems found (Market distance in metres, 9 target typos, `atm_type` spellings) |
| 3. Training (v1) | `src/atm_prediction/train.py` | Trains 3 Random Forest settings, tracks them in MLflow, registers the best as version 1 `@champion` |
| 4. Monitoring (v2) | `src/atm_prediction/monitor.py` | PSI drift, v1 MAE per area, retrains v2, applies the 8% promotion rule → `reports/monitoring.json` |
| 5. Final prediction | `src/atm_prediction/predict_holdout.py` | `@champion` predicts `holdout_features.csv` → `predictions/holdout_predictions.csv` |
| API | `app/main.py` | FastAPI: `GET /health`, `POST /predict`, client rules, JSON logging |
| Tests | `tests/` | 17 pytest tests (API with TestClient + cleaning rules, no CSVs needed) |
| Container | `Dockerfile` | Image `mp107-api:1.0` |
| CI | `.github/workflows/ci.yml` | On every push: install, `pytest`, build Docker image |
| Kubernetes | `k8s/` | Deployment `mp107-api` (2 replicas, health probes) + Service `mp107-svc` (port 80 → 8000) |

All settings (paths, model settings, thresholds) are in `params.yaml`.

## Data problems found (`reports/findings.yaml`)
| Problem | Present? | Details |
|---|---|---|
| Leaking column | No | `train.csv` has no extra column compared with the holdout file |
| Unit mix-up | **Yes** | `distance_to_market_km` for `Market` was in metres (×1000) |
| Sentinel value | No | |
| Duplicate rows | No | |
| Stuck sensor | No | longest run of a repeated value is 3 rows |
| Target typos | **Yes** | 9 withdrawals typed 10× too big (all above 2000; real values stop at ~1031) |
| Spelling variants | **Yes** | `atm_type` had 19 spellings of 3 real types |

## Results
- **v1** (`rf_100_depth15`, trained on cleaned `train.csv`): validation MAE **45.28** thousand Rs.
- **Drift:** `nearby_shops` moved the most (PSI **5.19**; above 0.25 = big change). All other columns are below 0.1.
- **Worst served area:** Residential (v1 MAE 340.76 on `later.csv`).
- **v2** (trained on `train.csv` + first 70% of `later.csv`): MAE on the last 30% is **99.60 vs 202.58** for v1, 50.8% better (rule needs 8%). **Decision: promote**, so v2 is now `@champion` (version 2).

## Status
| Stage (handbook) | What it covers | Status |
|---|---|---|
| 1 | Repo, README, DVC, the seven data problems | ✅ Done |
| 2 | Cleaning, MLflow training (3 runs), `@champion`, tests | ✅ Done |
| 3 | API with client rules, Dockerfile, GitHub Actions, Kubernetes, JSON logging | ✅ Done |
| 4 | PSI, MAE per group, v2 retrain, promotion rule, holdout predictions | ✅ Done |

## How to reproduce
```bash
pip install -r requirements.txt
# put train.csv and later.csv from the project zip into data/raw/
# (DVC checks they are the right files:  dvc status)

python -m src.atm_prediction.data_audit        # Stage 1: find the data problems
python -m src.atm_prediction.train             # Stage 2: train v1, register @champion
python -m src.atm_prediction.monitor           # Stage 4: drift + retrain v2 + decision
python -m src.atm_prediction.predict_holdout   # Stage 4: final predictions
pytest                                         # run the tests
```

## Run the API
```bash
uvicorn app.main:app --reload                  # http://localhost:8000/docs

docker build -t mp107-api:1.0 .                # or with Docker
docker run -p 8000:8000 mp107-api:1.0
```

## Deploy on Kubernetes (e.g. Docker Desktop)
```bash
docker build -t mp107-api:1.0 .
kubectl apply -f k8s/
kubectl get pods                               # 2 pods, both Running
kubectl port-forward svc/mp107-svc 8080:80     # http://localhost:8080/docs
kubectl delete -f k8s/                         # remove it again
```
