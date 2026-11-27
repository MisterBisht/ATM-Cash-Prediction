"""Small helpers shared by train.py, monitor.py and predict_holdout.py."""
import hashlib

import numpy as np
import yaml


def load_params(path="params.yaml"):
    # All settings (paths, model configs, thresholds) live in params.yaml
    with open(path, "r") as f:
        return yaml.safe_load(f)


def file_sha256(path):
    # Fingerprint of the ORIGINAL data file, logged in every MLflow run
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def psi(expected, actual, bins=10):
    """
    Population Stability Index: how much a column's distribution moved.
      < 0.1 : no real change     0.1-0.25 : some change     > 0.25 : big change

    1. Cut the OLD data (train) into 10 bins with the same number of rows each
    2. Count what share of OLD and NEW rows falls in each bin
    3. PSI = sum over bins of (new% - old%) * ln(new% / old%)
    """
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf      # catch values outside train's range

    old_pct = np.histogram(expected, edges)[0] / len(expected)
    new_pct = np.histogram(actual, edges)[0] / len(actual)

    # avoid log(0) when a bin is empty
    old_pct = np.clip(old_pct, 1e-6, None)
    new_pct = np.clip(new_pct, 1e-6, None)

    return float(np.sum((new_pct - old_pct) * np.log(new_pct / old_pct)))
