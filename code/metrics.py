"""Regression metrics used for validation and test reporting."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan")
    mean_obs = float(np.mean(y_true))
    rrmse = float(rmse / mean_obs * 100.0) if mean_obs else float("nan")
    if np.std(y_true) > 1e-12 and np.std(y_pred) > 1e-12:
        pearson = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        pearson = float("nan")
    bias = float(np.mean(y_pred - y_true))
    return {
        "n": int(len(y_true)),
        "R2": r2,
        "RMSE": rmse,
        "MAE": mae,
        "rRMSE_pct": rrmse,
        "pearson_r": pearson,
        "bias": bias,
    }
