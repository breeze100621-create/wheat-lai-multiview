"""Traditional (non-deep-learning) regression baseline on the same 5-fold protocol.

This is the check the literature says matters most: in LAI-type problems a
well-built PLSR / RandomForest on colour indices + texture often matches or
beats a CNN, and if that happens here the whole deep-learning comparison has to
be reframed.

Protocol is identical to the CNN: the same `data/splits/cv5/fold*/test.csv`
regions, out-of-fold aggregation over all 243 regions, and the same metrics.
Features are the per-region canopy descriptors from `prior_features.py`
(mean + SD over the four views of a region).

Hyper-parameters are selected on the fold's VALIDATION split only.
"""
import json

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from config import DATA_DIR, RUNS_DIR
from metrics import compute_metrics

FEATURE_FILE = DATA_DIR / "features" / "prior_region_features.csv"
SPLIT_ROOT = DATA_DIR / "splits" / "cv5"
OUT_DIR = RUNS_DIR / "baseline_sklearn"


def load_data():
    feats = pd.read_csv(FEATURE_FILE, index_col=0, encoding="utf-8-sig")
    labels = pd.read_csv(DATA_DIR / "labels" / "LAI_labels.csv", encoding="utf-8-sig")
    region_lai = labels.groupby("sample_id")["LAI"].first()
    meta = labels.groupby("sample_id").agg(
        group=("group", "first"), location=("location", "first"))
    table = feats.join(region_lai.rename("LAI")).join(meta)
    return table


def split_ids(fold):
    out = {}
    for name in ("train", "val", "test"):
        frame = pd.read_csv(SPLIT_ROOT / ("fold%d" % fold) / ("%s.csv" % name),
                            encoding="utf-8-sig")
        out[name] = sorted(frame["sample_id"].unique())
    return out


def make_model(kind, **kwargs):
    if kind == "ridge":
        return Ridge(alpha=kwargs.get("alpha", 10.0))
    if kind == "plsr":
        return PLSRegression(n_components=kwargs.get("n_components", 5), scale=False)
    if kind == "rf":
        return RandomForestRegressor(
            n_estimators=kwargs.get("n_estimators", 500),
            max_depth=kwargs.get("max_depth", None),
            min_samples_leaf=kwargs.get("min_samples_leaf", 1),
            random_state=kwargs.get("seed", 42), n_jobs=-1)
    if kind == "gbr":
        return GradientBoostingRegressor(
            n_estimators=kwargs.get("n_estimators", 300),
            learning_rate=kwargs.get("learning_rate", 0.05),
            max_depth=kwargs.get("max_depth", 3), random_state=kwargs.get("seed", 42))
    if kind == "svr":
        return SVR(C=kwargs.get("C", 10.0), gamma=kwargs.get("gamma", "scale"),
                   epsilon=kwargs.get("epsilon", 0.1))
    raise ValueError(kind)


# small grid per model family, selected on the fold's validation split
GRIDS = {
    "ridge": [{"alpha": a} for a in (0.1, 1, 10, 100, 1000)],
    "plsr": [{"n_components": n} for n in (2, 3, 5, 8, 12, 16)],
    "rf": [{"n_estimators": 500, "max_depth": d, "min_samples_leaf": m}
           for d in (None, 8, 16) for m in (1, 3, 5)],
    "gbr": [{"n_estimators": 300, "learning_rate": lr, "max_depth": d}
            for lr in (0.03, 0.05) for d in (2, 3, 4)],
    "svr": [{"C": c, "gamma": g, "epsilon": 0.1}
            for c in (1, 10, 100) for g in ("scale", 0.01)],
}


def fit_predict(kind, x_train, y_train, x_val, y_val, x_test):
    """Grid-search on the validation split, then refit on train+val and predict test."""
    best = None
    for params in GRIDS[kind]:
        model = make_model(kind, **params)
        model.fit(x_train, y_train)
        pred_val = np.asarray(model.predict(x_val)).ravel()
        rmse = float(np.sqrt(((pred_val - y_val) ** 2).mean()))
        if best is None or rmse < best[0]:
            best = (rmse, params)
    _, params = best
    model = make_model(kind, **params)
    model.fit(np.vstack([x_train, x_val]), np.concatenate([y_train, y_val]))
    pred_test = np.asarray(model.predict(x_test)).ravel()
    return pred_test, params


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = load_data()
    feature_cols = [c for c in table.columns if c not in ("LAI", "group", "location")]
    kinds = ["ridge", "plsr", "rf", "gbr", "svr"]

    rows = []
    for kind in kinds:
        per_fold = {}
        forecast = []
        chosen = []
        for fold in range(1, 6):
            ids = split_ids(fold)
            scaler = StandardScaler().fit(table.loc[ids["train"], feature_cols].to_numpy())
            # RandomForest / GBR do not need scaling but scaling is harmless
            x = {name: scaler.transform(table.loc[ids[name], feature_cols].to_numpy())
                 for name in ("train", "val", "test")}
            y = {name: table.loc[ids[name], "LAI"].to_numpy()
                 for name in ("train", "val", "test")}
            pred, params = fit_predict(kind, x["train"], y["train"],
                                       x["val"], y["val"], x["test"])
            chosen.append(params)
            frame = pd.DataFrame({
                "sample_id": ids["test"], "LAI": y["test"], "pred": pred,
                "location": table.loc[ids["test"], "location"].to_numpy(),
                "fold": fold})
            forecast.append(frame)
            per_fold[fold] = compute_metrics(y["test"], pred)
        oof = pd.concat(forecast, ignore_index=True).sort_values("sample_id")
        oof.to_csv(OUT_DIR / ("oof_%s.csv" % kind), index=False, encoding="utf-8-sig")
        overall = compute_metrics(oof["LAI"].to_numpy(), oof["pred"].to_numpy())
        loc = {k: compute_metrics(sub["LAI"].to_numpy(), sub["pred"].to_numpy())
               for k, sub in oof.groupby("location")}
        fold_r2 = [per_fold[k]["R2"] for k in sorted(per_fold)]
        rows.append({
            "model": kind, "oof_R2": overall["R2"], "oof_RMSE": overall["RMSE"],
            "oof_MAE": overall["MAE"], "oof_rRMSE": overall["rRMSE_pct"],
            "AL_R2": loc["AL"]["R2"], "YD_R2": loc["YD"]["R2"],
            "fold_R2_mean": float(np.mean(fold_r2)),
            "fold_R2_sd": float(np.std(fold_r2, ddof=1)),
            "params": chosen[0],
        })
        print("%-6s OOF R2=%.4f RMSE=%.4f MAE=%.4f | AL %.4f YD %.4f | fold %.4f+-%.4f"
              % (kind, overall["R2"], overall["RMSE"], overall["MAE"],
                 loc["AL"]["R2"], loc["YD"]["R2"], np.mean(fold_r2), np.std(fold_r2, ddof=1)))

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "summary_sklearn.csv", index=False, encoding="utf-8-sig")
    with open(OUT_DIR / "summary_sklearn.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2, ensure_ascii=False)
    print("\nCNN reference (same 243-region OOF):")
    for name in ("cv_resnet18", "cv_effb2"):
        with open(RUNS_DIR / name / "metrics_oof.json", "r", encoding="utf-8-sig") as fh:
            d = json.load(fh)
        print("  %-12s R2=%.4f RMSE=%.4f  AL %.4f YD %.4f"
              % (name, d["oof"]["R2"], d["oof"]["RMSE"],
                 d["oof_per_location"]["AL"]["R2"], d["oof_per_location"]["YD"]["R2"]))
    print("\nsaved -> %s" % OUT_DIR)


if __name__ == "__main__":
    main()
