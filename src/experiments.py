"""Runs every model x feature-set combination once and caches the results in outputs/,
so the notebook can rebuild all tables and figures quickly. Delete outputs/cache to
re-estimate from scratch (about 10 minutes on Colab)."""
import pandas as pd

from . import config as C
from . import models as M

CACHE = C.OUT / "cache"
CACHE.mkdir(exist_ok=True)

MODEL_ORDER = ["OLS", "Ridge", "RandomForest", "XGBoost", "NeuralNet"]


def _paths(model_name, set_name):
    stem = CACHE / f"{model_name}__{set_name}"
    return {k: stem.with_name(f"{stem.name}__{k}.csv") for k in ("preds", "log", "importances")}


def run_one(panel, features, model_name, set_name, refresh=False):
    """Estimate (or load from the CSV cache) one model on one feature set."""
    paths = _paths(model_name, set_name)
    if paths["preds"].exists() and not refresh:
        preds = pd.read_csv(paths["preds"], parse_dates=["date"]).set_index(["date", "ticker"])["pred"]
        log = pd.read_csv(paths["log"]) if paths["log"].exists() else None
        imp = pd.read_csv(paths["importances"], index_col=0, parse_dates=True) \
            if paths["importances"].exists() else None
        return dict(preds=preds.rename(model_name), log=log, importances=imp)
    preds, log, imp = M.walk_forward(panel, features, model_name)
    preds.rename("pred").rename_axis(["date", "ticker"]).to_csv(paths["preds"])
    if log is not None and len(log):
        log.to_csv(paths["log"], index=False)
    if imp is not None and len(imp):
        imp.to_csv(paths["importances"])
    return dict(preds=preds, log=log, importances=imp)


def run_grid(panel, feature_sets, models=MODEL_ORDER, refresh=False, verbose=True):
    """Returns {(model, set): {'preds', 'log', 'importances'}}."""
    results = {}
    for m in models:
        for s, feats in feature_sets.items():
            results[(m, s)] = run_one(panel, feats, m, s, refresh)
            if verbose:
                print(f"done: {m:12s} {s}")
    return results
