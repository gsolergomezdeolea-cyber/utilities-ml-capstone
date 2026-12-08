"""Models and the walk-forward (expanding window) estimation scheme.

At the start of each calendar year in the out-of-sample period:
1. Training data = every stock-month whose target was already realised.
2. Hyperparameters are chosen on the last VALID_MONTHS of that window (a time-ordered
   validation split, never shuffled), maximising the mean monthly rank IC.
3. The model is refitted on the full window with the chosen hyperparameters and
   predicts each month of the following year.
No information from the prediction year enters estimation or tuning.
"""
import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from . import config as C

warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# Model zoo: name -> (constructor, hyperparameter grid)
# ---------------------------------------------------------------------------
class MLPEnsemble:
    """Average of several small feed-forward networks trained with different seeds.
    Averaging reduces the variance from random initialisation (as in Gu, Kelly and Xiu)."""

    def __init__(self, hidden=(32, 16, 8), alpha=1e-3, n_seeds=5):
        self.hidden, self.alpha, self.n_seeds = hidden, alpha, n_seeds

    def fit(self, X, y):
        self.nets_ = [make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=self.hidden, alpha=self.alpha, learning_rate_init=1e-3,
            max_iter=300, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=15, random_state=C.SEED + s)).fit(X, y)
            for s in range(self.n_seeds)]
        return self

    def predict(self, X):
        return np.mean([n.predict(X) for n in self.nets_], axis=0)


MODELS = {
    "OLS": (lambda: make_pipeline(StandardScaler(), LinearRegression()), {}),
    "Ridge": (lambda alpha: make_pipeline(StandardScaler(), Ridge(alpha=alpha)),
              {"alpha": [10.0, 100.0, 1000.0, 10000.0]}),
    "RandomForest": (lambda depth, leaf: RandomForestRegressor(
        n_estimators=300, max_depth=depth, min_samples_leaf=leaf, max_features=0.5,
        n_jobs=-1, random_state=C.SEED),
        {"depth": [3, 6], "leaf": [50, 200]}),
    "XGBoost": (lambda depth, n: XGBRegressor(
        n_estimators=n, max_depth=depth, learning_rate=0.03, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=50, reg_lambda=10.0,
        n_jobs=4, random_state=C.SEED, verbosity=0),
        {"depth": [2, 3], "n": [100, 300]}),
    "NeuralNet": (lambda hidden, alpha: MLPEnsemble(hidden=hidden, alpha=alpha),
                  {"hidden": [(16, 8), (32, 16, 8)], "alpha": [1e-3, 1e-1]}),
}


def grid(param_grid):
    keys = list(param_grid)
    for values in itertools.product(*param_grid.values()):
        yield dict(zip(keys, values))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def winsorize(y, lo=0.01, hi=0.99):
    """Clip extreme training targets so a few small-cap jumps do not dominate the loss.
    Quantiles come from the training window only."""
    return y.clip(y.quantile(lo), y.quantile(hi))


def mean_rank_ic(pred, y):
    df = pd.DataFrame({"p": pred, "y": y.values}, index=y.index)
    return df.groupby(level=0).apply(lambda g: g["p"].corr(g["y"], method="spearman")).mean()


def refit_dates(dates):
    """First feature date of each calendar year in the out-of-sample period."""
    oos = dates[dates >= pd.Timestamp(C.OOS_START)]
    return pd.DatetimeIndex(sorted(pd.Series(oos).groupby(oos.year).min()))


def importance(model):
    """Absolute standardised coefficients (linear) or impurity/gain importances (trees),
    normalised to sum to one. None for the neural network."""
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    if hasattr(est, "coef_"):
        v = np.abs(est.coef_)
    elif hasattr(est, "feature_importances_"):
        v = np.asarray(est.feature_importances_, dtype=float)
    else:
        return None
    return v / v.sum() if v.sum() > 0 else v


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------
def walk_forward(panel, features, model_name, verbose=False):
    """Out-of-sample predictions for one model and one feature set.

    Returns predictions (Series indexed by date, ticker), a log of each refit
    (chosen hyperparameters, validation and in-sample rank IC) and the feature
    importances of each refit."""
    build, param_grid = MODELS[model_name]
    data = panel.dropna(subset=["target"])
    dates = data.index.get_level_values(0)
    all_dates = panel.index.get_level_values(0)
    refits = refit_dates(pd.DatetimeIndex(dates.unique()))

    preds, log, importances = [], [], {}
    for i, t0 in enumerate(refits):
        t1 = refits[i + 1] if i + 1 < len(refits) else all_dates.max() + pd.Timedelta(days=1)
        # targets of feature dates < t0 are realised by t0's close: no look-ahead
        train = data[dates < t0]
        test = panel[(all_dates >= t0) & (all_dates < t1)]

        best = {}
        if param_grid:
            tdates = train.index.get_level_values(0)
            cut = np.sort(tdates.unique())[-C.VALID_MONTHS]
            fit_part, val_part = train[tdates < cut], train[tdates >= cut]
            scores = []
            for params in grid(param_grid):
                m = build(**params).fit(fit_part[features].values, winsorize(fit_part["target"]).values)
                ic = mean_rank_ic(m.predict(val_part[features].values), val_part["target"])
                scores.append((ic, params))
            best_ic, best = max(scores, key=lambda s: s[0])
        model = build(**best).fit(train[features].values, winsorize(train["target"]).values)
        preds.append(pd.Series(model.predict(test[features].values), index=test.index))
        # in-sample fit of the final model: the gap with out-of-sample is overfitting
        is_ic = mean_rank_ic(model.predict(train[features].values), train["target"])
        entry = dict(refit=t0.date(), n_train=len(train), is_ic=is_ic,
                     **{k: str(v) for k, v in best.items()})
        if param_grid:
            entry["val_ic"] = best_ic
        log.append(entry)
        imp = importance(model)
        if imp is not None:
            importances[t0] = pd.Series(imp, index=features)
        if verbose:
            print(model_name, t0.date(), len(train), best)
    preds = pd.concat(preds).rename(model_name)
    return preds, pd.DataFrame(log), pd.DataFrame(importances).T


def fit_final(panel, features, model_name, params):
    """Fit one model on all available data (used for interpretation, not evaluation)."""
    build, _ = MODELS[model_name]
    data = panel.dropna(subset=["target"])
    return build(**params).fit(data[features].values, winsorize(data["target"]).values)
