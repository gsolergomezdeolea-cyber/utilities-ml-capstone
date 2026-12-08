"""Two extensions reported in the robustness section and the appendix.

1. TTF extension: adds the sensitivity to Dutch TTF gas (available only from Oct-2017)
   to the sector feature set, and evaluates 2020-2026, when it can be estimated.
2. Volatility forecasting: the same models predict next-month realised volatility
   instead of returns, against the HAR benchmark (Corsi, 2009).
"""
import numpy as np
import pandas as pd

from . import config as C
from . import features as F
from . import models as M


# ---------------------------------------------------------------------------
# 1. TTF extension
# ---------------------------------------------------------------------------
def add_ttf(panel, ds):
    stock_w, drv_w = F.weekly_inputs(ds["tr_index"], ds["drivers"], ds["rates"])
    ttf = ds["drivers"][C.DRIVERS["ttf"]].resample("W-FRI").last().pct_change(fill_method=None)
    w, mp = C.BETA_WINDOW_WEEKS, C.BETA_MIN_WEEKS
    m = drv_w["market"]
    var_m, var_d = m.rolling(w, min_periods=mp).var(), ttf.rolling(w, min_periods=mp).var()
    cov_dm = ttf.rolling(w, min_periods=mp).cov(m)
    cov_rm = stock_w.rolling(w, min_periods=mp).cov(m)
    cov_rd = stock_w.rolling(w, min_periods=mp).cov(ttf)
    beta = (cov_rd.mul(var_m, axis=0) - cov_rm.mul(cov_dm, axis=0)).div(var_m * var_d - cov_dm ** 2, axis=0)
    beta = beta.resample("ME").last()

    dates = panel.index.get_level_values(0).unique()
    mask = pd.Series(True, index=panel.index).unstack().reindex(dates).fillna(False).astype(bool)
    ranked = F.cs_rank(beta.reindex(index=dates, columns=mask.columns), mask)
    out = panel.copy()
    out["beta_ttf"] = ranked.stack().reindex(panel.index).fillna(0).values
    ttf_3m = ds["drivers"][C.DRIVERS["ttf"]].resample("ME").last().pct_change(3, fill_method=None)
    out["ttf_3m"] = ttf_3m.reindex(panel.index.get_level_values(0)).fillna(0).values
    out["ix_ttf"] = out["beta_ttf"] * out["ttf_3m"]
    return out


# ---------------------------------------------------------------------------
# 2. Volatility forecasting
# ---------------------------------------------------------------------------
def _log_vol(x, floor=0.02):
    return np.log(x.clip(lower=floor))


def vol_panel(panel, ds):
    """Target: log realised volatility of month t+1 from daily returns.
    HAR features: log volatility over the last month, quarter and year.
    Sector features: driver volatilities and their interactions with the betas."""
    dr = ds["daily_ret"]
    rv = dr.groupby(dr.index.to_period("M")).std() * np.sqrt(252)
    rv.index = rv.index.to_timestamp("M")
    roll = lambda n: _log_vol((dr.rolling(n, min_periods=int(n * 0.6)).std() * np.sqrt(252)).resample("ME").last())
    idx = panel.index
    X = pd.DataFrame({"lrv_1m": _log_vol(rv).stack().reindex(idx),
                      "lrv_3m": roll(63).stack().reindex(idx),
                      "lrv_12m": roll(252).stack().reindex(idx)})
    drv = ds["drivers"]

    def dvol(s):
        r = s.pct_change(fill_method=None)
        return np.log((r.rolling(21, min_periods=15).std() * np.sqrt(252)).resample("ME").last())

    macro = pd.DataFrame({"mkt_vol": dvol(drv[C.DRIVERS["market"]]),
                          "brent_vol": dvol(drv[C.DRIVERS["brent"]]),
                          "carbon_vol": dvol(drv[C.DRIVERS["carbon"]]),
                          "rate_vol": np.log(ds["rates"].diff().rolling(21, min_periods=15).std().resample("ME").last())})
    for c in macro:
        X[c] = macro[c].reindex(idx.get_level_values(0)).values
    for b in ["beta_mkt", "beta_rates", "beta_brent", "beta_carbon"] + [c for c in panel if c.startswith("sub_")]:
        X[b] = panel[b]
    for b, v in [("beta_mkt", "mkt_vol"), ("beta_rates", "rate_vol"), ("beta_brent", "brent_vol"), ("beta_carbon", "carbon_vol")]:
        X[f"ix_{v}"] = X[b] * X[v]
    X["target"] = _log_vol(rv).shift(-1).stack().reindex(idx)
    X = X.replace([np.inf, -np.inf], np.nan).dropna(subset=["lrv_1m", "lrv_3m", "lrv_12m"])
    feats = [c for c in X if c != "target"]
    X[feats] = X[feats].fillna(0)
    har = ["lrv_1m", "lrv_3m", "lrv_12m"]
    return X, {"HAR": har, "HAR + sector": feats}


def run_vol(X, sets, models=("OLS", "Ridge", "RandomForest", "XGBoost")):
    """Walk-forward volatility forecasts. Tuning minimises the validation MSE."""
    original = M.mean_rank_ic
    M.mean_rank_ic = lambda pred, y: -np.mean((pred - y.values) ** 2)
    try:
        out = {}
        for m in models:
            for s, f in sets.items():
                if m == "OLS" or s != "HAR":
                    out[(m, s)] = M.walk_forward(X, f, m)[0]
    finally:
        M.mean_rank_ic = original
    return out


def vol_table(X, preds):
    O = X.loc[C.OOS_START:].dropna(subset=["target"])
    naive = O["lrv_1m"]
    base = ((O.target - naive) ** 2).sum()
    rows = {("Random walk", "last month"): {"MSE": ((O.target - naive) ** 2).mean(), "R2 vs random walk %": 0.0}}
    for k, p in preds.items():
        e = (O.target - p.reindex(O.index)) ** 2
        rows[k] = {"MSE": e.mean(), "R2 vs random walk %": 100 * (1 - e.sum() / base)}
    return pd.DataFrame(rows).T
