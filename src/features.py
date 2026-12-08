"""Feature engineering. Every feature dated t uses information available at the close
of month t only. The target is the stock's return over month t+1.

Two feature sets are built, so that the incremental value of sector knowledge can be
measured directly:

GENERIC  characteristics any equity model would use (momentum, reversal, volatility,
         liquidity, market beta)
SECTOR   GENERIC plus utility-specific information: sensitivities to interest rates,
         oil (the historical price reference for European gas contracts) and carbon,
         the recent moves of those drivers, their interactions, and sub-sector dummies
"""
import numpy as np
import pandas as pd

from . import config as C

GENERIC = ["rev_1m", "mom_6_1", "mom_12_1", "ltrev_36_13", "vol_3m", "maxret_1m",
           "dist_high_52w", "log_tv", "beta_mkt"]
BETAS = ["beta_rates", "beta_brent", "beta_carbon"]
MACRO = ["y10", "dy10_3m", "brent_3m", "carbon_3m", "mkt_3m"]
INTERACTIONS = ["ix_rates", "ix_brent", "ix_carbon"]


# ---------------------------------------------------------------------------
# Rolling sensitivities (weekly data)
# ---------------------------------------------------------------------------
def weekly_inputs(tr_index, drivers, rates):
    """Weekly (Friday) stock returns and driver shocks. Weekly data reduce the
    non-synchronous trading problem between London, continental and commodity closes."""
    wk = lambda x: x.resample("W-FRI").last()
    stock = wk(tr_index).pct_change(fill_method=None)
    drv = pd.DataFrame({
        "market": wk(drivers[C.DRIVERS["market"]]).pct_change(fill_method=None),
        "brent": wk(drivers[C.DRIVERS["brent"]]).pct_change(fill_method=None),
        "carbon": wk(drivers[C.DRIVERS["carbon"]]).pct_change(fill_method=None),
        "rates": wk(rates).diff(),  # change in the 10y yield, percentage points
    })
    return stock, drv


def rolling_betas(stock, drv):
    """Rolling sensitivities over BETA_WINDOW_WEEKS.

    beta_mkt   : univariate beta on the market
    beta_<d>   : partial beta on driver d in a bivariate regression r = a + b_m m + b_d d,
                 i.e. the exposure to d net of the market. Closed form from rolling moments.
    """
    w, mp = C.BETA_WINDOW_WEEKS, C.BETA_MIN_WEEKS
    m = drv["market"]
    var_m = m.rolling(w, min_periods=mp).var()
    out = {}
    cov_rm = stock.rolling(w, min_periods=mp).cov(m)
    out["beta_mkt"] = cov_rm.div(var_m, axis=0)
    for d in ["rates", "brent", "carbon"]:
        x = drv[d]
        var_d = x.rolling(w, min_periods=mp).var()
        cov_dm = x.rolling(w, min_periods=mp).cov(m)
        cov_rd = stock.rolling(w, min_periods=mp).cov(x)
        det = var_m * var_d - cov_dm ** 2
        num = cov_rd.mul(var_m, axis=0) - cov_rm.mul(cov_dm, axis=0)
        out[f"beta_{d}"] = num.div(det, axis=0)
    # month-end value = last weekly estimate available at that date
    return {k: v.resample("ME").last() for k, v in out.items()}


# ---------------------------------------------------------------------------
# Price-based characteristics
# ---------------------------------------------------------------------------
def price_characteristics(tr_index, daily_ret, monthly_ret):
    mr = monthly_ret
    log1p = np.log1p(mr)

    def cum(first_lag, last_lag):
        """Compounded return from month t-last_lag to month t-first_lag (lag 0 = month t)."""
        n = last_lag - first_lag + 1
        return np.expm1(log1p.rolling(n, min_periods=n).sum().shift(first_lag))

    f = {
        "rev_1m": mr,                                   # short-term reversal (month t)
        "mom_6_1": cum(1, 5),                           # months t-5..t-1, skipping t
        "mom_12_1": cum(1, 11),                         # months t-11..t-1, skipping t
        "ltrev_36_13": cum(12, 35),                     # months t-35..t-12
        "vol_3m": daily_ret.rolling(63, min_periods=40).std().resample("ME").last() * np.sqrt(252),
        "maxret_1m": daily_ret.resample("ME").max(),    # lottery-like payoff
        "dist_high_52w": (tr_index / tr_index.rolling(252, min_periods=120).max()).resample("ME").last(),
    }
    return f


def macro_state(drivers, rates):
    """Time-series state of the sector drivers at each month-end."""
    me = lambda s: s.resample("ME").last()
    y = me(rates)
    return pd.DataFrame({
        "y10": y,
        "dy10_3m": y.diff(3),
        "brent_3m": me(drivers[C.DRIVERS["brent"]]).pct_change(3, fill_method=None),
        "carbon_3m": me(drivers[C.DRIVERS["carbon"]]).pct_change(3, fill_method=None),
        "mkt_3m": me(drivers[C.DRIVERS["market"]]).pct_change(3, fill_method=None),
    })


# ---------------------------------------------------------------------------
# Panel assembly
# ---------------------------------------------------------------------------
def cs_rank(df, mask):
    """Cross-sectional rank of each characteristic among eligible stocks, mapped to
    [-1, 1]. Missing values are set to 0 (the cross-sectional median), as in
    Gu, Kelly and Xiu (2020). Ranks make features robust to outliers and comparable
    across time."""
    x = df.where(mask)
    r = x.rank(axis=1, pct=True)
    n = x.notna().sum(axis=1)
    r = (r.mul(n, axis=0) - 0.5).div(n, axis=0) * 2 - 1
    return r.where(mask).fillna(0).where(mask)


def build_panel(ds):
    """Long panel indexed by (date, ticker) with features, target and forward return,
    restricted to eligible stock-months."""
    tr, dret, mret = ds["tr_index"], ds["daily_ret"], ds["monthly_ret"]
    eligible = ds["flags"]["eligible"].unstack().reindex(index=mret.index, columns=mret.columns)
    eligible = eligible.fillna(False).astype(bool)

    stock_w, drv_w = weekly_inputs(tr, ds["drivers"], ds["rates"])
    chars = price_characteristics(tr, dret, mret)
    chars.update(rolling_betas(stock_w, drv_w))
    tv = ds["flags"]["tv_12m"].unstack().reindex(index=mret.index, columns=mret.columns)
    chars["log_tv"] = np.log(tv)

    ranked = {k: cs_rank(v.reindex(index=mret.index, columns=mret.columns), eligible)
              for k, v in chars.items()}
    panel = pd.DataFrame({k: v.stack() for k, v in ranked.items()})
    panel = panel[eligible.stack().reindex(panel.index).fillna(False).astype(bool)]

    # forward return (t -> t+1) and the target: forward return in excess of the
    # equal-weighted mean of eligible stocks (the model ranks stocks within the sector)
    fwd = mret.shift(-1).where(eligible)
    panel["fwd_ret"] = fwd.stack()
    panel["target"] = fwd.sub(fwd.mean(axis=1), axis=0).stack()

    macro = macro_state(ds["drivers"], ds["rates"]).reindex(mret.index)
    dates = panel.index.get_level_values(0)
    for c in MACRO:
        panel[c] = macro[c].reindex(dates).values
    panel["ix_rates"] = panel["beta_rates"] * panel["dy10_3m"]
    panel["ix_brent"] = panel["beta_brent"] * panel["brent_3m"]
    panel["ix_carbon"] = panel["beta_carbon"] * panel["carbon_3m"]
    panel[MACRO + INTERACTIONS] = panel[MACRO + INTERACTIONS].fillna(0)

    sub = pd.Series({t: v[2] for t, v in C.UNIVERSE.items()})
    dummies = pd.get_dummies(sub.reindex(panel.index.get_level_values(1)), prefix="sub").astype(float)
    dummies.index = panel.index
    panel = panel.join(dummies)

    panel = panel.sort_index().loc[C.PANEL_START:C.PANEL_END]
    panel.index.names = ["date", "ticker"]
    return panel


def feature_sets(panel):
    subs = [c for c in panel.columns if c.startswith("sub_")]
    return {
        "generic": GENERIC,
        "sector": GENERIC + BETAS + MACRO + INTERACTIONS + subs,
    }
