"""Portfolio construction, transaction costs and performance evaluation.

Portfolios are rebalanced at each month-end t using scores known at t and earn the
realised return of month t+1. Turnover is measured against the drifted weights of
the previous month, so costs reflect what an investor would actually trade.
"""
import numpy as np
import pandas as pd
from scipy import stats

from . import config as C


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------
def top_fraction_weights(scores, frac=C.TOP_FRACTION):
    """Equal weights on the stocks with the highest scores at each date (long-only)."""
    def one(s):
        k = max(1, int(round(len(s) * frac)))
        w = pd.Series(0.0, index=s.index)
        w[s.nlargest(k).index] = 1.0 / k
        return w
    return scores.groupby(level=0, group_keys=False).apply(one)


def long_short_weights(scores, frac=C.TOP_FRACTION):
    """+1/k on the top fraction and -1/k on the bottom fraction (dollar-neutral)."""
    def one(s):
        k = max(1, int(round(len(s) * frac)))
        w = pd.Series(0.0, index=s.index)
        w[s.nlargest(k).index] = 1.0 / k
        w[s.nsmallest(k).index] = -1.0 / k
        return w
    return scores.groupby(level=0, group_keys=False).apply(one)


def equal_weights(index):
    """1/N over all eligible stocks: the naive sector benchmark."""
    s = pd.Series(1.0, index=index)
    return s / s.groupby(level=0).transform("sum")


# ---------------------------------------------------------------------------
# Returns, turnover, costs
# ---------------------------------------------------------------------------
def _drift(W, R):
    """Weights at the end of the holding month, before rebalancing, shifted to the next
    decision date. Each leg (long, short) drifts with its own returns and keeps its size."""
    D = W * (1 + R)
    long_, short_ = D.clip(lower=0), D.clip(upper=0)
    long_ = long_.div(long_.sum(axis=1).replace(0, np.nan), axis=0) \
        .mul(W.clip(lower=0).sum(axis=1), axis=0)
    short_ = short_.div(short_.sum(axis=1).replace(0, np.nan), axis=0) \
        .mul(W.clip(upper=0).sum(axis=1), axis=0)
    return (long_.fillna(0) + short_.fillna(0)).shift(1).fillna(0.0)


def run(weights, fwd_ret, cost_bps=C.COST_BPS):
    """Monthly gross and net returns and turnover of a weight panel.

    weights : Series indexed by (date, ticker), decided at the close of `date`
    fwd_ret : Series indexed by (date, ticker), return over the following month
    """
    W = weights.unstack().fillna(0.0)
    R = fwd_ret.reindex(weights.index).unstack().reindex_like(W).fillna(0.0)
    gross = (W * R).sum(axis=1)

    prev = _drift(W, R)
    turnover = (W - prev).abs().sum(axis=1) / 2   # one-way turnover
    turnover.iloc[0] = W.iloc[0].abs().sum() / 2  # initial build of the book
    net = gross - 2 * turnover * cost_bps / 1e4   # buys + sells
    # label each return with the month in which it is earned
    idx = gross.index + pd.offsets.MonthEnd(1)
    return pd.DataFrame({"gross": gross.values, "net": net.values,
                         "turnover": turnover.values}, index=idx)


# ---------------------------------------------------------------------------
# Performance statistics
# ---------------------------------------------------------------------------
def max_drawdown(r):
    wealth = (1 + r).cumprod()
    return (wealth / wealth.cummax() - 1).min()


def newey_west_tstat(x, lags=6):
    """t-statistic of the mean with Newey-West (HAC) standard errors."""
    x = np.asarray(x.dropna(), dtype=float)
    n = len(x)
    e = x - x.mean()
    s = e @ e / n
    for L in range(1, lags + 1):
        s += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / n
    return x.mean() / np.sqrt(s / n)


def summary(r, rf=None, bench=None, turnover=None):
    """Annualised statistics of a monthly return series."""
    r = r.dropna()
    rf = pd.Series(0.0, index=r.index) if rf is None else rf.reindex(r.index).fillna(0)
    ex = r - rf
    out = {
        "CAGR": (1 + r).prod() ** (12 / len(r)) - 1,
        "Vol": r.std() * np.sqrt(12),
        "Sharpe": ex.mean() / ex.std() * np.sqrt(12),
        "MaxDD": max_drawdown(r),
        "Hit": (r > 0).mean(),
    }
    if turnover is not None:
        out["Turnover"] = turnover.reindex(r.index).mean()
    if bench is not None:
        b = bench.reindex(r.index)
        active = r - b
        out["Active"] = active.mean() * 12
        out["TE"] = active.std() * np.sqrt(12)
        out["IR"] = out["Active"] / out["TE"]
        out["t(Active)"] = newey_west_tstat(active)
        slope, intercept, *_ = stats.linregress(b, r)
        out["Beta vs 1/N"] = slope
    return pd.Series(out)


# ---------------------------------------------------------------------------
# Prediction quality (statistical, reported next to the economic metrics)
# ---------------------------------------------------------------------------
def rank_ic(pred, target):
    """Monthly Spearman correlation between predicted and realised relative returns."""
    df = pd.DataFrame({"p": pred, "y": target}).dropna()
    return df.groupby(level=0).apply(lambda g: g["p"].corr(g["y"], method="spearman"))


def r2_oos(pred, target):
    """Out-of-sample R^2 against a zero forecast (Gu, Kelly and Xiu, 2020). The
    target is already demeaned cross-sectionally, so zero is the naive forecast."""
    df = pd.DataFrame({"p": pred, "y": target}).dropna()
    return 1 - ((df.y - df.p) ** 2).sum() / (df.y ** 2).sum()
