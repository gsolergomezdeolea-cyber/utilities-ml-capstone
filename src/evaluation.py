"""Tables and diagnostics used in the manuscript."""
import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C

PERIODS = {
    "2012-2019 low rates": ("2012-01-01", "2019-12-31"),
    "2020-2021 Covid & green boom": ("2020-01-01", "2021-12-31"),
    "2022 energy crisis": ("2022-01-01", "2022-12-31"),
    "2023-2026 normalisation": ("2023-01-01", "2026-12-31"),
}


def oos(panel):
    return panel.dropna(subset=["target"]).loc[C.OOS_START:]


def ensemble(results, feature_set, members=("Ridge", "RandomForest", "XGBoost", "NeuralNet")):
    """Equal-weighted average of the members' cross-sectional ranks (forecast combination)."""
    ranks = [results[(m, feature_set)]["preds"].groupby(level=0).rank(pct=True) for m in members]
    return pd.concat(ranks, axis=1).mean(axis=1).rename(f"Ensemble")


def strategies(results, panel):
    """All scores to evaluate: models, ensembles and the momentum rule."""
    O = oos(panel)
    s = {("Momentum 12-1", "rule"): O["mom_12_1"]}
    for (m, fs), r in results.items():
        s[(m, fs)] = r["preds"]
    for fs in ["generic", "sector"]:
        s[("Ensemble", fs)] = ensemble(results, fs)
    return {k: v.reindex(O.index).dropna() for k, v in s.items()}


def benchmark(panel, cost_bps=C.COST_BPS):
    O = oos(panel)
    return B.run(B.equal_weights(O.index), O["fwd_ret"], cost_bps)


def performance_table(scores, panel, frac=C.TOP_FRACTION, cost_bps=C.COST_BPS,
                      long_short=False, rf=None):
    O = oos(panel)
    bench = benchmark(panel, cost_bps)["net"]
    rows = {} if long_short else {("1/N benchmark", ""): B.summary(bench, rf=rf, turnover=benchmark(panel)["turnover"])}
    for k, sc in scores.items():
        w = B.long_short_weights(sc, frac) if long_short else B.top_fraction_weights(sc, frac)
        r = B.run(w, O["fwd_ret"], cost_bps)
        st = B.summary(r["net"], rf=None if long_short else rf,
                       bench=None if long_short else bench, turnover=r["turnover"])
        if long_short:
            st["t(mean)"] = B.newey_west_tstat(r["net"])
        if k[1] != "rule":
            ic = B.rank_ic(sc, O["target"])
            st["IC"] = ic.mean()
            st["t(IC)"] = B.newey_west_tstat(ic)
            st["R2oos %"] = 100 * B.r2_oos(sc, O["target"]) if k[0] != "Ensemble" else np.nan
        rows[k] = st
    return pd.DataFrame(rows).T


def portfolio_returns(scores, panel, frac=C.TOP_FRACTION, cost_bps=C.COST_BPS):
    O = oos(panel)
    out = {k: B.run(B.top_fraction_weights(sc, frac), O["fwd_ret"], cost_bps)["net"]
           for k, sc in scores.items()}
    out[("1/N benchmark", "")] = benchmark(panel, cost_bps)["net"]
    return pd.DataFrame(out)


def subperiod_table(port_rets):
    """Annualised active return vs 1/N by market regime."""
    bench = port_rets[("1/N benchmark", "")]
    rows = {}
    for name, (a, b) in PERIODS.items():
        act = port_rets.loc[a:b].sub(bench.loc[a:b], axis=0)
        rows[name] = act.mean() * 12
    return pd.DataFrame(rows)


def placebo(panel, n=1000, frac=C.TOP_FRACTION, cost_bps=C.COST_BPS, seed=C.SEED):
    """Active returns of portfolios built from random scores: the distribution a
    strategy with no skill would produce, given this universe, turnover and costs."""
    O = oos(panel)
    rng = np.random.default_rng(seed)
    bench = benchmark(panel, cost_bps)["net"]
    out = []
    for _ in range(n):
        sc = pd.Series(rng.random(len(O)), index=O.index)
        r = B.run(B.top_fraction_weights(sc, frac), O["fwd_ret"], cost_bps)["net"]
        out.append((r - bench).mean() * 12)
    return pd.Series(out)


def overfitting_table(results):
    """Average in-sample rank IC of the refitted models vs their out-of-sample IC."""
    rows = {}
    for (m, fs), r in results.items():
        log = r["log"]
        rows[(m, fs)] = {"IS rank IC": log["is_ic"].mean(),
                         "Validation IC": log["val_ic"].mean() if "val_ic" in log else np.nan}
    return pd.DataFrame(rows).T


def feature_ic_by_period(panel, features):
    """Univariate rank IC of each feature with next-month relative return, by period.
    Descriptive only: never used to select features."""
    D = panel.dropna(subset=["target"])
    periods = {"2006-2011": ("2006", "2011"), **{k: (a, b) for k, (a, b) in PERIODS.items()}}
    rows = {}
    for f in features:
        if D[f].groupby(level=0).std().fillna(0).max() == 0:
            continue
        ic = D.groupby(level=0).apply(lambda g: g[f].corr(g["target"], method="spearman"))
        rows[f] = {k: ic.loc[a:b].mean() for k, (a, b) in periods.items()}
        rows[f]["Full"] = ic.mean()
        rows[f]["Sign flips"] = int((np.sign(pd.Series(rows[f]).drop("Full")).diff().abs() > 0).sum())
    return pd.DataFrame(rows).T


def importance_stability(results, model, feature_set):
    """Spearman correlation of feature-importance rankings between consecutive refits."""
    imp = results[(model, feature_set)]["importances"]
    corr = [imp.iloc[i].corr(imp.iloc[i - 1], method="spearman") for i in range(1, len(imp))]
    return pd.Series(corr, index=imp.index[1:])
