"""Builds every table and figure of the manuscript from the cached model outputs.
All numbers quoted in the paper are written to outputs/tables/*.csv and
outputs/key_numbers.json, so text and code can be checked against each other."""
import json

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import evaluation as V
from . import experiments as E
from . import extensions as X
from . import figures as G
from .data import build_dataset
from .features import BETAS, GENERIC, INTERACTIONS, build_panel, feature_sets, rolling_betas, weekly_inputs

TAB = C.OUT / "tables"
TAB.mkdir(exist_ok=True)

NAMES = {"OLS": "OLS", "Ridge": "Ridge", "RandomForest": "Random forest", "XGBoost": "XGBoost",
         "NeuralNet": "Neural net (MLP)", "Ensemble": "ML ensemble", "Momentum 12-1": "Momentum 12-1",
         "1/N benchmark": "1/N benchmark"}


def load_rf(index):
    """Monthly 3-month Euribor (FRED IR3TIB01EZM156N), as a monthly return. Zero if absent."""
    path = C.RAW / "euribor3m_monthly.csv"
    if not path.exists():
        return None
    rf = pd.read_csv(path)
    rf.columns = ["date", "rate"]
    rf["date"] = pd.to_datetime(rf["date"]) + pd.offsets.MonthEnd(0)
    rf = rf.set_index("date")["rate"].astype(float) / 100 / 12
    return rf.reindex(index).ffill()


def _label(k):
    m, fs = k
    return f"{NAMES.get(m, m)}" + (f" ({fs})" if fs not in ("", "rule") else "")


def build_all(refresh=False, n_placebo=1000, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    say("1/6 data and features")
    ds = build_dataset()
    P = build_panel(ds)
    FS = feature_sets(P)
    O = V.oos(P)
    say("2/6 models (cached unless refresh=True)")
    R = E.run_grid(P, FS, refresh=refresh, verbose=False)
    S = V.strategies(R, P)
    order = [("Momentum 12-1", "rule")] + [(m, fs) for fs in ["generic", "sector"]
                                            for m in E.MODEL_ORDER + ["Ensemble"]]
    S = {k: S[k] for k in order}
    months = O.index.get_level_values(0).unique() + pd.offsets.MonthEnd(1)
    rf = load_rf(months)
    key = {"rf": "3m Euribor" if rf is not None else "zero"}

    # ------------------------------------------------------------------ data
    say("3/6 data tables")
    f = ds["flags"]
    elig = f["eligible"].unstack().loc[C.PANEL_START:C.PANEL_END].sum(axis=1)
    oos_elig = elig.loc[C.OOS_START:]
    key.update(n_universe=len(C.UNIVERSE), n_excluded=len(C.EXCLUDED),
               eligible_min=int(oos_elig.min()), eligible_max=int(oos_elig.max()),
               eligible_mean=round(float(oos_elig.mean()), 1),
               panel_obs=int(P["target"].notna().sum()), oos_obs=int(len(O)),
               oos_months=int(O.index.get_level_values(0).nunique()),
               n_features_generic=len(FS["generic"]), n_features_sector=len(FS["sector"]))
    ds["ca_log"].to_csv(TAB / "corporate_actions.csv", index=False)
    pd.Series(C.EXCLUDED, name="reason").to_csv(TAB / "excluded.csv")

    # ------------------------------------------------------------------ main table
    say("4/6 performance, placebo, overfitting")
    T = V.performance_table(S, P, rf=rf)
    T0 = V.performance_table(S, P, cost_bps=0)
    pl = V.placebo(P, n=n_placebo, cost_bps=0)
    pl.to_csv(C.OUT / "placebo_gross.csv")
    T["Active gross"] = T0["Active"]
    T["Placebo pct."] = [np.nan if pd.isna(a) else (pl < a).mean() for a in T0["Active"]]
    T.index = [_label(k) for k in T.index]
    T.to_csv(TAB / "table2_performance.csv")
    key["placebo_p95"] = float(pl.quantile(0.95))
    key["placebo_p5"] = float(pl.quantile(0.05))

    ic_oos = {k: B.rank_ic(r["preds"].reindex(O.index), O["target"]).mean() for k, r in R.items()}
    ov = V.overfitting_table(R)
    ov["OOS rank IC"] = pd.Series(ic_oos)
    ov.index = [_label(k) for k in ov.index]
    ov.to_csv(TAB / "table3_overfitting.csv")

    # ------------------------------------------------------------------ robustness
    say("5/6 robustness and extensions")
    keep = [("Momentum 12-1", "rule"), ("Ridge", "generic"), ("Ridge", "sector"),
            ("XGBoost", "generic"), ("XGBoost", "sector"), ("NeuralNet", "generic"),
            ("NeuralNet", "sector"), ("Ensemble", "generic"), ("Ensemble", "sector")]
    S2 = {k: S[k] for k in keep}
    rob = {}
    for c in C.COST_GRID:
        rob[f"Costs {c} bp"] = V.performance_table(S2, P, cost_bps=c)["Active"]
    for fr, lab in [(0.2, "Top 20%"), (0.5, "Top 50%")]:
        rob[lab] = V.performance_table(S2, P, frac=fr)["Active"]
    LS = V.performance_table(S2, P, long_short=True)
    rob["Long-short return"] = LS["CAGR"]
    rob["Long-short t-stat"] = LS["t(mean)"]
    rob = pd.DataFrame(rob).drop(index=("1/N benchmark", ""), errors="ignore")
    rob.index = [_label(k) for k in rob.index]
    rob.to_csv(TAB / "table4_robustness.csv")

    PR = V.portfolio_returns(S, P)
    sub = V.subperiod_table(PR).drop(index=("1/N benchmark", ""))
    sub.index = [_label(k) for k in sub.index]
    sub.to_csv(TAB / "table5_subperiods.csv")

    PT = X.add_ttf(P, ds)
    ttf_feats = FS["sector"] + ["beta_ttf", "ttf_3m", "ix_ttf"]
    O20 = O.loc["2020-01":]
    b20 = B.run(B.equal_weights(O20.index), O20["fwd_ret"])["net"]
    ttf = {}
    for m in ["Ridge", "XGBoost"]:
        pttf = E.run_one(PT, ttf_feats, m, "sector_ttf", refresh)["preds"]
        for lab, sc in [("generic", R[(m, "generic")]["preds"]), ("sector", R[(m, "sector")]["preds"]),
                        ("sector + TTF", pttf)]:
            sc = sc.reindex(O20.index).dropna()
            r = B.run(B.top_fraction_weights(sc), O20["fwd_ret"])["net"]
            ttf[f"{NAMES[m]} ({lab})"] = {"Active 2020-2026": (r - b20).mean() * 12,
                                          "Rank IC 2020-2026": B.rank_ic(sc, O20["target"]).mean()}
    pd.DataFrame(ttf).T.to_csv(TAB / "table6_ttf.csv")

    # variant tested after the main results: sector set without the time-series macro levels
    nomacro = [c for c in FS["sector"] if c not in ("y10", "dy10_3m", "brent_3m", "carbon_3m", "mkt_3m")]
    nm = {}
    bench_o = V.benchmark(P)["net"]
    for m in ["Ridge", "RandomForest", "XGBoost"]:
        p = E.run_one(P, nomacro, m, "sector_nomacro", refresh)["preds"].reindex(O.index)
        r = B.run(B.top_fraction_weights(p), O["fwd_ret"])
        st = B.summary(r["net"], bench=bench_o, turnover=r["turnover"])
        nm[f"{NAMES[m]} (sector, no macro levels)"] = {"Rank IC": B.rank_ic(p, O["target"]).mean(),
                                                       "Active": st["Active"], "IR": st["IR"]}
    pd.DataFrame(nm).T.to_csv(TAB / "tableA4_no_macro_variant.csv")

    XV, sets = X.vol_panel(P, ds)
    vpath = E.CACHE / "vol_preds.csv"
    if vpath.exists() and not refresh:
        vdf = pd.read_csv(vpath, parse_dates=["date"]).set_index(["date", "ticker"])
        pv = {tuple(c.split("|")): vdf[c] for c in vdf.columns}
    else:
        pv = X.run_vol(XV, sets)
        vdf = pd.DataFrame({f"{a}|{b}": v for (a, b), v in pv.items()})
        vdf.index.names = ["date", "ticker"]
        vdf.to_csv(vpath)
    vt = X.vol_table(XV, pv)
    vt.index = [f"{NAMES.get(a, a)} ({b})" for a, b in vt.index]
    vt.to_csv(TAB / "tableA1_volatility.csv")

    hp = []
    for (m, fs), r in R.items():
        lg = r["log"].copy()
        lg.insert(0, "feature set", fs)
        lg.insert(0, "model", NAMES[m])
        hp.append(lg)
    pd.concat(hp).to_csv(TAB / "tableA2_refits_hyperparameters.csv", index=False)
    fic = V.feature_ic_by_period(P, GENERIC + BETAS + INTERACTIONS)
    fic.to_csv(TAB / "tableA3_feature_ic_regimes.csv")

    # ------------------------------------------------------------------ figures
    say("6/6 figures")
    sw, dw = weekly_inputs(ds["tr_index"], ds["drivers"], ds["rates"])
    betas = rolling_betas(sw, dw)
    subsector = pd.Series({t: v[2] for t, v in C.UNIVERSE.items()})
    G.sensitivities_by_subsector(betas, subsector)
    G.cumulative_active(PR, [("Momentum 12-1", "rule"), ("Ensemble", "generic"), ("Ensemble", "sector")],
                        ["Momentum 12-1", "ML ensemble, generic", "ML ensemble, sector"], [G.S1, G.S2, G.S3])
    G.overfitting_gap(V.overfitting_table(R), ic_oos)
    G.placebo_histogram(pl, [("Momentum 12-1", T0.loc[("Momentum 12-1", "rule"), "Active"], G.S1),
                             ("ML ens. generic", T0.loc[("Ensemble", "generic"), "Active"], G.S2),
                             ("ML ens. sector", T0.loc[("Ensemble", "sector"), "Active"], G.S3)])
    G.feature_ic_heatmap(fic)

    key["sensitivities_2014_2026"] = {k: (betas[k].loc["2014":].median().groupby(subsector).median()).round(4).to_dict()
                                      for k in ["beta_rates", "beta_brent", "beta_carbon"]}
    cum = ((1 + PR).cumprod().div((1 + PR[("1/N benchmark", "")]).cumprod(), axis=0) - 1).iloc[-1]
    key["cumulative_vs_1N"] = {_label(k): round(float(v), 4) for k, v in cum.items()}
    (C.OUT / "key_numbers.json").write_text(json.dumps(key, indent=2, default=float))
    say("done: tables in outputs/tables, figures in outputs/figures")
    return dict(ds=ds, panel=P, results=R, scores=S, perf=T, overfit=ov, robustness=rob,
                subperiods=sub, ttf=pd.DataFrame(ttf).T, vol=vt, feature_ic=fic, key=key)

