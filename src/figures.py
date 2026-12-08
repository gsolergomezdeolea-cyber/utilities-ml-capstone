"""Figures for the manuscript (saved as PNG in outputs/figures)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

FIG = C.OUT / "figures"
FIG.mkdir(exist_ok=True)

# Validated categorical palette (fixed order), text inks and grid
S1, S2, S3, S4, S5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NEUTRAL = "#9c9c9c"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "axes.titleweight": "bold", "axes.titlesize": 10, "axes.titlelocation": "left",
})


def _save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)
    return FIG / f"{name}.png"


def sensitivities_by_subsector(betas, subsector):
    """Median rolling sensitivity by sub-sector (2014-2026): do the sector features
    capture the economics we expect?"""
    specs = [("beta_rates", "Interest rates", "Return per +1 pp in the 10y yield", 100, "%"),
             ("beta_brent", "Oil (Brent)", "Beta to Brent, net of market", 1, ""),
             ("beta_carbon", "Carbon (EUA)", "Beta to carbon, net of market", 1, "")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), gridspec_kw={"wspace": 0.75})
    for ax, (k, title, xl, scale, unit) in zip(axes, specs):
        v = (betas[k].loc["2014":].median().groupby(subsector).median() * scale).sort_values()
        ax.barh(v.index, v.values, color=S1, height=0.55)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(title)
        ax.set_xlabel(xl, color=INK2)
        ax.grid(axis="y", visible=False)
        for y, x in enumerate(v.values):
            ax.text(x + (0.02 if x >= 0 else -0.02) * (abs(v).max() * 2 or 1), y,
                    f"{x:.1f}{unit}" if unit else f"{x:.2f}",
                    va="center", ha="left" if x >= 0 else "right", color=INK, fontsize=8)
        lim = abs(v).max() * 1.9
        ax.set_xlim(-lim, lim)
    fig.suptitle("Sector sensitivities behave as economic theory predicts (median, 2014-2026)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK, y=1.04)
    return _save(fig, "fig1_sensitivities")


def cumulative_active(port_rets, series, labels, colors, shade=("2022-01-01", "2022-12-31")):
    """Cumulative return of each strategy relative to the 1/N benchmark, net of costs."""
    bench = port_rets[("1/N benchmark", "")]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axvspan(pd.Timestamp(shade[0]), pd.Timestamp(shade[1]), color="#f2f2f2", lw=0)
    ax.text(pd.Timestamp("2022-07-01"), 0.97, "2022 energy\ncrisis", transform=ax.get_xaxis_transform(),
            ha="center", va="top", color=INK2, fontsize=8)
    for k, lab, col in zip(series, labels, colors):
        rel = ((1 + port_rets[k]).cumprod() / (1 + bench).cumprod() - 1) * 100
        ax.plot(rel.index, rel.values, color=col, lw=2, label=lab)
        ax.annotate(f"{lab} {rel.iloc[-1]:+.0f}%", (rel.index[-1], rel.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=8)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("Cumulative return vs 1/N (%)")
    ax.set_title("Only the simple momentum rule beats the naive benchmark (net of 10 bp costs)")
    ax.legend(loc="upper left", fontsize=8)
    ax.margins(x=0.01)
    return _save(fig, "fig2_cumulative_active")


def overfitting_gap(ov, oos_ic):
    """In-sample vs out-of-sample rank IC for each model and feature set (dumbbell)."""
    models = ["OLS", "Ridge", "RandomForest", "XGBoost", "NeuralNet"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0), sharex=True)
    for ax, fs, title in zip(axes, ["generic", "sector"], ["Generic features", "Sector features"]):
        for i, m in enumerate(models):
            a, b = ov.loc[(m, fs), "IS rank IC"], oos_ic[(m, fs)]
            ax.plot([b, a], [i, i], color=NEUTRAL, lw=1.5, zorder=1)
            ax.scatter(a, i, s=40, color=S1, zorder=2, label="In-sample" if i == 0 else None,
                       edgecolor="white", linewidth=1.5)
            ax.scatter(b, i, s=40, color=S2, zorder=2, label="Out-of-sample" if i == 0 else None,
                       edgecolor="white", linewidth=1.5)
        ax.set_yticks(range(len(models)), models)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("Mean monthly rank IC")
        ax.grid(axis="y", visible=False)
        ax.invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, fontsize=8,
               bbox_to_anchor=(1.0, 1.06))
    fig.suptitle("Flexible models fit the past well and the future not at all",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK, y=1.04)
    return _save(fig, "fig3_overfitting")


def placebo_histogram(placebo, marks):
    """Distribution of gross active returns from random rankings vs the strategies."""
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.hist(placebo * 100, bins=40, color="#c9ddf6", edgecolor="white", linewidth=0.6)
    p5, p95 = np.percentile(placebo * 100, [5, 95])
    for x in (p5, p95):
        ax.axvline(x, color=INK2, lw=0.8, ls="--")
    ax.text(p95, ax.get_ylim()[1] * 0.98, " 95th pct.", color=INK2, fontsize=8, va="top")
    ymax = ax.get_ylim()[1]
    for i, (lab, val, col) in enumerate(marks):
        ax.axvline(val * 100, color=col, lw=2)
        ax.text(val * 100, ymax * (0.85 - 0.12 * i), f" {lab}", color=INK, fontsize=8, va="center")
    ax.set_xlabel("Annualised active return vs 1/N, before costs (%)")
    ax.set_ylabel("Random portfolios")
    ax.set_title("Against 1,000 random stock rankings, only momentum stands out")
    ax.grid(axis="x", visible=False)
    return _save(fig, "fig4_placebo")


def feature_ic_heatmap(fic):
    """Univariate rank IC by regime: the sign of most signals flips over time."""
    cols = [c for c in fic.columns if c not in ("Full", "Sign flips")]
    data = fic[cols]
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(data) + 1.2))
    lim = np.nanmax(np.abs(data.values))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#c2410c", "#f2f2f2", "#1d5fb4"])
    im = ax.imshow(data.values, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(cols)), [c.replace(" ", "\n", 1) for c in cols], fontsize=8)
    ax.set_yticks(range(len(data)), data.index, fontsize=8)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data.values[i, j]:+.2f}", ha="center", va="center", fontsize=7, color=INK)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Rank IC with next-month relative return", color=INK2)
    ax.set_title("Signals change sign across market regimes")
    return _save(fig, "fig5_ic_regimes")


def shap_bar(mean_abs, top=12):
    v = mean_abs.sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(6, 0.3 * len(v) + 1))
    ax.barh(v.index, v.values * 100, color=S1, height=0.55)
    ax.set_xlabel("Mean |SHAP value| (pp of monthly relative return)")
    ax.set_title("What the XGBoost model relies on (sector features, last refit)")
    ax.grid(axis="y", visible=False)
    return _save(fig, "fig6_shap")
