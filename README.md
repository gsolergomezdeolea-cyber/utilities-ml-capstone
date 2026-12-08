# Does Machine Learning Need Sector Expertise? Evidence from European Utility Stock Selection

AI for Finance capstone, Master in Finance, IE Business School (December 2026). Guillermo Soler Gómez de Olea.

**Question.** Should a manager of European utilities pay for a machine learning stock-selection system, and does sector knowledge (sensitivities to interest rates, oil and carbon) make it better?

**Answer.** No on both counts. Over 178 out-of-sample months (2012-2026), no model beats an equally weighted portfolio with statistical significance after costs, sector features make every model worse, and a plain 12-1 momentum rule is the only strategy above the 95th percentile of 1,000 random stock rankings.

## Run it

Open `capstone.ipynb` in Google Colab and choose `Runtime > Run all` (about 10 minutes with the cached model outputs). Set `REFRESH = True` in the first code cell to re-estimate every model from scratch (about 30 minutes). Locally: `pip install -r requirements.txt`, then run the notebook from the repository root.

## Repository

| Path | Content |
| --- | --- |
| `capstone.ipynb` | Main notebook: reproduces every table and figure in the manuscript |
| `src/config.py` | Every design choice: sample, universe, filters, corporate actions, costs |
| `src/data.py` | Frozen snapshot → EUR total returns, corporate-action fixes, point-in-time investability |
| `src/features.py` | Generic and sector features, cross-sectional ranks, target |
| `src/models.py` | OLS, Ridge, random forest, XGBoost, neural net; walk-forward with time-ordered tuning |
| `src/backtest.py` | Portfolios, drift-adjusted turnover, costs, performance statistics |
| `src/evaluation.py` | Performance tables, placebo test, overfitting and regime diagnostics |
| `src/extensions.py` | TTF gas extension and volatility forecasting appendix |
| `src/report.py` | Builds all tables (`outputs/tables`), figures (`outputs/figures`) and `outputs/key_numbers.json` |
| `data/raw/` | Frozen data snapshot (Yahoo Finance, ECB, FRED), downloaded on 3 December 2026 |
| `scripts/download_data.py` | Script that produced the snapshot |
| `outputs/cache/` | Out-of-sample predictions of every model, so results reproduce exactly |

## No look-ahead, by construction

- Features at month t use data up to the close of month t. The target is the return of month t+1.
- Investability filters (history, liquidity, stale prices) use trailing data only.
- Models are refitted each January on targets already observed. Hyperparameters are chosen on the last 36 months of the training window, in time order.
- Cross-sectional ranks and winsorisation use only the current month or the training window.

## Data notes

Free data have known issues, handled explicitly: three unadjusted corporate actions are neutralised (`outputs/tables/corporate_actions.csv`), three stocks are excluded (`outputs/tables/excluded.csv`), and the universe contains only current listings (survivorship bias, discussed in the paper).
