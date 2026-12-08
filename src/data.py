"""Data pipeline: raw snapshot -> clean daily EUR total-return prices -> monthly panel.

Steps
1. Load the frozen data snapshot (data/raw), so results do not depend on the provider.
2. Convert every stock to EUR (UK quotes are in pence).
3. Neutralise unadjusted corporate actions (see config.CORPORATE_ACTIONS).
4. Build month-end prices, monthly returns and point-in-time investability flags.
"""
import numpy as np
import pandas as pd

from . import config as C


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _read(name):
    return pd.read_csv(C.RAW / name, index_col=0, parse_dates=True).sort_index()


def load_raw():
    """Return daily close and volume for stocks, and daily close for drivers."""
    close = _read("universe_close.csv")[list(C.UNIVERSE)]
    volume = _read("universe_volume.csv")[list(C.UNIVERSE)]
    drivers = _read("drivers_close.csv")
    close, volume, drivers = (x.loc[C.DAILY_START:] for x in (close, volume, drivers))
    return close, volume, drivers


def load_rates():
    """Daily euro-area AAA 10-year yield (ECB), in percent."""
    ecb = pd.read_csv(C.RAW / "ecb_aaa_10y_daily.csv", parse_dates=["date"])
    return ecb.set_index("date")["ecb_aaa_10y"].sort_index()


# ---------------------------------------------------------------------------
# Currency conversion
# ---------------------------------------------------------------------------
def currency_of(ticker):
    for suffix, ccy in C.CURRENCY.items():
        if ticker.endswith(suffix):
            return ccy
    return "EUR"


def to_eur(close, drivers):
    """Convert local-currency prices to EUR with the same-day FX rate.

    Yahoo quotes EURGBP=X as GBP per EUR, so price_EUR = price_local / rate.
    FX is forward-filled over at most 5 days to bridge exchange holidays.
    """
    out = close.copy()
    for t in close.columns:
        ccy = currency_of(t)
        if ccy == "EUR":
            continue
        fx = drivers[C.FX_TICKER[ccy]].reindex(close.index).ffill(limit=5)
        px = close[t] / 100 if ccy == "GBp" else close[t]
        out[t] = px / fx
    return out


# ---------------------------------------------------------------------------
# Corporate-action fixes
# ---------------------------------------------------------------------------
def daily_returns(prices):
    """Simple daily returns. Prices are forward-filled over at most 5 days so that a
    stock that does not trade on a local holiday shows a zero return, not a gap."""
    return prices.ffill(limit=5).pct_change(fill_method=None)


def fix_corporate_actions(ret):
    """Replace the mechanical return on documented corporate-action days with the
    cross-sectional median return of the other stocks on that day."""
    ret = ret.copy()
    log = []
    for t, day, why in C.CORPORATE_ACTIONS:
        day = pd.Timestamp(day)
        if day not in ret.index or t not in ret.columns:
            continue
        before = ret.at[day, t]
        median = ret.loc[day].drop(t).median()
        ret.at[day, t] = median
        log.append(dict(ticker=t, date=day.date(), raw_return=before,
                        replaced_by=median, reason=why))
    return ret, pd.DataFrame(log)


def returns_to_index(ret):
    """Rebuild a total-return index (base 1) from daily returns, keeping NaN before
    the first observation of each stock."""
    idx = (1 + ret.fillna(0)).cumprod()
    first_valid = ret.apply(lambda s: s.first_valid_index())
    for t, d in first_valid.items():
        if d is None:
            idx[t] = np.nan
        else:
            idx.loc[:d - pd.Timedelta(days=1), t] = np.nan
    return idx


# ---------------------------------------------------------------------------
# Monthly panel
# ---------------------------------------------------------------------------
def month_end(df):
    """Last available observation of each calendar month."""
    return df.resample("ME").last()


def investability(volume, close_eur, daily_ret):
    """Point-in-time eligibility flags at each month-end (no look-ahead):
    - at least MIN_HISTORY_MONTHS of prices
    - median daily traded value (EUR) over the previous 12 months above the threshold
    - not stale: share of zero-return days over the previous 3 months below the cap
    """
    traded_eur = close_eur * volume
    tv_12m = traded_eur.rolling(252, min_periods=120).median()
    zero_share = (daily_ret == 0).astype(float).where(daily_ret.notna())
    stale_3m = zero_share.rolling(63, min_periods=40).mean()
    history = close_eur.notna().cumsum()

    flags = pd.DataFrame({
        "tv_12m": month_end(tv_12m).stack(),
        "stale_3m": month_end(stale_3m).stack(),
        "days_history": month_end(history).stack(),
    })
    flags["eligible"] = (
        (flags["days_history"] >= C.MIN_HISTORY_MONTHS * 21)
        & (flags["tv_12m"] >= C.MIN_TRADED_VALUE_EUR)
        & (flags["stale_3m"] <= C.MAX_STALE_SHARE)
    )
    flags.index.names = ["date", "ticker"]
    return flags


def build_dataset():
    """Run the full data pipeline. Returns a dict of clean objects:
    daily_ret   daily EUR total returns after corporate-action fixes
    tr_index    daily EUR total-return index
    monthly_ret monthly EUR total returns (date x ticker)
    flags       monthly investability flags (long format)
    drivers     daily driver prices
    rates       daily 10y yield
    ca_log      log of corporate-action corrections
    """
    close, volume, drivers = load_raw()
    close_eur = to_eur(close, drivers)
    ret = daily_returns(close_eur)
    ret, ca_log = fix_corporate_actions(ret)
    tr_index = returns_to_index(ret)

    monthly_px = month_end(tr_index).loc[:C.PANEL_END]
    monthly_ret = monthly_px.pct_change(fill_method=None)
    flags = investability(volume, close_eur, ret)
    flags = flags.loc[flags.index.get_level_values("date") <= C.PANEL_END]

    return dict(daily_ret=ret, tr_index=tr_index, monthly_ret=monthly_ret,
                flags=flags, drivers=drivers, rates=load_rates(), ca_log=ca_log)
