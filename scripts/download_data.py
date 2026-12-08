# =====================================================================
# Data download used to build the frozen snapshot in data/raw (run once, 3 Dec 2026).
# Re-running it downloads the current data, which will differ from the snapshot:
# the paper results always use data/raw.
# =====================================================================
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "yfinance"], check=False)

import io, os, zipfile, datetime as dt
import numpy as np
import pandas as pd
import requests
import yfinance as yf

START = "2000-01-01"
OUT = "feasibility_check"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------
# 1) Candidate universe: listed European utilities and renewables
#    ticker: (name, country, sub-sector)
# ---------------------------------------------------------------------
UNIVERSE = {
    # Spain
    "IBE.MC": ("Iberdrola", "ES", "Integrated"),
    "ELE.MC": ("Endesa", "ES", "Integrated"),
    "NTGY.MC": ("Naturgy", "ES", "Integrated/Gas"),
    "RED.MC": ("Redeia", "ES", "Regulated networks"),
    "ENG.MC": ("Enagas", "ES", "Regulated networks"),
    "ANE.MC": ("Acciona Energia", "ES", "Renewables"),
    "SLR.MC": ("Solaria", "ES", "Renewables"),
    "GRE.MC": ("Grenergy", "ES", "Renewables"),
    # Portugal
    "EDP.LS": ("EDP", "PT", "Integrated"),
    "EDPR.LS": ("EDP Renovaveis", "PT", "Renewables"),
    "RENE.LS": ("REN", "PT", "Regulated networks"),
    # Italy
    "ENEL.MI": ("Enel", "IT", "Integrated"),
    "A2A.MI": ("A2A", "IT", "Multi-utility"),
    "HER.MI": ("Hera", "IT", "Multi-utility"),
    "IRE.MI": ("Iren", "IT", "Multi-utility"),
    "ACE.MI": ("Acea", "IT", "Multi-utility"),
    "TRN.MI": ("Terna", "IT", "Regulated networks"),
    "SRG.MI": ("Snam", "IT", "Regulated networks"),
    "IG.MI": ("Italgas", "IT", "Regulated networks"),
    "ERG.MI": ("ERG", "IT", "Renewables"),
    # France / Belgium
    "ENGI.PA": ("Engie", "FR", "Integrated"),
    "VIE.PA": ("Veolia", "FR", "Water/Waste"),
    "NEOEN.PA": ("Neoen", "FR", "Renewables"),
    "ELI.BR": ("Elia", "BE", "Regulated networks"),
    # Germany / Austria / Switzerland
    "EOAN.DE": ("E.ON", "DE", "Networks/Retail"),
    "RWE.DE": ("RWE", "DE", "Generation"),
    "EBK.DE": ("EnBW", "DE", "Integrated"),
    "UN01.DE": ("Uniper", "DE", "Generation/Gas"),
    "VER.VI": ("Verbund", "AT", "Generation (hydro)"),
    "EVN.VI": ("EVN", "AT", "Integrated"),
    "BKW.SW": ("BKW", "CH", "Integrated"),
    # UK
    "SSE.L": ("SSE", "UK", "Integrated"),
    "NG.L": ("National Grid", "UK", "Regulated networks"),
    "CNA.L": ("Centrica", "UK", "Gas/Retail"),
    "UU.L": ("United Utilities", "UK", "Water"),
    "SVT.L": ("Severn Trent", "UK", "Water"),
    "PNN.L": ("Pennon", "UK", "Water"),
    "DRX.L": ("Drax", "UK", "Generation"),
    # Nordics / CEE / Greece
    "FORTUM.HE": ("Fortum", "FI", "Generation"),
    "ORSTED.CO": ("Orsted", "DK", "Renewables"),
    "CEZ.PR": ("CEZ", "CZ", "Integrated"),
    "PPC.AT": ("PPC", "GR", "Integrated"),
}

# ---------------------------------------------------------------------
# 2) Sector drivers and benchmarks
# ---------------------------------------------------------------------
DRIVERS = {
    "BZ=F": "Brent crude futures",
    "NG=F": "Henry Hub gas futures",
    "TTF=F": "Dutch TTF gas futures",
    "KRBN": "KraneShares Global Carbon ETF",
    "CARB.L": "WisdomTree Carbon ETC (EUA)",
    "EXH9.DE": "iShares STOXX Europe 600 Utilities ETF",
    "^STOXX": "STOXX Europe 600",
    "^STOXX50E": "Euro Stoxx 50",
    "EURGBP=X": "FX EUR/GBP",
    "EURCHF=X": "FX EUR/CHF",
    "EURDKK=X": "FX EUR/DKK",
    "EURCZK=X": "FX EUR/CZK",
}


def download(tickers):
    raw = yf.download(list(tickers), start=START, auto_adjust=True,
                      progress=False, threads=True)
    close = raw["Close"].reindex(columns=list(tickers))
    vol = raw["Volume"].reindex(columns=list(tickers))
    return close, vol


def summarize(close, vol, labels):
    today = pd.Timestamp.today().normalize()
    rows = []
    for t in close.columns:
        s = close[t].dropna()
        lab = labels[t] if isinstance(labels[t], str) else labels[t][0]
        if s.empty:
            rows.append(dict(ticker=t, name=lab, status="NO DATA"))
            continue
        first, last = s.index[0], s.index[-1]
        span = close.loc[first:last, t]
        # traded value over the last year, millions of local currency (UK quotes in pence)
        tv = (close[t] * vol[t]).loc[s.index[-252:]].median()
        if t.endswith(".L"):
            tv = tv / 100
        status = "OK" if (today - last).days <= 10 else "STALE / DELISTED?"
        rows.append(dict(
            ticker=t, name=lab, first=first.date(), last=last.date(),
            years=round((last - first).days / 365.25, 1),
            gaps_pct=round(100 * span.isna().mean(), 1),
            med_value_m=round(tv / 1e6, 1) if pd.notna(tv) else np.nan,
            status=status))
    return pd.DataFrame(rows)


print("Downloading universe ...")
u_close, u_vol = download(UNIVERSE)
print("Downloading drivers ...")
d_close, d_vol = download(DRIVERS)

u_sum = summarize(u_close, u_vol, UNIVERSE)
u_sum["country"] = u_sum["ticker"].map(lambda t: UNIVERSE[t][1])
u_sum["subsector"] = u_sum["ticker"].map(lambda t: UNIVERSE[t][2])
d_sum = summarize(d_close, d_vol, DRIVERS)

# Panel breadth: how many stocks have prices in each year
breadth = u_close.notna().groupby(u_close.index.year).any().sum(axis=1)

# ---------------------------------------------------------------------
# 3) Interest rates: ECB AAA euro area 10y (daily) and German 10y (FRED, monthly)
# ---------------------------------------------------------------------
rates = {}
try:
    url = ("https://data-api.ecb.europa.eu/service/data/YC/"
           "B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y?format=csvdata")
    ecb = pd.read_csv(io.StringIO(requests.get(url, timeout=60).text))
    ecb = ecb[["TIME_PERIOD", "OBS_VALUE"]].rename(
        columns={"TIME_PERIOD": "date", "OBS_VALUE": "ecb_aaa_10y"})
    ecb.to_csv(f"{OUT}/ecb_aaa_10y_daily.csv", index=False)
    rates["ECB AAA 10y (daily)"] = (ecb["date"].iloc[0], ecb["date"].iloc[-1], len(ecb))
except Exception as e:
    rates["ECB AAA 10y (daily)"] = ("ERROR", str(e)[:80], 0)
try:
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=IRLTLT01DEM156N"
    fred = pd.read_csv(io.StringIO(requests.get(url, timeout=60).text))
    fred.columns = ["date", "de_10y"]
    fred.to_csv(f"{OUT}/fred_de_10y_monthly.csv", index=False)
    rates["German 10y (FRED, monthly)"] = (fred["date"].iloc[0], fred["date"].iloc[-1], len(fred))
except Exception as e:
    rates["German 10y (FRED, monthly)"] = ("ERROR", str(e)[:80], 0)

# ---------------------------------------------------------------------
# 4) Report
# ---------------------------------------------------------------------
pd.set_option("display.width", 200, "display.max_rows", 200)
ok = u_sum[u_sum["status"] == "OK"]
lines = [
    f"FEASIBILITY REPORT - {dt.datetime.now():%Y-%m-%d %H:%M}",
    f"yfinance {yf.__version__} | pandas {pd.__version__}",
    "",
    "=== UNIVERSE (sorted by first date) ===",
    u_sum.sort_values("first", na_position="last").to_string(index=False),
    "",
    f"Stocks with data: {u_sum['first'].notna().sum()} of {len(UNIVERSE)}",
    f"Active with history since 2005: {(pd.to_datetime(ok['first']) <= '2005-12-31').sum()}",
    f"Active with history since 2010: {(pd.to_datetime(ok['first']) <= '2010-12-31').sum()}",
    f"Active with history since 2015: {(pd.to_datetime(ok['first']) <= '2015-12-31').sum()}",
    "",
    "=== STOCKS WITH PRICES PER YEAR ===",
    breadth.to_string(),
    "",
    "=== DRIVERS & BENCHMARKS ===",
    d_sum.to_string(index=False),
    "",
    "=== INTEREST RATES ===",
]
for k, v in rates.items():
    lines.append(f"{k}: {v[0]} -> {v[1]} ({v[2]} obs)")
report = "\n".join(lines)
print(report)

# Save raw data (this also becomes the frozen data snapshot for reproducibility)
u_close.to_csv(f"{OUT}/universe_close.csv")
u_vol.to_csv(f"{OUT}/universe_volume.csv")
d_close.to_csv(f"{OUT}/drivers_close.csv")
u_sum.to_csv(f"{OUT}/universe_summary.csv", index=False)
d_sum.to_csv(f"{OUT}/drivers_summary.csv", index=False)
with open(f"{OUT}/report.txt", "w") as f:
    f.write(report)

zip_name = "feasibility_check.zip"
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as z:
    for fn in os.listdir(OUT):
        z.write(os.path.join(OUT, fn), fn)

try:
    from google.colab import files
    files.download(zip_name)
    print(f"\nDone. '{zip_name}' is downloading: upload it to Claude.")
except ImportError:
    print(f"\nDone. File saved as '{zip_name}' in {os.getcwd()}")
