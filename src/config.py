"""Project-wide configuration: paths, universe definition and research design choices.

Every design choice that affects results lives here, so the manuscript and the code
can be checked against a single source of truth.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

SEED = 42

# ---------------------------------------------------------------------------
# Sample design
# ---------------------------------------------------------------------------
DAILY_START = "2004-01-01"   # daily history used to build features
PANEL_START = "2006-01-31"   # first month-end in the modelling panel
PANEL_END = "2026-11-30"     # last complete month in the data snapshot
OOS_START = "2012-01-31"     # first out-of-sample month (expanding-window refits)
VALID_MONTHS = 36            # last months of each training window used for tuning

# ---------------------------------------------------------------------------
# Universe: listed European utilities and renewables (ticker -> name, country, sub-sector)
# ---------------------------------------------------------------------------
UNIVERSE = {
    "IBE.MC": ("Iberdrola", "ES", "Integrated"),
    "ELE.MC": ("Endesa", "ES", "Integrated"),
    "NTGY.MC": ("Naturgy", "ES", "Integrated"),
    "RED.MC": ("Redeia", "ES", "Networks"),
    "ENG.MC": ("Enagas", "ES", "Networks"),
    "ANE.MC": ("Acciona Energia", "ES", "Renewables"),
    "SLR.MC": ("Solaria", "ES", "Renewables"),
    "GRE.MC": ("Grenergy", "ES", "Renewables"),
    "EDP.LS": ("EDP", "PT", "Integrated"),
    "EDPR.LS": ("EDP Renovaveis", "PT", "Renewables"),
    "RENE.LS": ("REN", "PT", "Networks"),
    "ENEL.MI": ("Enel", "IT", "Integrated"),
    "A2A.MI": ("A2A", "IT", "Multi-utility"),
    "HER.MI": ("Hera", "IT", "Multi-utility"),
    "IRE.MI": ("Iren", "IT", "Multi-utility"),
    "ACE.MI": ("Acea", "IT", "Multi-utility"),
    "TRN.MI": ("Terna", "IT", "Networks"),
    "SRG.MI": ("Snam", "IT", "Networks"),
    "IG.MI": ("Italgas", "IT", "Networks"),
    "ERG.MI": ("ERG", "IT", "Renewables"),
    "ENGI.PA": ("Engie", "FR", "Integrated"),
    "VIE.PA": ("Veolia", "FR", "Multi-utility"),
    "ELI.BR": ("Elia", "BE", "Networks"),
    "EOAN.DE": ("E.ON", "DE", "Networks"),
    "RWE.DE": ("RWE", "DE", "Generation"),
    "VER.VI": ("Verbund", "AT", "Generation"),
    "EVN.VI": ("EVN", "AT", "Integrated"),
    "BKW.SW": ("BKW", "CH", "Integrated"),
    "SSE.L": ("SSE", "UK", "Integrated"),
    "NG.L": ("National Grid", "UK", "Networks"),
    "CNA.L": ("Centrica", "UK", "Generation"),
    "UU.L": ("United Utilities", "UK", "Water"),
    "SVT.L": ("Severn Trent", "UK", "Water"),
    "PNN.L": ("Pennon", "UK", "Water"),
    "DRX.L": ("Drax", "UK", "Generation"),
    "FORTUM.HE": ("Fortum", "FI", "Generation"),
    "ORSTED.CO": ("Orsted", "DK", "Renewables"),
    "CEZ.PR": ("CEZ", "CZ", "Integrated"),
    "PPC.AT": ("PPC", "GR", "Integrated"),
}

# Downloaded but excluded, with the reason (reported in the manuscript)
EXCLUDED = {
    "NEOEN.PA": "No data: delisted after the 2024 Brookfield takeover (survivorship bias)",
    "UN01.DE": "No data returned by the provider",
    "EBK.DE": "Not investable: 31% of days with zero return and negligible free float",
}

# Quote currency by exchange suffix. UK prices are quoted in pence (GBp).
CURRENCY = {".L": "GBp", ".SW": "CHF", ".CO": "DKK", ".PR": "CZK"}
FX_TICKER = {"GBp": "EURGBP=X", "CHF": "EURCHF=X", "DKK": "EURDKK=X", "CZK": "EURCZK=X"}

# Corporate actions that the data provider did not adjust for. On these days the
# observed price jump is mechanical, not an economic return, so the stock's daily
# return is replaced by the cross-sectional median return of the other stocks.
CORPORATE_ACTIONS = [
    ("PPC.AT", "2017-06-19", "Spin-off of ADMIE (IPTO) shares to PPC shareholders, 1:1"),
    ("PNN.L", "2021-07-05", "355p special dividend with 2-for-3 share consolidation"),
    ("ORSTED.CO", "2025-09-08", "DKK 60bn rights issue, adjustment applied on the wrong date"),
]

# ---------------------------------------------------------------------------
# Investability filters (applied point-in-time, every month)
# ---------------------------------------------------------------------------
MIN_HISTORY_MONTHS = 12          # months of prices before a stock can enter
MIN_TRADED_VALUE_EUR = 1.0e6     # median daily traded value over the previous 12 months
MAX_STALE_SHARE = 0.30           # max share of zero-return days over the previous 3 months

# ---------------------------------------------------------------------------
# Sector drivers
# ---------------------------------------------------------------------------
DRIVERS = {
    "market": "^STOXX",       # STOXX Europe 600
    "brent": "BZ=F",          # Brent crude, proxy for oil-indexed European gas until the 2010s
    "carbon": "CARB.L",       # EUA carbon ETC
    "ttf": "TTF=F",           # Dutch TTF gas, only from Oct-2017 (extension analysis)
}
SECTOR_ETF = "EXH9.DE"        # iShares STOXX Europe 600 Utilities (benchmark)

BETA_WINDOW_WEEKS = 104       # rolling window for factor sensitivities
BETA_MIN_WEEKS = 52

# ---------------------------------------------------------------------------
# Portfolio construction
# ---------------------------------------------------------------------------
TOP_FRACTION = 1 / 3          # long-only: top third of the investable universe
COST_BPS = 10                 # one-way transaction cost, basis points of traded value
COST_GRID = [0, 10, 20, 30]
