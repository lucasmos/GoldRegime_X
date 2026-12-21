# Cell 02 — cell1_m15_strategy_lab [Code | exec=1]

```python
# ==============================================================================
# CELL 1: M15 STRATEGY LAB — TRUE-UTC PARITY, SCALE-INVARIANT NATR, 2H HOLD & VOLUME-CLOCK CHALLENGER (v9)
#         Upgrades over v8 (verified from M15_D1_HMM_Sandbox v9):
#           A. DATA_SOURCE_UTC_OFFSET_HOURS = 2.0 (exact MT5 broker UTC+2 -> true UTC parity)
#              + automated 13:30 UTC US macro volatility peak verification.
#           B. Scale-Invariant Volatility Floor priority: MIN_NATR_FILTER = 0.0008 (8.0 bps)
#              with minimal spread-safety guard MIN_ATR_FILTER = $1.25 (immune to $1.8k->$4k+ Gold drift).
#           C. Adds Gao (2018) 2H Max-Hold (max_hold=8) variants for the top 4 prop-compliant
#              champions alongside existing 4H (16/18) baselines for fair 48M Dev promotion.
#           D. Appends Section 5D: isolated Adaptive Causal Volume-Clock 48 bars/day challenger
#              (Easley, López de Prado & O'Hara 2012) exported to its own CSV without touching `bt`.
#         Upgrades over v6:
#           1. 2021-2024 Bleed Remedy: raises M15 MIN_ATR_FILTER from $2.10 (M5-borrowed)
#              to $2.60 (cuts 11.5-14% spread-to-ATR dead chop that caused 2022-2024 losses)
#              and blocks late-NY bleed hours (17, 18, 20 UTC) on LDN_NY sleeves.
#           2. Rewires the 6 green-lit Cell 1 Indicator-Lab & Improved-TP/VE champions
#              into the main production pipeline (Cells 2, 3A, 3B, 3, 4, 5):
#                - M15_IND_SUPERTREND_H1_OVERLAP      (PF 1.23, ~$837 5Y, ~137 tr/yr)
#                - M15_IND_SUPERTREND_H1_LDN_NY_NO17  (PF 1.20, ~$909 5Y, ~174 tr/yr, low MaxGap)
#                - IMP_DUAL_HYBRID_VWAP_OVERLAP       (5/5 full yrs profitable, PF 1.38, WR 60%)
#                - IMP_DUAL_HYBRID_VWAP_LDN_NY_NO17   (5/5 full yrs profitable, PF 1.41, WR 60%)
#                - M15_IND_ALL_CORE_COMBO_LDN_NY      (5/5 full yrs profitable, PF 1.37)
#                - M15_IND_MACD_HIST_OVERLAP          (6/6 yrs profitable 2021-2026, PF 1.15)
#           3. Retains original TP/VE/DUAL_HYBRID baselines for transparent comparison.
# ==============================================================================
import os
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle

warnings.filterwarnings("ignore", category=FutureWarning)

PLOT_MAX_POINTS = 1500
PLOT_RECENT_DAYS = 30

def _plot_thin(frame, max_points=PLOT_MAX_POINTS):
    if frame is None or len(frame) <= max_points:
        return frame
    step = max(1, int(np.ceil(len(frame) / max_points)))
    return frame.iloc[::step]

def _concat_clean(frames):
    """Pandas 2.x/3.x-safe concat: strips .attrs so DataFrame-valued attrs never raise ValueError."""
    valid = []
    for f in frames:
        if isinstance(f, pd.DataFrame) and not f.empty:
            c = f.copy()
            c.attrs = {}
            valid.append(c)
    if not valid:
        return pd.DataFrame()
    out = pd.concat(valid, ignore_index=True, sort=False)
    out.attrs = {}
    return out

EQUITY_CURVE_STORE = {}

# ============================================================================
# 1. ENVIRONMENT, DATA CONTRACT & BROKER COST MODEL
# ============================================================================
PROJECT_ROOT = Path(os.environ.get("GOLDREGIME_ROOT", r"C:\GoldRegime_X"))
if not PROJECT_ROOT.exists():
    PROJECT_ROOT = Path.cwd()

M15_PATH = "data/raw/XAU_15m_data.csv"
H1_PATH  = "data/raw/XAUUSD_H1_DATA.csv"
H1_CSV_FALLBACK_PATH = PROJECT_ROOT / "data" / "raw" / "XAUUSD_H1_DATA.csv"
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

DATA_YEARS = 5
HOLDOUT_MONTHS = 12
SOURCE_TIMEZONE = "UTC"
SESSION_TIMEZONE = "Europe/London"
DATA_SOURCE_UTC_OFFSET_HOURS = 2.0  # True UTC parity (Valetax MT5 broker CSVs are UTC+2)
M15_TIMESTAMP_CONVENTION = "bar_open"
H1_TIMESTAMP_CONVENTION  = "bar_open"

BROKER_SYMBOL = "XAUUSD.vx"
CONTRACT_SIZE_OZ = 100.0
BROKER_SPREAD_USD_PER_OZ = 0.30
BROKER_COMMISSION_USD_PER_LOT = 0.0
INITIAL_ACCOUNT_BALANCE_USD = 500.0  # Aligned with Strategy_Tester2.ipynb ($500)
FIXED_LOT_SIZE = 0.01
FIXED_EXPOSURE_OZ = CONTRACT_SIZE_OZ * FIXED_LOT_SIZE
MIN_LOT_SIZE = 0.01
MAX_LOT_SIZE = 50.0
LOT_STEP = 0.01
BROKER_STOP_OUT_LEVEL_PCT = 30.0
MIN_ATR_SPREAD_MULT = 4.17
MIN_ATR_FILTER = max(1.25, round(MIN_ATR_SPREAD_MULT * BROKER_SPREAD_USD_PER_OZ, 2))  # Spread-safety guard ($1.25 floor)
MIN_NATR_FILTER = 0.0008  # 8.0 bps scale-invariant primary filter (immune to $1,800 -> $4,500+ Gold price drift)
COOLDOWN_BARS = 1
MAX_HOLD = 16
PRIMARY_INDICATOR_MODE = "M15_CORE_CAUSAL"
HIGH_FREQ_MIN_HOLDOUT_TRADES = 120
MAX_GAP_TARGET_DAYS = 25

def _valetax_effective_leverage(equity_usd, timestamp=None, current_tier=None):
    eq = float(equity_usd)
    if eq < 1.0: return 0.0
    if eq < 1000.0: return 2000.0
    if eq < 3000.0: return 1500.0
    if eq < 5000.0: return 1300.0
    if eq < 10000.0: return 1000.0
    if eq < 30000.0: return 700.0
    if eq < 50000.0: return 500.0
    if eq < 100000.0: return 300.0
    return 100.0

def _resolve_target(path):
    p = Path(path)
    if p.exists():
        return p
    for base in (PROJECT_ROOT, Path.cwd(), Path.cwd().parent):
        cand = base / path
        if cand.exists():
            return cand
    return p

def _detect_csv_sep(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        hdr = f.readline()
    return ";" if ";" in hdr else ","

def _parse_xau_timestamps(series):
    ts = pd.to_datetime(series, format="%Y.%m.%d %H:%M", errors="coerce")
    if ts.isna().mean() > 0.5:
        ts = pd.to_datetime(series, errors="coerce")
    return ts

# ============================================================================
# 1B. OPTIONAL MT5 DATA UPDATER (M15 & H1)
# ============================================================================
AUTO_UPDATE_DATA = True
MT5_SYMBOL_OVERRIDE = None
TF_TO_XAU_RAW = {"M15": M15_PATH, "H1": H1_PATH}
TF_MINUTES = {"M15": 15, "H1": 60}
INITIAL_BACKFILL_BARS = {"M15": 1344, "H1": 720}
FETCH_BUFFER_BARS = 5
MAX_FETCH_BARS = 100000

def _read_last_ts(path):
    path = _resolve_target(path)
    if not path.exists(): return None
    try:
        df_tmp = pd.read_csv(path, sep=_detect_csv_sep(path), dtype=str)
        dcol = next((c for c in df_tmp.columns if c.strip().lower() in ("date", "time", "datetime", "timestamp")), None)
        if not dcol: return None
        ts = _parse_xau_timestamps(df_tmp[dcol]).dropna()
        return ts.max() if len(ts) else None
    except Exception:
        return None

def _bars_needed(tf, last_dt, now):
    if last_dt is None: return int(INITIAL_BACKFILL_BARS.get(tf.upper(), 1344))
    mins = TF_MINUTES.get(tf.upper(), 15)
    gap_min = (now - last_dt).total_seconds() / 60.0
    return int(FETCH_BUFFER_BARS) if gap_min <= 0 else max(1, min(int(gap_min // mins) + int(FETCH_BUFFER_BARS), int(MAX_FETCH_BARS)))

if AUTO_UPDATE_DATA:
    try:
        import MetaTrader5 as mt5
        if mt5.initialize():
            sym = MT5_SYMBOL_OVERRIDE or next((s for s in ("XAUUSD.vx", "XAUUSD", "GOLD") if mt5.symbol_select(s, True)), None)
            if sym:
                now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
                for _tf, _rel in TF_TO_XAU_RAW.items():
                    _p = _resolve_target(_rel)
                    _last = _read_last_ts(_p)
                    _n = _bars_needed(_tf, _last, now_utc)
                    _const = mt5.TIMEFRAME_M15 if _tf == "M15" else mt5.TIMEFRAME_H1
                    _rates = mt5.copy_rates_from_pos(sym, _const, 0, int(_n) + 1)
                    if _rates is not None and len(_rates) > 0:
                        _r = pd.DataFrame(_rates)
                        _r["dt"] = pd.to_datetime(_r["time"], unit="s", utc=True)
                        _r = _r[_r["dt"] + pd.Timedelta(minutes=TF_MINUTES[_tf]) <= pd.Timestamp.now(tz="UTC")].copy()
                        if not _r.empty and _p.exists():
                            _new = pd.DataFrame({
                                "Date": _r["dt"].dt.strftime("%Y.%m.%d %H:%M"),
                                "Open": _r["open"], "High": _r["high"], "Low": _r["low"], "Close": _r["close"],
                                "Volume": _r["tick_volume"],
                            })
                            _sep = _detect_csv_sep(_p)
                            _ex = pd.read_csv(_p, sep=_sep, dtype=str)
                            _cols = list(_ex.columns)
                            _al = {}
                            for _c in _cols:
                                _cl = _c.strip().lower()
                                if _cl == "date": _al[_c] = _new["Date"].astype(str)
                                elif _cl == "open": _al[_c] = _new["Open"].astype(str)
                                elif _cl == "high": _al[_c] = _new["High"].astype(str)
                                elif _cl == "low": _al[_c] = _new["Low"].astype(str)
                                elif _cl == "close": _al[_c] = _new["Close"].astype(str)
                                elif _cl in ("volume", "tickvol", "vol"): _al[_c] = _new["Volume"].astype(str)
                                else: _al[_c] = pd.Series([""] * len(_new))
                            _comb = pd.concat([_ex, pd.DataFrame(_al)[_cols]], ignore_index=True)
                            _k = _parse_xau_timestamps(_comb[_cols[0]])
                            _comb = _comb.assign(_k=_k).dropna(subset=["_k"]).drop_duplicates("_k", keep="last").sort_values("_k").drop(columns=["_k"])
                            _comb.to_csv(_p, sep=_sep, index=False)
                            print(f"[MT5 REFRESH] {sym} {_tf}: +{len(_new)} bars -> {len(_comb):,} rows ({_p.name})")
            mt5.shutdown()
    except Exception as _exc:
        print(f"[MT5 REFRESH] Skipped ({_exc}); using existing CSV files.")

# ============================================================================
# 2. LOAD M15 PRIMARY DATA + CAUSAL H1 MERGE + SESSION VWAP / 30m ORB
# ============================================================================
csv_file_m15 = _resolve_target(M15_PATH)
if not csv_file_m15.exists():
    raise FileNotFoundError(f"Could not find M15 CSV at {csv_file_m15}")

raw_df = pd.read_csv(csv_file_m15, sep=_detect_csv_sep(csv_file_m15))
raw_df.columns = [c.strip().capitalize() for c in raw_df.columns]
_dcol = next((c for c in raw_df.columns if c.lower() in ("date", "time", "datetime", "timestamp")), "Date")
raw_df["dt"] = _parse_xau_timestamps(raw_df[_dcol]) - pd.to_timedelta(DATA_SOURCE_UTC_OFFSET_HOURS, unit="h")
raw_df["dt"] = raw_df["dt"].dt.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT").dt.tz_convert(SESSION_TIMEZONE)
raw_df = raw_df.dropna(subset=["dt"]).copy()
raw_df["signal_dt"] = raw_df["dt"] + (pd.Timedelta(minutes=15) if M15_TIMESTAMP_CONVENTION == "bar_open" else pd.Timedelta(0))

for col in ["Open", "High", "Low", "Close", "Volume", "Spread"]:
    if col in raw_df.columns:
        raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")

if "Volume" in raw_df.columns:
    raw_df["Volume"] = raw_df["Volume"].clip(lower=0.0)
    raw_df["volume_observed"] = raw_df["Volume"].notna() & (raw_df["Volume"] > 0)
else:
    raw_df["Volume"] = np.nan
    raw_df["volume_observed"] = False

raw_df = raw_df.dropna(subset=["dt", "Open", "High", "Low", "Close"]).sort_values("dt").drop_duplicates("dt", keep="last").reset_index(drop=True)

latest_ts = raw_df["dt"].max()
data_start_ts = latest_ts - pd.DateOffset(years=DATA_YEARS)
FINAL_VALIDATION_START_UTC = latest_ts - pd.DateOffset(months=HOLDOUT_MONTHS)
df_m15 = raw_df[raw_df["dt"] >= data_start_ts].copy().reset_index(drop=True)
if df_m15.empty:
    raise ValueError("No M15 rows remain after applying DATA_YEARS.")

print(f"Selected {DATA_YEARS} year(s) from M15 CSV: {df_m15['dt'].min()} -> {df_m15['dt'].max()} ({len(df_m15):,} bars).")
print(f"Chronological Split: Development = {DATA_YEARS * 12 - HOLDOUT_MONTHS}m (before {FINAL_VALIDATION_START_UTC}) | Frozen Holdout = last {HOLDOUT_MONTHS}m.")

def _rma(s, n):
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()

def _wilder_atr(high, low, close, n=14):
    prev = close.shift(1)
    tr = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return _rma(tr, n)

def _wilder_dmi_adx(high, low, close, n=14):
    up = high.diff(); dn = -low.diff()
    plus_dm = up.where((up > dn) & (up > 0), 0.0)
    minus_dm = dn.where((dn > up) & (dn > 0), 0.0)
    atr_n = _wilder_atr(high, low, close, n)
    pdi = 100.0 * _rma(plus_dm, n) / atr_n.replace(0, np.nan)
    mdi = 100.0 * _rma(minus_dm, n) / atr_n.replace(0, np.nan)
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return pdi, mdi, _rma(dx, n)

def _wilder_rsi(close, n=14):
    diff = close.diff()
    rs = _rma(diff.clip(lower=0.0), n) / _rma((-diff).clip(lower=0.0), n).replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))

df_m15["open"], df_m15["high"], df_m15["low"], df_m15["close"], df_m15["volume"] = (
    df_m15["Open"], df_m15["High"], df_m15["Low"], df_m15["Close"], df_m15["Volume"]
)
df_m15["atr14"] = _wilder_atr(df_m15["High"], df_m15["Low"], df_m15["Close"], 14)
df_m15["ATR_14"] = df_m15["atr14"]
df_m15["ema20"] = df_m15["Close"].ewm(span=20, adjust=False, min_periods=20).mean()
df_m15["ema50"] = df_m15["Close"].ewm(span=50, adjust=False, min_periods=50).mean()
df_m15["ema200"] = df_m15["Close"].ewm(span=200, adjust=False, min_periods=200).mean()
df_m15["EMA_20"], df_m15["EMA_50"], df_m15["EMA_200"] = df_m15["ema20"], df_m15["ema50"], df_m15["ema200"]
df_m15["plus_di14"], df_m15["minus_di14"], df_m15["adx14"] = _wilder_dmi_adx(df_m15["High"], df_m15["Low"], df_m15["Close"], 14)
df_m15["rsi14"] = _wilder_rsi(df_m15["Close"], 14)
df_m15["rel_vol20"] = df_m15["Volume"] / df_m15["Volume"].rolling(20, min_periods=10).median().replace(0, np.nan)

# Causal Daily Session VWAP (tick-volume weighted) & 30-Minute London Opening Range (08:00-08:30 London)
df_m15["session_date"] = df_m15["dt"].dt.date
_tp_px = (df_m15["High"] + df_m15["Low"] + df_m15["Close"]) / 3.0
_v_eff = df_m15["Volume"].fillna(1.0).clip(lower=1.0)
df_m15["VWAP"] = (_tp_px * _v_eff).groupby(df_m15["session_date"]).cumsum() / _v_eff.groupby(df_m15["session_date"]).cumsum()

_ldn_hm = df_m15["dt"].dt.hour * 60 + df_m15["dt"].dt.minute
_is_ldn_or30 = (_ldn_hm >= 8 * 60) & (_ldn_hm < 8 * 60 + 30)  # First two M15 candles: 08:00 & 08:15
_ldn_or30_cnt = _is_ldn_or30.groupby(df_m15["session_date"]).cumsum()
_ldn_or30_hi = df_m15["High"].where(_is_ldn_or30).groupby(df_m15["session_date"]).cummax().where(_ldn_or30_cnt >= 2).groupby(df_m15["session_date"]).ffill()
_ldn_or30_lo = df_m15["Low"].where(_is_ldn_or30).groupby(df_m15["session_date"]).cummin().where(_ldn_or30_cnt >= 2).groupby(df_m15["session_date"]).ffill()
# Shift by 1 bar so opening-range levels are only used strictly AFTER the 08:15 candle closes (08:30+)
df_m15["or30_hi"] = _ldn_or30_hi.where(_ldn_hm >= 8 * 60 + 30)
df_m15["or30_lo"] = _ldn_or30_lo.where(_ldn_hm >= 8 * 60 + 30)

# --- Causal H1 Higher-Timeframe Alignment (H1 EMA50 / EMA200 + H1 ADX14, +60m shift) ---
csv_file_h1 = _resolve_target(H1_PATH)
if not csv_file_h1.exists() and H1_CSV_FALLBACK_PATH.exists():
    csv_file_h1 = H1_CSV_FALLBACK_PATH
if csv_file_h1.exists():
    h1_raw = pd.read_csv(csv_file_h1, sep=_detect_csv_sep(csv_file_h1))
    h1_raw.columns = [c.strip().capitalize() for c in h1_raw.columns]
    _h1_dcol = next((c for c in h1_raw.columns if c.lower() in ("date", "time", "datetime", "timestamp")), "Date")
    h1_raw["dt"] = _parse_xau_timestamps(h1_raw[_h1_dcol]) - pd.to_timedelta(DATA_SOURCE_UTC_OFFSET_HOURS, unit="h")
    h1_raw["dt"] = h1_raw["dt"].dt.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT").dt.tz_convert(SESSION_TIMEZONE)
    for _c in ("Open", "High", "Low", "Close"):
        if _c in h1_raw.columns: h1_raw[_c] = pd.to_numeric(h1_raw[_c], errors="coerce")
    h1_df = h1_raw.dropna(subset=["dt", "High", "Low", "Close"]).sort_values("dt").drop_duplicates("dt", keep="last").reset_index(drop=True)
    _h1_conv_use = H1_TIMESTAMP_CONVENTION
    h1_source = f"loaded from {csv_file_h1.name}"
else:
    h1_df = raw_df.set_index("dt").resample("60min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna().reset_index()
    _h1_conv_use = "bar_open"
    h1_source = "resampled from M15"

h1_df["H1_EMA_50"] = h1_df["Close"].ewm(span=50, adjust=False, min_periods=50).mean()
h1_df["H1_EMA_200"] = h1_df["Close"].ewm(span=200, adjust=False, min_periods=200).mean()
h1_df["H1_PDI"], h1_df["H1_MDI"], h1_df["H1_ADX_14"] = _wilder_dmi_adx(h1_df["High"], h1_df["Low"], h1_df["Close"], 14)
_h1_bull = (h1_df["Close"] > h1_df["H1_EMA_50"]) & (h1_df["H1_EMA_50"] > h1_df["H1_EMA_200"]) & (h1_df["H1_ADX_14"] >= 16.0)
_h1_bear = (h1_df["Close"] < h1_df["H1_EMA_50"]) & (h1_df["H1_EMA_50"] < h1_df["H1_EMA_200"]) & (h1_df["H1_ADX_14"] >= 16.0)
h1_df["h1_regime"] = np.where(_h1_bull, 1, np.where(_h1_bear, -1, 0)).astype(int)
h1_df["h1_ema50_bias"] = np.where(h1_df["Close"] > h1_df["H1_EMA_50"], 1, np.where(h1_df["Close"] < h1_df["H1_EMA_50"], -1, 0)).astype(int)

h1_aligned = h1_df[["dt", "H1_EMA_50", "H1_EMA_200", "H1_ADX_14", "h1_regime", "h1_ema50_bias"]].copy()
h1_aligned["h1_dt_available"] = h1_aligned["dt"] + (pd.Timedelta(minutes=60) if _h1_conv_use == "bar_open" else pd.Timedelta(0))
df_m15 = pd.merge_asof(
    df_m15.sort_values("dt"),
    h1_aligned[["h1_dt_available", "H1_EMA_50", "H1_EMA_200", "H1_ADX_14", "h1_regime", "h1_ema50_bias"]].sort_values("h1_dt_available"),
    left_on="signal_dt", right_on="h1_dt_available", direction="backward",
)
df_m15["h1_regime"] = df_m15["h1_regime"].fillna(0).astype(int)
df_m15["h1_ema50_bias"] = df_m15["h1_ema50_bias"].fillna(0).astype(int)

# --- GRAPH 1: Latest 30d M15 Candlesticks + Indicators + ATR(14) ---
_plot_cut = df_m15["dt"].max() - pd.Timedelta(days=PLOT_RECENT_DAYS)
plot_df = df_m15[df_m15["dt"] >= _plot_cut].copy()
if not plot_df.empty:
    _plot_df = _plot_thin(plot_df, PLOT_MAX_POINTS).copy()
    _plot_x = mdates.date2num(pd.to_datetime(_plot_df["dt"]).dt.to_pydatetime())
    _p_start_str = pd.Timestamp(plot_df["dt"].min()).strftime("%Y-%m-%d")
    _p_end_str = pd.Timestamp(plot_df["dt"].max()).strftime("%Y-%m-%d")
    fig_candles, (_ax_price, _ax_atr) = plt.subplots(2, 1, figsize=(14, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}, constrained_layout=True)
    fig_candles.suptitle(f"XAUUSD M15: latest {PLOT_RECENT_DAYS} days ({_p_start_str} to {_p_end_str}) | Latest Close=${float(plot_df['Close'].iloc[-1]):,.2f}")
    _wicks = [[(_plot_x[i], float(lo)), (_plot_x[i], float(hi))] for i, (lo, hi) in enumerate(zip(_plot_df["Low"], _plot_df["High"]))]
    _ax_price.add_collection(LineCollection(_wicks, colors="#59636e", linewidths=0.55))
    _cw = np.median(np.diff(_plot_x)) * 0.68 if len(_plot_x) > 1 else 0.005
    for _x, _o, _c in zip(_plot_x, _plot_df["Open"], _plot_df["Close"]):
        _color = "#14866d" if _c >= _o else "#d1495b"
        _ax_price.add_patch(Rectangle((_x - _cw / 2, min(_o, _c)), _cw, max(abs(float(_c) - float(_o)), 0.001), facecolor=_color, edgecolor=_color, linewidth=0.3))
    for _col, _label, _color, _style in [("VWAP","VWAP","#e0a800","-"),("EMA_20","EMA20","#00a6c8","-"),("EMA_50","EMA50","#d81b60","-"),("H1_EMA_50","H1 EMA50","#2e8b57","--")]:
        if _col in _plot_df: _ax_price.plot(_plot_x, _plot_df[_col], label=_label, color=_color, linewidth=0.9, linestyle=_style)
    _ax_price.set_ylabel("Gold price (USD)"); _ax_price.grid(alpha=0.2); _ax_price.legend(fontsize=7, ncol=4, loc="upper left")
    _ax_atr.plot(_plot_x, _plot_df["ATR_14"], color="#7a3e9d", linewidth=0.8)
    _ax_atr.axhline(MIN_ATR_FILTER, color="#cf5c5c", linestyle="--", linewidth=0.7, label=f"Min ATR (${MIN_ATR_FILTER:.2f})")
    _ax_atr.set_ylabel("ATR(14)"); _ax_atr.grid(alpha=0.2); _ax_atr.legend(fontsize=7, loc="upper left")
    _ax_atr.xaxis_date(); _ax_atr.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig_candles.autofmt_xdate(); plt.show(); plt.close(fig_candles)

# --- Holidays & Weekend / Daily Close Hard Locks (America/New_York) ---
def _easter_sunday(year):
    a = year % 19; b = year // 100; c = year % 100
    d = b // 4; e = b % 4; f = (b + 8) // 25; g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4; k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return pd.Timestamp(year=year, month=month, day=day).date()

def _build_major_market_holidays(years):
    hols = set()
    for y in sorted(set(int(yr) for yr in years)):
        for d in (24, 25, 26, 31): hols.add(pd.Timestamp(year=y, month=12, day=d).date())
        for d in (1, 2): hols.add(pd.Timestamp(year=y, month=1, day=d).date())
        hols.add((pd.Timestamp(_easter_sunday(y)) - pd.Timedelta(days=2)).date())
        jul4 = pd.Timestamp(year=y, month=7, day=4); hols.add(jul4.date())
        if jul4.dayofweek == 5: hols.add(pd.Timestamp(year=y, month=7, day=3).date())
        elif jul4.dayofweek == 6: hols.add(pd.Timestamp(year=y, month=7, day=5).date())
        nov1 = pd.Timestamp(year=y, month=11, day=1)
        thanksgiving = nov1 + pd.Timedelta(days=((3 - nov1.dayofweek) % 7) + 21)
        hols.add(thanksgiving.date()); hols.add((thanksgiving + pd.Timedelta(days=1)).date())
        may31 = pd.Timestamp(year=y, month=5, day=31)
        hols.add((may31 - pd.Timedelta(days=(may31.dayofweek - 0) % 7)).date())
        sep1 = pd.Timestamp(year=y, month=9, day=1)
        hols.add((sep1 + pd.Timedelta(days=(0 - sep1.dayofweek) % 7)).date())
    return hols

_sig_et = df_m15["signal_dt"].dt.tz_convert("America/New_York")
_bar_et = df_m15["dt"].dt.tz_convert("America/New_York")
df_m15["et_dow"] = _bar_et.dt.dayofweek.astype(int)
df_m15["et_min"] = (_bar_et.dt.hour * 60 + _bar_et.dt.minute).astype(int)
df_m15["sig_et_dow"] = _sig_et.dt.dayofweek.astype(int)
df_m15["sig_et_min"] = (_sig_et.dt.hour * 60 + _sig_et.dt.minute).astype(int)

WEEKEND_BLOCK_ENTRY_ET_MIN = 15 * 60 + 30
WEEKEND_FLATTEN_ET_MIN     = 16 * 60 + 30
DAILY_CLOSE_BLOCK_ET_MIN   = 16 * 60
DAILY_CLOSE_FLATTEN_ET_MIN = 16 * 60 + 45

_all_years = sorted(set(_bar_et.dt.year.unique()).union(set(_sig_et.dt.year.unique())))
MAJOR_MARKET_HOLIDAYS_ET = _build_major_market_holidays(range(min(_all_years) - 1, max(_all_years) + 2))
df_m15["is_holiday"] = _bar_et.dt.date.isin(MAJOR_MARKET_HOLIDAYS_ET) | _sig_et.dt.date.isin(MAJOR_MARKET_HOLIDAYS_ET)
df_m15["is_weekend"] = (
    df_m15["et_dow"].isin([5, 6]) | df_m15["sig_et_dow"].isin([5, 6])
    | ((df_m15["sig_et_dow"] == 4) & (df_m15["sig_et_min"] >= WEEKEND_BLOCK_ENTRY_ET_MIN))
    | ((df_m15["et_dow"] == 4) & (df_m15["et_min"] >= WEEKEND_BLOCK_ENTRY_ET_MIN))
)
df_m15["is_market_locked"] = df_m15["is_weekend"] | df_m15["is_holiday"]
df_m15["is_weekday_open"] = ~df_m15["is_market_locked"]

_utc_dt = df_m15["dt"].dt.tz_convert("UTC")
_utc_min = _utc_dt.dt.hour * 60 + _utc_dt.dt.minute
df_m15["broker_open"] = df_m15["is_weekday_open"] & (~((_utc_min >= 23 * 60 + 58) | (_utc_min < 1 * 60 + 5)))
df_m15["utc_hour"] = _utc_dt.dt.hour.astype(int)

_london_tf = df_m15["signal_dt"].dt.hour + df_m15["signal_dt"].dt.minute / 60.0
df_m15["in_london_plus_overlap"] = df_m15["broker_open"] & (_london_tf >= 8.0) & (_london_tf < 17.0)
df_m15["in_ldn_ny"] = df_m15["broker_open"] & (_london_tf >= 8.0) & (_london_tf <= 21.0)
df_m15["in_all_sessions"] = df_m15["broker_open"]
df_m15["session_ok"] = df_m15["in_all_sessions"]

bt = df_m15.copy().sort_values("dt").reset_index(drop=True)
bt["spread_usd"] = BROKER_SPREAD_USD_PER_OZ
RESEARCH_END_IDX = int(bt["dt"].searchsorted(FINAL_VALIDATION_START_UTC, side="left"))

SESSION_MASKS = {
    "LONDON_OVERLAP": bt["in_london_plus_overlap"].to_numpy(dtype=bool),
    "LONDON_PLUS_OVERLAP": bt["in_london_plus_overlap"].to_numpy(dtype=bool),
    "LDN_NY": bt["in_ldn_ny"].to_numpy(dtype=bool),
    "LONDON_NY": bt["in_ldn_ny"].to_numpy(dtype=bool),
    "DUAL_SESSION_HYBRID": bt["in_ldn_ny"].to_numpy(dtype=bool),
    "ALL_SESSIONS": bt["in_all_sessions"].to_numpy(dtype=bool),
}
IN_OVERLAP_ARR = bt["in_london_plus_overlap"].to_numpy(dtype=bool)
print(f"[H1 ALIGNMENT] {h1_source} | Dev Bull={(bt.iloc[:RESEARCH_END_IDX]['h1_regime']==1).mean()*100:.1f}% | Bear={(bt.iloc[:RESEARCH_END_IDX]['h1_regime']==-1).mean()*100:.1f}%")
print(f"[HOLDOUT SPLIT] RESEARCH_END_IDX={RESEARCH_END_IDX:,} / {len(bt):,} bars (Holdout starts {FINAL_VALIDATION_START_UTC})")
# Automated True-UTC Intraday Volatility Peak Check (Andersen & Bollerslev 1998 parity)
_utc_hr_tr = bt.iloc[:RESEARCH_END_IDX].assign(_tr_bps=(bt.iloc[:RESEARCH_END_IDX]["High"] - bt.iloc[:RESEARCH_END_IDX]["Low"]) / bt.iloc[:RESEARCH_END_IDX]["Close"].clip(lower=1.0) * 10000.0).groupby("utc_hour")["_tr_bps"].mean()
_peak_utc_hr = int(_utc_hr_tr.idxmax()) if not _utc_hr_tr.empty else -1
print(f"[UTC ALIGNMENT CHECK] Offset=-{DATA_SOURCE_UTC_OFFSET_HOURS:g}h | Peak Intraday Vol Hour = {_peak_utc_hr:02d}:00 UTC (expected 13:00-14:00 UTC US macro spike)")

# ============================================================================
# 3. CORE BASELINE M15 STRATEGIES (PRODUCTION PIPELINE)
# ============================================================================
def generate_m15_trend_pullback(df):
    atr = df["atr14"].replace(0, np.nan)
    ema = df["ema20"]
    atr_band_ok = ((atr >= atr.rolling(200, min_periods=50).quantile(0.10)) & (atr <= atr.rolling(200, min_periods=50).quantile(0.90))).fillna(True)
    body = (df["close"] - df["open"]).abs()
    l_wick = np.minimum(df["open"], df["close"]) - df["low"]
    u_wick = df["high"] - np.maximum(df["open"], df["close"])
    slope = ema.diff() / atr
    depth = pd.Series(np.where(df["low"] <= ema, (ema - df["low"]).abs(), (df["high"] - ema).abs()) / atr, index=df.index)
    dist = (df["close"] - ema).abs() / atr
    common = ((df["adx14"] >= 18.0).fillna(False) & (body / atr >= 0.10).fillna(False) & (depth <= 1.25).fillna(False) & (dist <= 1.00).fillna(False) & df["broker_open"].fillna(False))
    l = common & (df["plus_di14"] > df["minus_di14"]) & (df["close"] > df["ema200"]) & atr_band_ok & (slope > 0) & (df["low"] <= ema) & (df["close"] > ema) & (df["close"] > df["open"]) & ((l_wick / body.replace(0, np.nan)) >= 1.00).fillna(False)
    s = common & (df["minus_di14"] > df["plus_di14"]) & (df["close"] < df["ema200"]) & atr_band_ok & (slope < 0) & (df["high"] >= ema) & (df["close"] < ema) & (df["close"] < df["open"]) & ((u_wick / body.replace(0, np.nan)) >= 1.00).fillna(False)
    return l, s

def generate_m15_volatility_expansion(df):
    atr = df["atr14"].replace(0, np.nan)
    bb_mid = df["close"].rolling(20, min_periods=20).mean()
    bb_sd = df["close"].rolling(20, min_periods=20).std()
    bb_width = (4.0 * bb_sd / bb_mid.replace(0, np.nan)).abs()
    compression = bb_width.rolling(200, min_periods=50).rank(pct=True) <= 0.35
    atr_ratio = atr / atr.rolling(20, min_periods=20).median().replace(0, np.nan)
    vol_ratio = df["rel_vol20"]
    body_atr = (df["close"] - df["open"]).abs() / atr
    prev_hi = df["high"].rolling(16, min_periods=16).max().shift(1)
    prev_lo = df["low"].rolling(16, min_periods=16).min().shift(1)
    atr_cap_ok = (atr <= atr.rolling(200, min_periods=50).quantile(0.90)).fillna(True)
    common = (compression.shift(1).fillna(False) & (atr_ratio >= 1.15).fillna(False) & (body_atr >= 0.65).fillna(False) & (vol_ratio >= 1.05).fillna(False) & df["volume_observed"].fillna(False) & (df["adx14"] >= 18.0).fillna(False) & df["broker_open"].fillna(False))
    l = common & (df["plus_di14"] > df["minus_di14"]) & (df["close"] > df["ema200"]) & atr_cap_ok & (df["close"] > prev_hi + 0.20 * atr) & (df["close"] > df["ema20"])
    s = common & (df["minus_di14"] > df["plus_di14"]) & (df["close"] < df["ema200"]) & atr_cap_ok & (df["close"] < prev_lo - 0.20 * atr) & (df["close"] < df["ema20"])
    return l, s

# ============================================================================
# 3B. ISOLATED CELL 1 TECHNICAL INDICATOR-GROUP LAB & IMPROVED TP/VE (NOT REWIRED YET!)
#     Mirrors M5's proven Indicator-Group Ablation methodology on M15:
#       - Base M15 Technical Engine: VWAP + EMA20/EMA50 + EMA Slopes + Pullback Candle
#       - 9 Indicator-Group Ablations: BASELINE, ATR_REL_VOL, ADX_DMI, ATR_REL_VOL_ADX,
#         RSI_MOMENTUM, MACD_HIST, SUPERTREND_H1, DONCHIAN_POS, BB_EXPANSION_ADX
#       - 3 Improved TP & VE Variants: Wide SL (2.0 ATR), VWAP alignment, relaxed VE cadence
# ============================================================================
def _compute_m15_technical_indicators(df):
    atr = df["atr14"].replace(0, np.nan)
    close = df["close"]
    ema20, ema50 = df["ema20"], df["ema50"]

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd_line = ema12 - ema26
    macd_sig  = macd_line.ewm(span=9, adjust=False, min_periods=9).mean()
    macd_hist = macd_line - macd_sig

    # Causal SuperTrend (10, 3.0)
    st_atr = _wilder_atr(df["high"], df["low"], close, 10)
    hl2 = (df["high"] + df["low"]) / 2.0
    ub = (hl2 + 3.0 * st_atr).to_numpy(float)
    lb = (hl2 - 3.0 * st_atr).to_numpy(float)
    cl = close.to_numpy(float)
    n = len(df)
    f_ub, f_lb = ub.copy(), lb.copy()
    st_dir = np.zeros(n, dtype=np.int8)
    for i in range(1, n):
        if np.isnan(ub[i]) or np.isnan(lb[i]):
            continue
        f_ub[i] = ub[i] if (np.isnan(f_ub[i-1]) or ub[i] < f_ub[i-1] or cl[i-1] > f_ub[i-1]) else f_ub[i-1]
        f_lb[i] = lb[i] if (np.isnan(f_lb[i-1]) or lb[i] > f_lb[i-1] or cl[i-1] < f_lb[i-1]) else f_lb[i-1]
        if st_dir[i-1] <= 0:
            st_dir[i] = 1 if cl[i] > f_ub[i] else -1
        else:
            st_dir[i] = -1 if cl[i] < f_lb[i] else 1

    # Donchian 20-bar midpoint position
    dc_hi = df["high"].rolling(20, min_periods=20).max().shift(1)
    dc_lo = df["low"].rolling(20, min_periods=20).min().shift(1)
    dc_mid = (dc_hi + dc_lo) / 2.0

    # Bollinger Band Width expansion
    bb_mid = close.rolling(20, min_periods=20).mean()
    bb_sd  = close.rolling(20, min_periods=20).std()
    bb_w   = (4.0 * bb_sd / bb_mid.replace(0, np.nan)).abs()
    bb_w_med = bb_w.rolling(50, min_periods=20).median().shift(1)

    # M15 Base Technical Engine (ported from M5 winning VWAP + EMA20/50 + slope + pullback)
    ema20_slope = (ema20 - ema20.shift(3)) / atr
    ema50_slope = (ema50 - ema50.shift(3)) / atr
    body = (close - df["open"]).abs()
    l_wick = np.minimum(df["open"], close) - df["low"]
    u_wick = df["high"] - np.maximum(df["open"], close)
    vol_ok = (atr >= MIN_ATR_FILTER) & ((atr / close.replace(0, np.nan)) >= MIN_NATR_FILTER) & df["broker_open"].fillna(False)

    l_reg = (close > df["VWAP"]) & (ema20 > ema50) & (ema20_slope > 0.04) & (ema50_slope > 0.02)
    s_reg = (close < df["VWAP"]) & (ema20 < ema50) & (ema20_slope < -0.04) & (ema50_slope < -0.02)
    l_pb  = (df["low"] <= ema20 + 0.15 * atr) & (df["low"] >= ema50 - 0.25 * atr) & (close > ema20) & (close > df["open"]) & ((body >= 0.22 * atr) | (l_wick >= 1.1 * body))
    s_pb  = (df["high"] >= ema20 - 0.15 * atr) & (df["high"] <= ema50 + 0.25 * atr) & (close < ema20) & (close < df["open"]) & ((body >= 0.22 * atr) | (u_wick >= 1.1 * body))

    base_l = (l_reg & l_pb & vol_ok).fillna(False).to_numpy(bool)
    base_s = (s_reg & s_pb & vol_ok).fillna(False).to_numpy(bool)

    atr_rel_vol_ok = ((df["rel_vol20"] >= 1.00) & (atr >= atr.rolling(20, min_periods=10).median().shift(1))).fillna(False).to_numpy(bool)
    adx_l = ((df["adx14"] >= 20.0) & (df["plus_di14"] > df["minus_di14"])).fillna(False).to_numpy(bool)
    adx_s = ((df["adx14"] >= 20.0) & (df["minus_di14"] > df["plus_di14"])).fillna(False).to_numpy(bool)
    rsi_l = ((df["rsi14"] >= 52.0) & (df["rsi14"] <= 72.0)).fillna(False).to_numpy(bool)
    rsi_s = ((df["rsi14"] <= 48.0) & (df["rsi14"] >= 28.0)).fillna(False).to_numpy(bool)
    macd_l = ((macd_hist > 0) & (macd_hist > macd_hist.shift(1))).fillna(False).to_numpy(bool)
    macd_s = ((macd_hist < 0) & (macd_hist < macd_hist.shift(1))).fillna(False).to_numpy(bool)
    st_l = (st_dir == 1) & (df["h1_ema50_bias"].to_numpy(int) == 1)
    st_s = (st_dir == -1) & (df["h1_ema50_bias"].to_numpy(int) == -1)
    dc_l = (close > dc_mid).fillna(False).to_numpy(bool)
    dc_s = (close < dc_mid).fillna(False).to_numpy(bool)
    bb_exp = (bb_w >= 1.05 * bb_w_med).fillna(False).to_numpy(bool)

    return {
        "IND_BASELINE":        (base_l, base_s),
        "IND_ATR_REL_VOL":     (base_l & atr_rel_vol_ok, base_s & atr_rel_vol_ok),
        "IND_ADX_DMI":         (base_l & adx_l, base_s & adx_s),
        "IND_ATR_REL_VOL_ADX": (base_l & atr_rel_vol_ok & adx_l, base_s & atr_rel_vol_ok & adx_s),
        "IND_RSI_MOM":         (base_l & rsi_l, base_s & rsi_s),
        "IND_MACD_HIST":       (base_l & macd_l, base_s & macd_s),
        "IND_SUPERTREND_H1":   (base_l & st_l, base_s & st_s),
        "IND_DONCHIAN_POS":    (base_l & dc_l, base_s & dc_s),
        "IND_BB_EXP_ADX":      (base_l & bb_exp & adx_l, base_s & bb_exp & adx_s),
        "IND_ALL_CORE_COMBO":  (base_l & adx_l & rsi_l & macd_l & st_l, base_s & adx_s & rsi_s & macd_s & st_s),
    }

def generate_imp_ve_cadence(df):
    """Improved Volatility Expansion: relaxes 35th->45th pct BB squeeze & 0.65->0.45 body/ATR to boost yearly trades while preserving VE edge."""
    atr = df["atr14"].replace(0, np.nan)
    bb_mid = df["close"].rolling(20, min_periods=20).mean()
    bb_sd  = df["close"].rolling(20, min_periods=20).std()
    bb_w   = (4.0 * bb_sd / bb_mid.replace(0, np.nan)).abs()
    comp   = bb_w.rolling(200, min_periods=50).rank(pct=True) <= 0.45
    atr_r  = atr / atr.rolling(20, min_periods=20).median().replace(0, np.nan)
    body_a = (df["close"] - df["open"]).abs() / atr
    prev_hi = df["high"].rolling(14, min_periods=14).max().shift(1)
    prev_lo = df["low"].rolling(14, min_periods=14).min().shift(1)
    atr_cap = (atr <= atr.rolling(200, min_periods=50).quantile(0.90)).fillna(True)
    common = (comp.shift(1).fillna(False) & (atr_r >= 1.10).fillna(False) & (body_a >= 0.45).fillna(False) & (df["rel_vol20"] >= 1.00).fillna(False) & (df["adx14"] >= 18.0).fillna(False) & df["broker_open"].fillna(False))
    l = common & (df["plus_di14"] > df["minus_di14"]) & (df["close"] > df["ema200"]) & (df["close"] > df["VWAP"]) & atr_cap & (df["close"] > prev_hi + 0.15 * atr) & (df["close"] > df["ema20"])
    s = common & (df["minus_di14"] > df["plus_di14"]) & (df["close"] < df["ema200"]) & (df["close"] < df["VWAP"]) & atr_cap & (df["close"] < prev_lo - 0.15 * atr) & (df["close"] < df["ema20"])
    return l.to_numpy(bool), s.to_numpy(bool)

def generate_imp_tp_vwap(df):
    """Improved Trend Pullback: adds VWAP alignment & EMA200/ADX quality filter (paired with wide SL=2.0 ATR)."""
    tp_l, tp_s = generate_m15_trend_pullback(df)
    l = (tp_l & (df["close"] > df["VWAP"])).fillna(False).to_numpy(bool)
    s = (tp_s & (df["close"] < df["VWAP"])).fillna(False).to_numpy(bool)
    return l, s

TP_LONG_ARR,  TP_SHORT_ARR  = [x.to_numpy(bool) for x in generate_m15_trend_pullback(bt)]
VE_LONG_ARR,  VE_SHORT_ARR  = [x.to_numpy(bool) for x in generate_m15_volatility_expansion(bt)]
M15_IND_SIGNALS             = _compute_m15_technical_indicators(bt)
IMP_VE_L,     IMP_VE_S      = generate_imp_ve_cadence(bt)
IMP_TP_L,     IMP_TP_S      = generate_imp_tp_vwap(bt)

print(f"[RAW BASELINE SIGNALS (5Y)] TP={int(TP_LONG_ARR.sum()+TP_SHORT_ARR.sum()):,} | VE={int(VE_LONG_ARR.sum()+VE_SHORT_ARR.sum()):,}")
print(f"[RAW M15 INDICATOR SIGNALS (5Y)] BASE={int(M15_IND_SIGNALS['IND_BASELINE'][0].sum()+M15_IND_SIGNALS['IND_BASELINE'][1].sum()):,} | "
      f"ATR_REL_VOL_ADX={int(M15_IND_SIGNALS['IND_ATR_REL_VOL_ADX'][0].sum()+M15_IND_SIGNALS['IND_ATR_REL_VOL_ADX'][1].sum()):,} | "
      f"SUPERTREND_H1={int(M15_IND_SIGNALS['IND_SUPERTREND_H1'][0].sum()+M15_IND_SIGNALS['IND_SUPERTREND_H1'][1].sum()):,} | "
      f"IMP_VE={int(IMP_VE_L.sum()+IMP_VE_S.sum()):,}")

OPEN_ARR   = bt["Open"].to_numpy(dtype=np.float64)
HIGH_ARR   = bt["High"].to_numpy(dtype=np.float64)
LOW_ARR    = bt["Low"].to_numpy(dtype=np.float64)
CLOSE_ARR  = bt["Close"].to_numpy(dtype=np.float64)
ATR_ARR    = bt["ATR_14"].to_numpy(dtype=np.float64)
VWAP_ARR   = bt["VWAP"].to_numpy(dtype=np.float64)
SPREAD_ARR = bt["spread_usd"].to_numpy(dtype=np.float64)
DT_ARR     = bt["dt"].to_numpy()
SIG_DT_ARR = bt["signal_dt"].to_numpy()
H1_REG_ARR = bt["h1_regime"].to_numpy(dtype=np.int8)
UTC_HR_ARR = bt["utc_hour"].to_numpy(dtype=np.int16)
ET_DOW_ARR = bt["et_dow"].to_numpy(dtype=np.int8)
ET_MIN_ARR = bt["et_min"].to_numpy(dtype=np.int16)
SIG_ET_MIN = bt["sig_et_min"].to_numpy(dtype=np.int16)
IS_HOL_ARR = bt["is_holiday"].to_numpy(dtype=bool)
IS_LOCKED  = bt["is_market_locked"].to_numpy(dtype=bool)

def _parse_block_hours(val):
    if val is None or (isinstance(val, float) and np.isnan(val)): return None
    if isinstance(val, (tuple, list, set)):
        out = tuple(int(x) for x in val if str(x).strip() != "")
        return out if out else None
    s = str(val).strip()
    if not s or s.lower() in ("none", "nan", ""): return None
    parts = [int(x.strip()) for x in s.replace("(","").replace(")","").replace("[","").replace("]","").split(",") if x.strip()]
    return tuple(parts) if parts else None

def _build_m15_signals(strategy_family, session_mode="LDN_NY", use_h1_trend=False, block_utc_hours=None):
    ses_mask = SESSION_MASKS.get(session_mode, SESSION_MASKS["ALL_SESSIONS"]).copy()
    bhrs = _parse_block_hours(block_utc_hours)
    if bhrs: ses_mask &= (~np.isin(UTC_HR_ARR, list(bhrs)))
    ses_mask &= (~((SIG_ET_MIN >= DAILY_CLOSE_BLOCK_ET_MIN) & (SIG_ET_MIN < 18 * 60))) & (~IS_LOCKED)
    h1_l = (H1_REG_ARR == 1) if use_h1_trend else np.ones(len(bt), dtype=bool)
    h1_s = (H1_REG_ARR == -1) if use_h1_trend else np.ones(len(bt), dtype=bool)

    fam = str(strategy_family).upper()
    if fam in ("M15_TREND_PULLBACK", "TP"):
        l, s = TP_LONG_ARR & ses_mask & h1_l, TP_SHORT_ARR & ses_mask & h1_s
        tag = np.where(l | s, "TP", "")
    elif fam in ("M15_VOLATILITY_EXPANSION", "VE"):
        l, s = VE_LONG_ARR & ses_mask & h1_l, VE_SHORT_ARR & ses_mask & h1_s
        tag = np.where(l | s, "VE", "")
    elif fam in ("M15_DUAL_HYBRID", "DUAL_HYBRID"):
        vl, vs = VE_LONG_ARR & ses_mask & h1_l, VE_SHORT_ARR & ses_mask & h1_s
        tl, ts = TP_LONG_ARR & ses_mask & h1_l & (~(vl | vs)), TP_SHORT_ARR & ses_mask & h1_s & (~(vl | vs))
        l, s = vl | tl, vs | ts
        tag = np.where(vl | vs, "VE", np.where(tl | ts, "TP", ""))
    elif fam in M15_IND_SIGNALS:
        bl, bs = M15_IND_SIGNALS[fam]
        l, s = bl & ses_mask & h1_l, bs & ses_mask & h1_s
        tag = np.where(l | s, fam, "")
    elif fam == "IMP_VE_CADENCE":
        l, s = IMP_VE_L & ses_mask & h1_l, IMP_VE_S & ses_mask & h1_s
        tag = np.where(l | s, "IMP_VE", "")
    elif fam == "IMP_TP_VWAP":
        l, s = IMP_TP_L & ses_mask & h1_l, IMP_TP_S & ses_mask & h1_s
        tag = np.where(l | s, "IMP_TP", "")
    elif fam == "IMP_DUAL_HYBRID_VWAP":
        vl, vs = IMP_VE_L & ses_mask & h1_l, IMP_VE_S & ses_mask & h1_s
        tl, ts = IMP_TP_L & ses_mask & h1_l & (~(vl | vs)), IMP_TP_S & ses_mask & h1_s & (~(vl | vs))
        l, s = vl | tl, vs | ts
        tag = np.where(vl | vs, "IMP_VE", np.where(tl | ts, "IMP_TP", ""))
    elif fam == "PORTFOLIO_ST_DUAL":
        # Orthogonal 1-pos-at-a-time hybrid: high-WR IMP_DUAL_HYBRID_VWAP + high-cadence IND_SUPERTREND_H1
        vl, vs = IMP_VE_L & ses_mask & h1_l, IMP_VE_S & ses_mask & h1_s
        tl, ts = IMP_TP_L & ses_mask & h1_l & (~(vl | vs)), IMP_TP_S & ses_mask & h1_s & (~(vl | vs))
        dl, ds = vl | tl, vs | ts
        stl_raw, sts_raw = M15_IND_SIGNALS["IND_SUPERTREND_H1"]
        stl = stl_raw & ses_mask & h1_l & (~(dl | ds))
        sts = sts_raw & ses_mask & h1_s & (~(dl | ds))
        l, s = dl | stl, ds | sts
        tag = np.where(dl | ds, "IMP_DUAL", np.where(stl | sts, "ST_H1", ""))
    else:
        raise ValueError(f"Unknown M15 strategy family: {strategy_family}")
    return l, s, tag

# ============================================================================
# 4. CAUSAL M15 BACKTEST ENGINE (HARD INSOLVENCY FLOOR AT $0, CLAMPED DD <= 100%)
# ============================================================================
def _run_m15_backtest(
    strategy_family="M15_VOLATILITY_EXPANSION", session_mode="LONDON_OVERLAP",
    sl_mult=1.15, tp_mult=1.55, late_ny_tp_mult=None, use_h1_trend=False,
    block_utc_hours=None, be_trigger_r=1.0, be_lock_r=0.20, tsl_atr=None,
    max_hold=16, cooldown_bars=1, start_idx=0, end_idx=None,
    fixed_lot=FIXED_LOT_SIZE, risk_pct=None, dd_circuit_pct=None,
    dd_throttle_pct=15.0, dd_throttle_factor=0.5, daily_loss_limit_pct=None,
    risk_gate_pct=None, init_balance=INITIAL_ACCOUNT_BALANCE_USD,
    flatten_daily_close=True, allow_mask=None, news_block_mask=None,
    news_flatten_mask=None, run_label="M15_RUN",
):
    n_total = len(bt)
    hi_bound = min(n_total - 1, int(end_idx) if end_idx is not None else n_total - 1)
    lo_bound = max(0, int(start_idx))

    long_sig, short_sig, sleeve_tag = _build_m15_signals(strategy_family, session_mode, use_h1_trend, block_utc_hours)
    if allow_mask is not None:
        am = np.asarray(allow_mask, dtype=bool); long_sig &= am; short_sig &= am
    if news_block_mask is not None:
        nb = np.asarray(news_block_mask, dtype=bool); long_sig &= (~nb); short_sig &= (~nb)

    bal = float(init_balance); peak_eq = bal
    trades, eq_rows = [], []
    next_allowed_i, halted, pos = lo_bound, False, None
    cur_utc_day, day_start_bal, daily_halted = None, bal, False
    risk_gate_skips = peak_dd_skips = daily_halt_skips = 0

    for bar in range(lo_bound, hi_bound + 1):
        b_day = pd.Timestamp(DT_ARR[bar]).date()
        if b_day != cur_utc_day:
            cur_utc_day = b_day; day_start_bal = bal; daily_halted = False

        if pos is not None:
            side, entry_px, tp_px, lots = pos["side"], pos["entry_px"], pos["tp_px"], pos["lots"]
            oz, atr_e, init_sl_dist, sp = lots * CONTRACT_SIZE_OZ, pos["entry_atr"], pos["init_sl_dist"], SPREAD_ARR[bar]
            prev_b = bar - 1
            if prev_b > pos["entry_bar"]:
                if side == 1:
                    pos["best_fav"] = max(pos["best_fav"], HIGH_ARR[prev_b])
                    fav_r = (pos["best_fav"] - entry_px) / max(init_sl_dist, 1e-9)
                    if be_trigger_r is not None and fav_r >= float(be_trigger_r):
                        lp = entry_px + float(be_lock_r) * init_sl_dist
                        if lp > pos["sl_px"]: pos["sl_px"] = lp; pos["sl_kind"] = "BE"
                    if tsl_atr is not None and fav_r >= 1.0:
                        ct = pos["best_fav"] - float(tsl_atr) * atr_e
                        if ct > pos["sl_px"]: pos["sl_px"] = ct; pos["sl_kind"] = "TSL"
                else:
                    pos["best_fav"] = min(pos["best_fav"], LOW_ARR[prev_b])
                    fav_r = (entry_px - pos["best_fav"]) / max(init_sl_dist, 1e-9)
                    if be_trigger_r is not None and fav_r >= float(be_trigger_r):
                        lp = entry_px - float(be_lock_r) * init_sl_dist
                        if lp < pos["sl_px"]: pos["sl_px"] = lp; pos["sl_kind"] = "BE"
                    if tsl_atr is not None and fav_r >= 1.0:
                        ct = pos["best_fav"] + float(tsl_atr) * atr_e
                        if ct < pos["sl_px"]: pos["sl_px"] = ct; pos["sl_kind"] = "TSL"

            sl_px, exit_px, exit_reason = pos["sl_px"], None, None
            hit_sl = (LOW_ARR[bar] <= sl_px) if side == 1 else (HIGH_ARR[bar] >= sl_px)
            hit_tp = (HIGH_ARR[bar] >= tp_px) if side == 1 else (LOW_ARR[bar] <= tp_px)
            is_fri_flat = (ET_DOW_ARR[bar] == 4 and ET_MIN_ARR[bar] >= WEEKEND_FLATTEN_ET_MIN)
            is_day_flat = flatten_daily_close and (ET_MIN_ARR[bar] >= DAILY_CLOSE_FLATTEN_ET_MIN and ET_MIN_ARR[bar] < 18 * 60)
            is_news_flat = (news_flatten_mask is not None and bool(news_flatten_mask[bar]))

            adv_px = LOW_ARR[bar] if side == 1 else HIGH_ARR[bar]
            adv_pnl = (adv_px - entry_px) * side * oz
            pos["max_adverse_usd"] = max(pos["max_adverse_usd"], max(0.0, -adv_pnl) + sp * oz)
            lev = _valetax_effective_leverage(bal)
            ml_pct = ((bal + adv_pnl) / max((entry_px * oz / lev) if lev > 0 else 1e9, 1e-9)) * 100.0

            if ml_pct <= BROKER_STOP_OUT_LEVEL_PCT: exit_px, exit_reason = adv_px, "MARGIN_STOP_OUT"
            elif hit_sl and hit_tp: exit_px, exit_reason = sl_px, pos["sl_kind"]
            elif hit_sl: exit_px, exit_reason = sl_px, pos["sl_kind"]
            elif hit_tp: exit_px, exit_reason = tp_px, "TP"
            elif is_news_flat: exit_px, exit_reason = CLOSE_ARR[bar], "NEWS_FLATTEN"
            elif is_fri_flat or IS_HOL_ARR[bar]: exit_px, exit_reason = CLOSE_ARR[bar], "WEEKEND_FLATTEN"
            elif is_day_flat: exit_px, exit_reason = CLOSE_ARR[bar], "DAILY_FLATTEN"
            elif (bar - pos["entry_bar"]) >= int(max_hold): exit_px, exit_reason = CLOSE_ARR[bar], "TIME"
            elif bar == hi_bound: exit_px, exit_reason = CLOSE_ARR[bar], "EOD"

            if exit_reason is not None:
                gross_pnl = (exit_px - entry_px) * side * oz
                sc = sp * oz
                raw_net = gross_pnl - sc - BROKER_COMMISSION_USD_PER_LOT * lots
                b_bef = bal
                # Strict insolvency floor: account cannot lose more than balance_before!
                acct_net = max(-b_bef, raw_net)
                if raw_net < -b_bef:
                    exit_reason = "INSOLVENCY_STOP"
                bal = max(0.0, b_bef + acct_net)
                if bal <= 0.0:
                    halted = True
                if bal > peak_eq: peak_eq = bal
                dd_pct = min(100.0, ((peak_eq - bal) / peak_eq * 100.0) if peak_eq > 0 else 0.0)
                intra_dd = min(b_bef, max(pos["max_adverse_usd"], max(0.0, -acct_net)))
                if dd_circuit_pct is not None and dd_pct >= float(dd_circuit_pct): halted = True
                if daily_loss_limit_pct is not None and day_start_bal > 0 and 100.0 * (day_start_bal - bal) / day_start_bal >= float(daily_loss_limit_pct):
                    daily_halted = True
                trades.append({
                    "run_label": run_label, "sleeve": pos["sleeve"],
                    "dt": DT_ARR[pos["entry_bar"]], "signal_dt": SIG_DT_ARR[pos["sig_bar"]], "exit_dt": DT_ARR[bar],
                    "trade_direction": "LONG" if side == 1 else "SHORT",
                    "lots": round(lots, 2), "qty_oz": round(float(oz), 4),
                    "entry_price": round(float(entry_px), 2), "exit_price": round(float(exit_px), 2),
                    "sl_price": round(float(pos["init_sl"]), 2), "tp_price": round(float(tp_px), 2),
                    "initial_stop_distance": round(float(init_sl_dist), 4),
                    "atr_at_signal": round(float(atr_e), 4), "entry_atr": round(float(atr_e), 4),
                    "vwap_dist_atr": round(float(abs(CLOSE_ARR[pos["sig_bar"]] - VWAP_ARR[pos["sig_bar"]]) / max(atr_e, 1e-9)), 4),
                    "candle_size_atr": round(float((HIGH_ARR[pos["sig_bar"]] - LOW_ARR[pos["sig_bar"]]) / max(atr_e, 1e-9)), 4),
                    "risk_usd": round(float(init_sl_dist * oz), 2),
                    "intratrade_max_dd_usd": round(float(intra_dd), 2),
                    "intratrade_max_dd_pct": round(min(100.0, float(intra_dd / max(b_bef, 1e-9) * 100.0)), 4),
                    "trade_loss_pct_of_account": round(min(100.0, float(max(0.0, -acct_net) / max(b_bef, 1e-9) * 100.0)), 4),
                    "gross_pnl": round(float(gross_pnl), 2), "spread_cost": round(float(sc), 2),
                    "net_pnl": round(float(acct_net), 2), "account_net_pnl": round(float(acct_net), 2),
                    "r_multiple": round(float(acct_net / max(init_sl_dist * oz, 1e-9)), 4),
                    "exit_reason": exit_reason, "hold_bars": int(bar - pos["entry_bar"]),
                    "account_balance_before": round(float(b_bef), 2),
                    "account_balance_after": round(float(bal), 2),
                    "drawdown_pct_at_exit": round(float(dd_pct), 2),
                })
                pos = None; next_allowed_i = bar + int(cooldown_bars) + 1

        if pos is None and bal > 0.0 and bar > lo_bound and bar >= next_allowed_i:
            sb = bar - 1
            side = 1 if long_sig[sb] else (-1 if short_sig[sb] else 0)
            if side != 0 and (not IS_LOCKED[bar]):
                if halted: peak_dd_skips += 1
                elif daily_halted: daily_halt_skips += 1
                else:
                    atr_v = ATR_ARR[sb]
                    if np.isfinite(atr_v) and atr_v >= MIN_ATR_FILTER and (atr_v / max(CLOSE_ARR[sb], 1e-9)) >= MIN_NATR_FILTER:
                        entry_px = OPEN_ARR[bar]
                        sl_dist = float(sl_mult) * atr_v
                        _eff_tp = float(late_ny_tp_mult) if (late_ny_tp_mult is not None and not IN_OVERLAP_ARR[sb]) else float(tp_mult)
                        tp_dist = _eff_tp * atr_v
                        if risk_pct is not None and float(risk_pct) > 0:
                            _dd_now = ((peak_eq - bal) / peak_eq * 100.0) if peak_eq > 0 else 0.0
                            _eff_rp = float(risk_pct) * (float(dd_throttle_factor) if (dd_throttle_pct is not None and _dd_now >= float(dd_throttle_pct)) else 1.0)
                            raw_lots = (bal * (_eff_rp / 100.0)) / max((sl_dist + SPREAD_ARR[bar]) * CONTRACT_SIZE_OZ, 1e-9)
                            lots = max(MIN_LOT_SIZE, min(MAX_LOT_SIZE, math.floor(raw_lots / LOT_STEP + 1e-12) * LOT_STEP))
                        else:
                            lots = float(fixed_lot)
                        oz = lots * CONTRACT_SIZE_OZ
                        if risk_gate_pct is not None and bal > 0 and (100.0 * (sl_dist + SPREAD_ARR[bar]) * oz / bal) > float(risk_gate_pct):
                            risk_gate_skips += 1
                        else:
                            lev = _valetax_effective_leverage(bal)
                            if bal > ((entry_px * oz / lev) if lev > 0 else 1e9) and lots >= MIN_LOT_SIZE:
                                sl_px = (entry_px - sl_dist) if side == 1 else (entry_px + sl_dist)
                                tp_px = (entry_px + tp_dist) if side == 1 else (entry_px - tp_dist)
                                adv0_px = LOW_ARR[bar] if side == 1 else HIGH_ARR[bar]
                                adv0_usd = max(0.0, -(adv0_px - entry_px) * side * oz) + SPREAD_ARR[bar] * oz
                                pos = {
                                    "side": side, "sleeve": str(sleeve_tag[sb]), "sig_bar": sb, "entry_bar": bar,
                                    "entry_px": entry_px, "init_sl": sl_px, "sl_px": sl_px, "tp_px": tp_px,
                                    "init_sl_dist": sl_dist, "entry_atr": atr_v, "lots": lots, "best_fav": entry_px,
                                    "sl_kind": "SL", "max_adverse_usd": adv0_usd,
                                }
                                hit_sl0 = (LOW_ARR[bar] <= sl_px) if side == 1 else (HIGH_ARR[bar] >= sl_px)
                                hit_tp0 = (HIGH_ARR[bar] >= tp_px) if side == 1 else (LOW_ARR[bar] <= tp_px)
                                if hit_sl0 or hit_tp0:
                                    ex_px0 = sl_px if hit_sl0 else tp_px
                                    ex_rsn0 = "SL" if hit_sl0 else "TP"
                                    gross0 = (ex_px0 - entry_px) * side * oz; sc0 = SPREAD_ARR[bar] * oz
                                    raw0 = gross0 - sc0 - BROKER_COMMISSION_USD_PER_LOT * lots
                                    b0 = bal
                                    acct0 = max(-b0, raw0)
                                    if raw0 < -b0: ex_rsn0 = "INSOLVENCY_STOP"
                                    bal = max(0.0, b0 + acct0)
                                    if bal <= 0.0: halted = True
                                    peak_eq = max(peak_eq, bal)
                                    dd0 = min(100.0, ((peak_eq - bal) / peak_eq * 100.0) if peak_eq > 0 else 0.0)
                                    intra0 = min(b0, max(adv0_usd, max(0.0, -acct0)))
                                    trades.append({
                                        "run_label": run_label, "sleeve": pos["sleeve"],
                                        "dt": DT_ARR[bar], "signal_dt": SIG_DT_ARR[sb], "exit_dt": DT_ARR[bar],
                                        "trade_direction": "LONG" if side == 1 else "SHORT",
                                        "lots": round(lots, 2), "qty_oz": round(float(oz), 4),
                                        "entry_price": round(float(entry_px), 2), "exit_price": round(float(ex_px0), 2),
                                        "sl_price": round(float(sl_px), 2), "tp_price": round(float(tp_px), 2),
                                        "initial_stop_distance": round(float(sl_dist), 4),
                                        "atr_at_signal": round(float(atr_v), 4), "entry_atr": round(float(atr_v), 4),
                                        "vwap_dist_atr": round(float(abs(CLOSE_ARR[sb] - VWAP_ARR[sb]) / max(atr_v, 1e-9)), 4),
                                        "candle_size_atr": round(float((HIGH_ARR[sb] - LOW_ARR[sb]) / max(atr_v, 1e-9)), 4),
                                        "risk_usd": round(float(sl_dist * oz), 2),
                                        "intratrade_max_dd_usd": round(float(intra0), 2),
                                        "intratrade_max_dd_pct": round(min(100.0, float(intra0 / max(b0, 1e-9) * 100.0)), 4),
                                        "trade_loss_pct_of_account": round(min(100.0, float(max(0.0, -acct0) / max(b0, 1e-9) * 100.0)), 4),
                                        "gross_pnl": round(float(gross0), 2), "spread_cost": round(float(sc0), 2),
                                        "net_pnl": round(float(acct0), 2), "account_net_pnl": round(float(acct0), 2),
                                        "r_multiple": round(float(acct0 / max(sl_dist * oz, 1e-9)), 4),
                                        "exit_reason": ex_rsn0, "hold_bars": 0,
                                        "account_balance_before": round(float(b0), 2),
                                        "account_balance_after": round(float(bal), 2),
                                        "drawdown_pct_at_exit": round(float(dd0), 2),
                                    })
                                    pos = None; next_allowed_i = bar + int(cooldown_bars) + 1

        eq_now = max(0.0, bal + (CLOSE_ARR[bar] - pos["entry_px"]) * pos["side"] * CONTRACT_SIZE_OZ * pos["lots"]) if pos is not None else bal
        if eq_now > peak_eq: peak_eq = eq_now
        eq_rows.append((bar, DT_ARR[bar], eq_now, max(0.0, peak_eq - eq_now)))

    tdf = pd.DataFrame(trades)
    EQUITY_CURVE_STORE[run_label] = pd.DataFrame(eq_rows, columns=["bar_idx", "dt", "equity_usd", "drawdown_usd"])
    tdf.attrs = {
        "init_balance": float(init_balance), "run_label": str(run_label),
        "risk_gate_skips": int(risk_gate_skips), "peak_dd_skips": int(peak_dd_skips), "daily_halt_skips": int(daily_halt_skips),
    }
    return tdf

def _summarize(tdf, label):
    init_b = float(tdf.attrs.get("init_balance", INITIAL_ACCOUNT_BALANCE_USD)) if isinstance(tdf, pd.DataFrame) else INITIAL_ACCOUNT_BALANCE_USD
    if tdf is None or tdf.empty:
        return {
            "Strategy": label, "Trades": 0, "Win Rate (%)": 0.0, "Profit Factor": 0.0,
            "Net PnL (USD)": 0.0, "%Net PnL": 0.0, "Max DD (USD)": 0.0, "%Max DD": 0.0,
            "Ret_DD_Ratio": 0.0, "Ann. Sharpe": 0.0, "Trade Sharpe": 0.0,
            "Insolvency Stops": 0, "MaxGap(d)": 0, "Exit Mix (TP/BE/SL/Time %)": "-",
        }
    pnl_col = "account_net_pnl" if "account_net_pnl" in tdf.columns else "net_pnl"
    pnls = pd.to_numeric(tdf[pnl_col], errors="coerce").dropna().to_numpy(float)
    n = len(pnls); wins = pnls[pnls > 0]; losses = pnls[pnls <= 0]
    gp = float(wins.sum()) if len(wins) else 0.0; gl = float(-losses.sum()) if len(losses) else 0.0
    pf = (gp / gl) if gl > 0 else (99.99 if gp > 0 else 0.0)
    # Hard floor: Net PnL can NEVER be below -init_b, and %Net PnL can NEVER be below -100.0%
    net = max(-init_b, float(pnls.sum()))
    net_pct = max(-100.0, net / init_b * 100.0)
    eq_c = EQUITY_CURVE_STORE.get(str(tdf.attrs.get("run_label", label)), pd.DataFrame())
    if isinstance(eq_c, pd.DataFrame) and not eq_c.empty:
        eq_vals = np.maximum(0.0, eq_c["equity_usd"].to_numpy(float))
        peaks = np.maximum.accumulate(eq_vals)
        dd_usd = float(np.max(peaks - eq_vals))
        dd_pct = min(100.0, float(np.max(np.divide(peaks - eq_vals, peaks, out=np.zeros_like(eq_vals), where=peaks > 0) * 100.0)))
    else:
        eq_vals = np.maximum(0.0, init_b + np.cumsum(pnls))
        peaks = np.maximum.accumulate(np.insert(eq_vals, 0, init_b))
        dd_usd = float(np.max(peaks[1:] - eq_vals))
        dd_pct = min(100.0, float(np.max(np.divide(peaks[1:] - eq_vals, peaks[1:], out=np.zeros_like(eq_vals), where=peaks[1:] > 0) * 100.0)))
    dt_s = pd.to_datetime(tdf["dt"], utc=True, errors="coerce").dropna().sort_values()
    span_yrs = max((dt_s.iloc[-1] - dt_s.iloc[0]).total_seconds() / (365.25 * 86400.0), 1.0 / 12.0) if len(dt_s) >= 2 else 1.0
    sd = float(pnls.std(ddof=1)) if n >= 2 else 0.0
    tr_sh = (float(pnls.mean()) / sd * np.sqrt(n)) if sd > 1e-12 else 0.0
    ann_sh = (float(pnls.mean()) / sd * np.sqrt(n / span_yrs)) if sd > 1e-12 else 0.0
    dates = sorted(dt_s.dt.date.unique()) if len(dt_s) else []
    max_gap = max(((dates[i] - dates[i - 1]).days for i in range(1, len(dates))), default=0)
    insolv = int(tdf["exit_reason"].astype(str).isin(["MARGIN_STOP_OUT", "INSOLVENCY_STOP"]).sum())
    vc = tdf["exit_reason"].astype(str).value_counts(normalize=True) * 100.0
    emix = f"{vc.get('TP',0):.0f}/{vc.get('BE',0)+vc.get('TSL',0):.0f}/{vc.get('SL',0):.0f}/{vc.get('TIME',0):.0f}"
    return {
        "Strategy": label, "Trades": int(n), "Win Rate (%)": round(float(len(wins) / n * 100.0), 2),
        "Profit Factor": round(float(pf), 3), "Net PnL (USD)": round(net, 2),
        "%Net PnL": round(net_pct, 2), "Max DD (USD)": round(dd_usd, 2),
        "%Max DD": round(dd_pct, 2), "Ret_DD_Ratio": round(net / max(dd_usd, 1.0), 3),
        "Ann. Sharpe": round(float(ann_sh), 3), "Trade Sharpe": round(float(tr_sh), 3),
        "Insolvency Stops": insolv, "MaxGap(d)": int(max_gap),
        "Exit Mix (TP/BE/SL/Time %)": emix,
    }

# ============================================================================
# 5. BASELINE M15 ABLATIONS (48M DEV — STRICTLY GATED FOR DOWNSTREAM)
# ============================================================================
ABLATION_ROWS, ABLATION_LOGS, CANDIDATE_SPECS, _EQ_PLOT_ITEMS = [], [], [], []
_ablation_matrix = [
    # --- 6 PROP-COMPLIANT M15 CHAMPIONS (POSITIVE R:R TP>SL, HIGH CADENCE >150/YR, LOW MaxGap) ---
    ("M15_PORTFOLIO_ST_DUAL_LDN_NY",             "PORTFOLIO_ST_DUAL",        "LDN_NY",         1.75, 2.25, None, False, (17, 18, 20), 1.00, 0.20, 1.50, 18),
    ("M15_IND_SUPERTREND_H1_SL1_75_TP2_5_LDN_NY","IND_SUPERTREND_H1",        "LDN_NY",         1.75, 2.50, None, False, (17, 18, 20), 1.00, 0.20, 1.50, 16),
    ("M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP",  "IND_SUPERTREND_H1",        "LONDON_OVERLAP", 1.75, 2.50, None, False, None,         1.00, 0.20, 1.50, 16),
    ("IMP_DUAL_HYBRID_VWAP_SL1_5_TP2_0_OVERLAP", "IMP_DUAL_HYBRID_VWAP",     "LONDON_OVERLAP", 1.50, 2.00, None, False, None,         1.00, 0.20, 1.50, 18),
    ("IMP_DUAL_HYBRID_VWAP_SL1_5_TP2_0_LDN_NY",  "IMP_DUAL_HYBRID_VWAP",     "LDN_NY",         1.50, 2.00, None, False, (17, 18, 20), 1.00, 0.20, 1.50, 18),
    ("M15_IND_ALL_CORE_COMBO_LDN_NY",            "IND_ALL_CORE_COMBO",       "LDN_NY",         1.75, 2.50, None, False, (17, 18, 20), 1.00, 0.20, 1.50, 16),
    # --- GAO (2018) 2H MAX-HOLD (max_hold=8) VARIANTS OF TOP PROP-COMPLIANT CHAMPIONS ---
    ("M15_PORTFOLIO_ST_DUAL_LDN_NY_2H",             "PORTFOLIO_ST_DUAL",        "LDN_NY",         1.75, 2.25, None, False, (17, 18, 20), 1.00, 0.20, 1.50, 8),
    ("M15_IND_SUPERTREND_H1_SL1_75_TP2_5_LDN_NY_2H","IND_SUPERTREND_H1",        "LDN_NY",         1.75, 2.50, None, False, (17, 18, 20), 1.00, 0.20, 1.50, 8),
    ("IMP_DUAL_HYBRID_VWAP_SL1_5_TP2_0_OVERLAP_2H", "IMP_DUAL_HYBRID_VWAP",     "LONDON_OVERLAP", 1.50, 2.00, None, False, None,         1.00, 0.20, 1.50, 8),
    ("IMP_DUAL_HYBRID_VWAP_SL1_5_TP2_0_LDN_NY_2H",  "IMP_DUAL_HYBRID_VWAP",     "LDN_NY",         1.50, 2.00, None, False, (17, 18, 20), 1.00, 0.20, 1.50, 8),
    # --- LEGACY BASELINE BENCHMARKS (FOR COMPARISON) ---
    ("M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP",      "M15_DUAL_HYBRID",          "LONDON_OVERLAP", 2.00, 1.50, None, False, None,         1.00, 0.25, 1.50, 18),
    ("M15_VE_BASE_LONDON_OVERLAP",               "M15_VOLATILITY_EXPANSION", "LONDON_OVERLAP", 1.15, 1.55, None, False, None,         0.95, 0.25, None, 18),
    ("M15_TP_BASE_LONDON_OVERLAP",               "M15_TREND_PULLBACK",       "LONDON_OVERLAP", 1.00, 1.25, None, False, None,         None, 0.25, None, 16),
]

for lbl, fam, ses, sl_m, tp_m, lny_tp, h1_f, bhrs, be_t, be_l, tsl_m, mhold in _ablation_matrix:
    tdf = _run_m15_backtest(
        strategy_family=fam, session_mode=ses, sl_mult=sl_m, tp_mult=tp_m, late_ny_tp_mult=lny_tp,
        use_h1_trend=h1_f, block_utc_hours=bhrs, be_trigger_r=be_t, be_lock_r=be_l,
        tsl_atr=tsl_m, max_hold=mhold, start_idx=0, end_idx=RESEARCH_END_IDX - 1, run_label=lbl,
    )
    row = _summarize(tdf, lbl)
    row.update({"Family": fam, "Session": ses, "SL_ATR": sl_m, "TP_ATR": tp_m, "H1_Trend": h1_f, "TSL_ATR": tsl_m or 0.0})
    ABLATION_ROWS.append(row)
    if not tdf.empty:
        ABLATION_LOGS.append(tdf)
        _EQ_PLOT_ITEMS.append((lbl, EQUITY_CURVE_STORE.get(lbl, pd.DataFrame())))
    CANDIDATE_SPECS.append({
        "label": lbl, "strategy_family": fam, "session_mode": ses, "sl_mult": sl_m, "tp_mult": tp_m,
        "late_ny_tp_mult": lny_tp, "use_h1_trend": h1_f,
        "block_utc_hours": ",".join(map(str, bhrs)) if bhrs else "",
        "be_trigger_r": be_t, "be_lock_r": be_l, "tsl_atr": tsl_m, "max_hold": mhold,
        "dev_pf": row["Profit Factor"], "dev_sharpe": row["Ann. Sharpe"], "dev_ret_dd": row["Ret_DD_Ratio"],
        "dev_trades": row["Trades"], "dev_net": row["Net PnL (USD)"], "dev_max_gap": row["MaxGap(d)"],
        "dev_insolv": row["Insolvency Stops"],
    })

SL_GRID = [1.0, 1.25, 1.5, 1.75, 2.0]
TP_GRID = [1.5, 2.0, 2.5, 3.0]
grid_rows = []
for sl_m in SL_GRID:
    for tp_m in TP_GRID:
        glbl = f"M15_GRID_SL{sl_m:.2f}_TP{tp_m:.2f}".replace(".", "_")
        tdf_g = _run_m15_backtest(
            strategy_family="IND_SUPERTREND_H1", session_mode="LONDON_OVERLAP", sl_mult=sl_m, tp_mult=tp_m,
            be_trigger_r=1.0, be_lock_r=0.25, max_hold=18, start_idx=0, end_idx=RESEARCH_END_IDX - 1, run_label=glbl,
        )
        r_g = _summarize(tdf_g, glbl)
        r_g.update({"SL_ATR": sl_m, "TP_ATR": tp_m, "RR_Ratio": round(tp_m / sl_m, 2)})
        grid_rows.append(r_g)
grid_df = pd.DataFrame(grid_rows)
best_grid = grid_df.sort_values(["Ret_DD_Ratio", "Profit Factor"], ascending=[False, False]).iloc[0]
BEST_SL_ATR, BEST_TP_ATR = float(best_grid["SL_ATR"]), float(best_grid["TP_ATR"])
print(f"\n[M15 ATR GRID 48M DEV] Best Static Grid: SL={BEST_SL_ATR:.2f} ATR, TP={BEST_TP_ATR:.2f} ATR "
      f"(PF={best_grid['Profit Factor']:.3f}, Ann.Sharpe={best_grid['Ann. Sharpe']:.3f}, Net=${best_grid['Net PnL (USD)']:.2f}, Ret/DD={best_grid['Ret_DD_Ratio']:.3f})")

_profitable_cands = [c for c in CANDIDATE_SPECS if c["dev_pf"] > 1.05 and c["dev_net"] > 0.0 and c["dev_insolv"] == 0 and c["dev_trades"] >= 80]
_sorted_cands = sorted(_profitable_cands or CANDIDATE_SPECS, key=lambda d: (d["dev_sharpe"], d["dev_ret_dd"], d["dev_pf"]), reverse=True)
PROMOTED_M15_STRATEGIES = _sorted_cands[:6]

ind_abl_df = pd.DataFrame(ABLATION_ROWS).sort_values(["Ret_DD_Ratio", "Ann. Sharpe"], ascending=[False, False]).reset_index(drop=True)
ind_abl_df.to_csv(REPORT_DIR / "M15_INDICATOR_ABLATIONS.csv", index=False)
_concat_clean(ABLATION_LOGS).to_csv(REPORT_DIR / "M15_ABLATION_TRADE_LOG.csv", index=False)
pd.DataFrame(PROMOTED_M15_STRATEGIES).to_csv(REPORT_DIR / "M15_PROMOTED_STRATEGIES_CELL1.csv", index=False)

print("\n=== CELL 1 BASELINE M15 ABLATIONS (48M DEV — WITH ANN. SHARPE) ===")
print(ind_abl_df[["Strategy", "Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Max DD", "Ret_DD_Ratio", "MaxGap(d)"]].to_string(index=False))
print(f"\n[PROMOTED DOWNSTREAM (PROFITABLE ONLY)] {len(PROMOTED_M15_STRATEGIES)} baseline strategies -> M15_PROMOTED_STRATEGIES_CELL1.csv")

# ============================================================================
# 5B. CELL 1 SIZING ABLATIONS (MIRRORING M5):
#     (A) 5-YEAR FIXED-LOT SCALING (0.01 vs 0.02 vs 0.03 LOTS)
#     (B) 5-YEAR ATR-NORMALIZED DYNAMIC RISK SIZING (1.0% / 1.5% / 2.0%, DD>=15% HALVES RISK)
# ============================================================================
_lot_rows, _lot_logs = [], []
_dyn_rows, _dyn_logs = [], []

for _sp in PROMOTED_M15_STRATEGIES:
    # (A) Fixed-Lot Scaling: 0.01, 0.02, 0.03
    for _fl in (0.01, 0.02, 0.03):
        _ftag = f"FIXED_{int(round(_fl * 100)):03d}_{_sp['label']}"
        _tfl = _run_m15_backtest(
            strategy_family=_sp["strategy_family"], session_mode=_sp["session_mode"],
            sl_mult=_sp["sl_mult"], tp_mult=_sp["tp_mult"], late_ny_tp_mult=_sp["late_ny_tp_mult"],
            use_h1_trend=_sp["use_h1_trend"], block_utc_hours=_sp["block_utc_hours"],
            be_trigger_r=_sp["be_trigger_r"], be_lock_r=_sp["be_lock_r"],
            tsl_atr=_sp["tsl_atr"], max_hold=_sp["max_hold"],
            start_idx=0, end_idx=len(bt) - 1, fixed_lot=_fl, risk_pct=None, run_label=_ftag,
        )
        _rfl = _summarize(_tfl, _ftag)
        _rfl.update({"Base_Strategy": _sp["label"], "Lot_Size": _fl, "Sizing_Mode": f"FIXED_{_fl:.2f}"})
        _lot_rows.append(_rfl)
        if not _tfl.empty: _lot_logs.append(_tfl)

    # (B) Dynamic Risk-Sized Percentages: 1.0%, 1.5%, 2.0% (DD >= 15% halves risk)
    for _rp in (1.0, 1.5, 2.0):
        _dtag = f"DYN_{_rp:.1f}PCT_DD15_{_sp['label']}"
        _tdyn = _run_m15_backtest(
            strategy_family=_sp["strategy_family"], session_mode=_sp["session_mode"],
            sl_mult=_sp["sl_mult"], tp_mult=_sp["tp_mult"], late_ny_tp_mult=_sp["late_ny_tp_mult"],
            use_h1_trend=_sp["use_h1_trend"], block_utc_hours=_sp["block_utc_hours"],
            be_trigger_r=_sp["be_trigger_r"], be_lock_r=_sp["be_lock_r"],
            tsl_atr=_sp["tsl_atr"], max_hold=_sp["max_hold"],
            start_idx=0, end_idx=len(bt) - 1, risk_pct=_rp, dd_throttle_pct=15.0,
            dd_throttle_factor=0.5, run_label=_dtag,
        )
        _rdyn = _summarize(_tdyn, _dtag)
        _avg_l = round(float(_tdyn["lots"].mean()), 3) if not _tdyn.empty else 0.0
        _max_l = round(float(_tdyn["lots"].max()), 2) if not _tdyn.empty else 0.0
        _rdyn.update({"Base_Strategy": _sp["label"], "Risk_Pct": _rp, "Avg Lot": _avg_l, "Max Lot": _max_l})
        _dyn_rows.append(_rdyn)
        if not _tdyn.empty: _dyn_logs.append(_tdyn)

_lot_df = pd.DataFrame(_lot_rows).sort_values(["Base_Strategy", "Lot_Size"]).reset_index(drop=True)
_dyn_df = pd.DataFrame(_dyn_rows).sort_values(["Ret_DD_Ratio", "Ann. Sharpe"], ascending=[False, False]).reset_index(drop=True)
_lot_df.to_csv(REPORT_DIR / "M15_FIXED_LOT_SCALING_SUMMARY.csv", index=False)
_concat_clean(_lot_logs).to_csv(REPORT_DIR / "M15_FIXED_LOT_SCALING_TRADE_LOG.csv", index=False)
_dyn_df.to_csv(REPORT_DIR / "M15_DYNAMIC_RISK_SUMMARY.csv", index=False)
_concat_clean(_dyn_logs).to_csv(REPORT_DIR / "M15_DYNAMIC_RISK_TRADE_LOG.csv", index=False)

print("\n=== 5-YEAR FIXED-LOT SCALING ABLATIONS (0.01 vs 0.02 vs 0.03 LOTS) ===")
print(_lot_df[["Strategy", "Lot_Size", "Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Net PnL", "Max DD (USD)", "%Max DD", "MaxGap(d)"]].to_string(index=False))

print("\n=== 5-YEAR ATR-NORMALIZED DYNAMIC RISK SIZING (DD >= 15% HALVES RISK) ===")
print(_dyn_df[["Strategy", "Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Net PnL", "Max DD (USD)", "%Max DD", "Avg Lot", "Max Lot", "MaxGap(d)"]].to_string(index=False))

# ============================================================================
# 6. ISOLATED CELL 1 TECHNICAL INDICATOR-GROUP ABLATION LAB (NOT REWIRED YET!)
#    Tests 10 Technical Indicator Groups + Improved TP & VE across LONDON_OVERLAP & LDN_NY
#    Review 48M Dev, 5Y, Year-by-Year (2021-2026), Ann. Sharpe & MaxGap(d) BEFORE rewiring!
# ============================================================================
_RD_IND_SPECS = [
    # --- M5-Style Technical Indicator-Group Ablations on M15 (SL=2.0, TP=2.5, TSL=1.50) ---
    ("M15_IND_BASELINE_OVERLAP",          "IND_BASELINE",         "LONDON_PLUS_OVERLAP", 2.00, 2.50, False, None,     1.0, 1.50, 16),
    ("M15_IND_BASELINE_LDN_NY",           "IND_BASELINE",         "LONDON_NY",           2.00, 2.50, False, None,     1.0, 1.50, 16),
    ("M15_IND_ATR_REL_VOL_OVERLAP",       "IND_ATR_REL_VOL",      "LONDON_PLUS_OVERLAP", 2.00, 2.50, False, None,     1.0, 1.50, 16),
    ("M15_IND_ATR_REL_VOL_LDN_NY",        "IND_ATR_REL_VOL",      "LONDON_NY",           2.00, 2.50, False, None,     1.0, 1.50, 16),
    ("M15_IND_ADX_DMI_OVERLAP",           "IND_ADX_DMI",          "LONDON_PLUS_OVERLAP", 2.00, 2.50, False, None,     1.0, 1.50, 16),
    ("M15_IND_ADX_DMI_LDN_NY",            "IND_ADX_DMI",          "LONDON_NY",           2.00, 2.50, False, None,     1.0, 1.50, 16),
    ("M15_IND_ATR_REL_VOL_ADX_OVERLAP",   "IND_ATR_REL_VOL_ADX",  "LONDON_PLUS_OVERLAP", 2.00, 2.50, False, None,     1.0, 1.50, 16),
    ("M15_IND_ATR_REL_VOL_ADX_LDN_NY",    "IND_ATR_REL_VOL_ADX",  "LONDON_NY",           2.00, 2.50, False, None,     1.0, 1.50, 16),
    ("M15_IND_ATR_REL_VOL_ADX_H1_LDN_NY", "IND_ATR_REL_VOL_ADX",  "LONDON_NY",           2.00, 2.50, True,  None,     1.0, 1.50, 16),
    ("M15_IND_RSI_MOM_OVERLAP",           "IND_RSI_MOM",          "LONDON_PLUS_OVERLAP", 2.00, 2.50, False, None,     1.0, 1.50, 16),
    ("M15_IND_RSI_MOM_LDN_NY",            "IND_RSI_MOM",          "LONDON_NY",           2.00, 2.50, False, None,     1.0, 1.50, 16),
    ("M15_IND_MACD_HIST_OVERLAP",         "IND_MACD_HIST",        "LONDON_PLUS_OVERLAP", 2.00, 2.50, False, None,     1.0, 1.50, 16),
    ("M15_IND_MACD_HIST_LDN_NY",          "IND_MACD_HIST",        "LONDON_NY",           2.00, 2.50, False, None,     1.0, 1.50, 16),
    ("M15_IND_SUPERTREND_H1_OVERLAP",     "IND_SUPERTREND_H1",    "LONDON_PLUS_OVERLAP", 2.00, 2.50, False, None,     1.0, 1.50, 16),
    ("M15_IND_SUPERTREND_H1_LDN_NY",      "IND_SUPERTREND_H1",    "LONDON_NY",           2.00, 2.50, False, None,     1.0, 1.50, 16),
    ("M15_IND_DONCHIAN_POS_LDN_NY",       "IND_DONCHIAN_POS",     "LONDON_NY",           2.00, 2.50, False, None,     1.0, 1.50, 16),
    ("M15_IND_BB_EXP_ADX_LDN_NY",         "IND_BB_EXP_ADX",       "LONDON_NY",           2.00, 2.50, False, None,     1.0, 1.50, 16),
    ("M15_IND_ALL_CORE_COMBO_LDN_NY",     "IND_ALL_CORE_COMBO",   "LONDON_NY",           2.00, 2.50, False, None,     1.0, 1.50, 16),
    # --- Improved Trend Pullback & Volatility Expansion Variants (Wide SL=2.0 + VWAP) ---
    ("IMP_TP_SL2_0_TP1_5_VWAP_OVERLAP",   "IMP_TP_VWAP",          "LONDON_PLUS_OVERLAP", 2.00, 1.50, False, None,     1.0, 1.50, 16),
    ("IMP_TP_SL2_0_TP1_5_VWAP_LDN_NY",    "IMP_TP_VWAP",          "LONDON_NY",           2.00, 1.50, False, (16, 17), 1.0, 1.50, 16),
    ("IMP_VE_SL2_0_TP2_0_CAD_OVERLAP",    "IMP_VE_CADENCE",       "LONDON_PLUS_OVERLAP", 2.00, 2.00, False, None,     1.0, 1.50, 18),
    ("IMP_VE_SL2_0_TP2_0_CAD_LDN_NY",     "IMP_VE_CADENCE",       "LONDON_NY",           2.00, 2.00, False, (16, 17), 1.0, 1.50, 18),
    ("IMP_DUAL_HYBRID_VWAP_OVERLAP",      "IMP_DUAL_HYBRID_VWAP", "LONDON_PLUS_OVERLAP", 2.00, 1.50, False, None,     1.0, 1.50, 18),
    ("IMP_DUAL_HYBRID_VWAP_LDN_NY",       "IMP_DUAL_HYBRID_VWAP", "LONDON_NY",           2.00, 1.50, False, (16, 17), 1.0, 1.50, 18),
]

_rd_rows, _rd_sig_logs = [], []
_rd_years = sorted(bt["dt"].dt.tz_convert("UTC").dt.year.unique())
for rlbl, rfam, rses, rsl, rtp, rh1, rbhrs, rbe, rtsl, rhold in _RD_IND_SPECS:
    t_dev = _run_m15_backtest(
        strategy_family=rfam, session_mode=rses, sl_mult=rsl, tp_mult=rtp, use_h1_trend=rh1,
        block_utc_hours=rbhrs, be_trigger_r=rbe, be_lock_r=0.20, tsl_atr=rtsl, max_hold=rhold,
        start_idx=0, end_idx=RESEARCH_END_IDX - 1, run_label=f"DEV_{rlbl}",
    )
    t_5y = _run_m15_backtest(
        strategy_family=rfam, session_mode=rses, sl_mult=rsl, tp_mult=rtp, use_h1_trend=rh1,
        block_utc_hours=rbhrs, be_trigger_r=rbe, be_lock_r=0.20, tsl_atr=rtsl, max_hold=rhold,
        start_idx=0, end_idx=len(bt) - 1, run_label=f"5Y_{rlbl}",
    )
    sd_dev = _summarize(t_dev, f"DEV_{rlbl}")
    sd_5y  = _summarize(t_5y,  f"5Y_{rlbl}")
    yr_pnls = {}
    if not t_5y.empty:
        yr_s = pd.to_datetime(t_5y["dt"], utc=True).dt.year
        yr_pnls = t_5y.assign(_y=yr_s).groupby("_y")["account_net_pnl"].sum().to_dict()
        t_log = t_5y.copy(); t_log.attrs = {}; t_log["session_filter"] = rses
        _rd_sig_logs.append(t_log)
    row_rd = {
        "RD_Strategy": rlbl, "Session": rses,
        "Dev_48M_Tr": sd_dev["Trades"], "Dev_PF": sd_dev["Profit Factor"], "Dev_Sharpe": sd_dev["Ann. Sharpe"], "Dev_PnL($)": sd_dev["Net PnL (USD)"],
        "5Y_Tr": sd_5y["Trades"], "5Y_WR%": sd_5y["Win Rate (%)"], "5Y_PF": sd_5y["Profit Factor"],
        "5Y_Sharpe": sd_5y["Ann. Sharpe"], "5Y_PnL($)": sd_5y["Net PnL (USD)"], "5Y_MaxDD%": sd_5y["%Max DD"],
        "MaxGap(d)": sd_5y["MaxGap(d)"],
    }
    for _y in _rd_years:
        row_rd[f"Y{_y}($)"] = round(float(yr_pnls.get(int(_y), 0.0)), 1)
    _rd_rows.append(row_rd)

rd_sandbox_df = pd.DataFrame(_rd_rows).sort_values(["5Y_Sharpe", "5Y_PF"], ascending=[False, False]).reset_index(drop=True)
rd_sandbox_df.to_csv(REPORT_DIR / "M15_CELL1_INDICATOR_LAB_SUMMARY.csv", index=False)
_concat_clean(_rd_sig_logs).to_csv(REPORT_DIR / "M15_CELL1_INDICATOR_LAB_TRADE_LOG.csv", index=False)
print("\n=== CELL 1 ISOLATED R&D LAB: M15 TECHNICAL INDICATOR ABLATIONS + IMPROVED TP/VE (NOT REWIRED DOWNSTREAM — AWAITING GREEN LIGHT) ===")
print(rd_sandbox_df.to_string(index=False))


# ============================================================================
# 5D. PARALLEL CHALLENGER SLEEVE: ADAPTIVE CAUSAL VOLUME-CLOCK 48 BARS/DAY
#     (Easley, López de Prado & O'Hara 2012 — verified in Sandbox v9)
#     Isolated from `bt` so Time-Clock downstream cells (2..5) remain 100% intact.
# ============================================================================
try:
    _m5_vc_path = _resolve_target(globals().get("M5_PATH", "data/raw/XAU_5m_data.csv"))
    _vc_src_path = _m5_vc_path if _m5_vc_path.exists() else csv_file_m15
    _vc_src_lbl = "M5" if _m5_vc_path.exists() else "M15"
    _vraw = pd.read_csv(_vc_src_path, sep=_detect_csv_sep(_vc_src_path))
    _vraw.columns = [c.strip().capitalize() for c in _vraw.columns]
    _vdcol = next((c for c in _vraw.columns if c.lower() in ("date", "time", "datetime", "timestamp")), "Date")
    _vraw["dt_utc"] = (_parse_xau_timestamps(_vraw[_vdcol]) - pd.to_timedelta(DATA_SOURCE_UTC_OFFSET_HOURS, unit="h")).dt.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT")
    for _c in ("Open", "High", "Low", "Close", "Volume"):
        if _c in _vraw.columns:
            _vraw[_c] = pd.to_numeric(_vraw[_c], errors="coerce")
    if "Volume" not in _vraw.columns:
        _vraw["Volume"] = 1.0
    _vraw["Volume"] = _vraw["Volume"].fillna(1.0).clip(lower=1.0)
    _vraw = _vraw.dropna(subset=["dt_utc", "Open", "High", "Low", "Close"]).sort_values("dt_utc").drop_duplicates("dt_utc", keep="last").reset_index(drop=True)

    _vc_start_utc = pd.Timestamp(bt["dt"].min()).tz_convert("UTC")
    _vc_ho_utc = pd.Timestamp(FINAL_VALIDATION_START_UTC).tz_convert("UTC")
    _vsub = _vraw[_vraw["dt_utc"] >= (_vc_start_utc - pd.DateOffset(days=30))].copy().reset_index(drop=True)
    _vsub["trade_day"] = _vsub["dt_utc"].dt.date
    _causal_20d_vol = _vsub.groupby("trade_day")["Volume"].sum().rolling(20, min_periods=5).median().shift(1).bfill().to_dict()

    # Build Adaptive Causal Volume-Clock bars (48 bars/day)
    _ts_a = _vsub["dt_utc"].to_numpy()
    _oa = _vsub["Open"].to_numpy(float); _ha = _vsub["High"].to_numpy(float)
    _la = _vsub["Low"].to_numpy(float);  _ca = _vsub["Close"].to_numpy(float)
    _va = _vsub["Volume"].to_numpy(float); _da = _vsub["trade_day"].to_numpy()
    _vbars = []
    _acc_v = 0.0; _bo = _oa[0]; _bh = _ha[0]; _bl = _la[0]
    for _k in range(len(_vsub)):
        if _acc_v == 0.0:
            _bo = _oa[_k]; _bh = _ha[_k]; _bl = _la[_k]
        else:
            if _ha[_k] > _bh: _bh = _ha[_k]
            if _la[_k] < _bl: _bl = _la[_k]
        _acc_v += _va[_k]
        _vth = max(50.0, float(_causal_20d_vol.get(_da[_k], 100000.0)) / 48.0)
        if _acc_v >= _vth:
            _vbars.append((_ts_a[_k], _bo, _bh, _bl, _ca[_k], _acc_v))
            _acc_v = 0.0

    _vdf = pd.DataFrame(_vbars, columns=["dt_utc", "Open", "High", "Low", "Close", "Volume"])
    _vdf["dt_utc"] = pd.to_datetime(_vdf["dt_utc"], utc=True)
    _vpc = _vdf["Close"].shift(1)
    _vtr = pd.concat([_vdf["High"] - _vdf["Low"], (_vdf["High"] - _vpc).abs(), (_vdf["Low"] - _vpc).abs()], axis=1).max(axis=1)
    _vdf["atr14"] = _vtr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    _vdf["atr14_bps"] = (_vtr / _vdf["Close"].clip(lower=1.0) * 10000.0).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    _vdf["ema20"] = _vdf["Close"].ewm(span=20, adjust=False).mean()
    _vdf["ema50"] = _vdf["Close"].ewm(span=50, adjust=False).mean()
    _vdf["hour_utc"] = _vdf["dt_utc"].dt.hour
    _vdf = _vdf[_vdf["dt_utc"] >= _vc_start_utc].copy().reset_index(drop=True)

    # Run Adaptive Volume-Clock 48/day (max_hold=8 bars, 0.01 fixed lot, $0.35/oz cost)
    _vo = _vdf["Open"].to_numpy(float); _vh = _vdf["High"].to_numpy(float)
    _vl = _vdf["Low"].to_numpy(float);  _vc = _vdf["Close"].to_numpy(float)
    _ve20 = _vdf["ema20"].to_numpy(float); _ve50 = _vdf["ema50"].to_numpy(float)
    _vatr = _vdf["atr14"].to_numpy(float); _vbps = _vdf["atr14_bps"].to_numpy(float)
    _vhr = _vdf["hour_utc"].to_numpy(int); _vdts = _vdf["dt_utc"].to_numpy()
    _vc_trades = []; _vi = 60; _vnb = len(_vdf); _VC_COST = max(BROKER_SPREAD_USD_PER_OZ, 0.35)
    while _vi < _vnb - 2:
        if 7 <= _vhr[_vi] < 17 and np.isfinite(_vatr[_vi]) and _vbps[_vi] >= 8.0:
            _ls = (_ve20[_vi] > _ve50[_vi]) and (_vl[_vi] <= _ve20[_vi]) and (_vc[_vi] > _ve20[_vi]) and (_vc[_vi] > _vo[_vi])
            _ss = (_ve20[_vi] < _ve50[_vi]) and (_vh[_vi] >= _ve20[_vi]) and (_vc[_vi] < _ve20[_vi]) and (_vc[_vi] < _vo[_vi])
            if _ls or _ss:
                _d = 1 if _ls else -1; _ei = _vi + 1; _ep = _vo[_ei]
                _sl = _ep - _d * (1.75 * _vatr[_vi]); _tp = _ep + _d * (2.50 * _vatr[_vi])
                _xi = min(_ei + 7, _vnb - 1); _xp = _vc[_xi]; _xr = "TIME"
                for _j in range(_ei, _xi + 1):
                    if _d == 1:
                        if _vl[_j] <= _sl: _xp, _xi, _xr = _sl, _j, "SL"; break
                        if _vh[_j] >= _tp: _xp, _xi, _xr = _tp, _j, "TP"; break
                    else:
                        if _vh[_j] >= _sl: _xp, _xi, _xr = _sl, _j, "SL"; break
                        if _vl[_j] <= _tp: _xp, _xi, _xr = _tp, _j, "TP"; break
                _pnl = (_d * (_xp - _ep) - _VC_COST) * FIXED_EXPOSURE_OZ
                _vc_trades.append({
                    "run_label": "ADAPT_VC_48d_HOLD8", "dt": pd.Timestamp(_vdts[_ei]), "exit_dt": pd.Timestamp(_vdts[_xi]),
                    "side": "LONG" if _d == 1 else "SHORT", "entry_px": _ep, "exit_px": _xp, "exit_reason": _xr,
                    "lot_size": FIXED_LOT_SIZE, "net_pnl": _pnl, "account_net_pnl": _pnl,
                })
                _vi = _xi + 1
                continue
        _vi += 1

    _vc_tlog = pd.DataFrame(_vc_trades)
    if not _vc_tlog.empty:
        _vc_tlog["dt"] = pd.to_datetime(_vc_tlog["dt"], utc=True)
        _vc_dev = _vc_tlog[_vc_tlog["dt"] < _vc_ho_utc].copy()
        _vc_ho  = _vc_tlog[_vc_tlog["dt"] >= _vc_ho_utc].copy()
        _vc_sum = pd.DataFrame([
            {"Split": "48M_DEV",     **_summarize(_vc_dev, "ADAPT_VC_48d_HOLD8")},
            {"Split": "12M_HOLDOUT", **_summarize(_vc_ho,  "ADAPT_VC_48d_HOLD8")},
            {"Split": "FULL_5Y",     **_summarize(_vc_tlog,"ADAPT_VC_48d_HOLD8")},
        ])
        _vc_sum.to_csv(REPORT_DIR / "M15_VOLUME_CLOCK_48D_CHALLENGER.csv", index=False)
        _vc_tlog.to_csv(REPORT_DIR / "M15_VOLUME_CLOCK_48D_TRADE_LOG.csv", index=False)
        _t_kurt = float(np.log(bt["Close"] / bt["Close"].shift(1)).dropna().kurt())
        _v_kurt = float(np.log(_vdf["Close"] / _vdf["Close"].shift(1)).dropna().kurt())
        print(f"\n=== 5D. PARALLEL CHALLENGER SLEEVE: ADAPTIVE CAUSAL VOLUME-CLOCK 48/DAY (from {_vc_src_lbl}) ===")
        print(f"  [RETURN NORMALITY] Time-Clock M15 Kurtosis = {_t_kurt:.2f} -> Adaptive Vol-Clock 48/d Kurtosis = {_v_kurt:.2f}")
        print(_vc_sum[["Split", "Strategy", "Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Max DD", "MaxGap(d)"]].to_string(index=False))
except Exception as _vc_exc:
    print(f"[WARN] Section 5D Adaptive Volume-Clock challenger skipped: {_vc_exc}")

# --- GRAPH 2: 2D Static SL/TP ATR Grid Heatmap ---
pf_piv = grid_df.pivot(index="SL_ATR", columns="TP_ATR", values="Profit Factor")
sh_piv = grid_df.pivot(index="SL_ATR", columns="TP_ATR", values="Ann. Sharpe")
fig_h, _axs = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
for _ax, _piv, _tit, _cm in [(_axs[0], pf_piv, "M15 Profit Factor (48M Dev)", "viridis"), (_axs[1], sh_piv, "M15 Ann. Sharpe (48M Dev)", "plasma")]:
    _im = _ax.imshow(_piv.values, aspect="auto", cmap=_cm)
    _ax.set_title(_tit)
    _ax.set_xticks(range(len(_piv.columns)), labels=[str(x) for x in _piv.columns])
    _ax.set_yticks(range(len(_piv.index)), labels=[str(x) for x in _piv.index])
    _ax.set_xlabel("TP ATR"); _ax.set_ylabel("SL ATR")
    for _r in range(_piv.shape[0]):
        for _c in range(_piv.shape[1]):
            _v = _piv.iloc[_r, _c]
            if pd.notna(_v): _ax.text(_c, _r, f"{_v:.2f}", ha="center", va="center", fontsize=8, color="white")
    fig_h.colorbar(_im, ax=_ax, fraction=0.046, pad=0.04)
fig_h.suptitle("XAUUSD M15 Static SL/TP ATR Grid (48M Development)")
plt.show(); plt.close(fig_h)

# --- GRAPH 3: Account Equity & Peak-to-Trough Drawdown Curves ---
_eq_plot_map = {lbl: eqc for lbl, eqc in _EQ_PLOT_ITEMS if isinstance(eqc, pd.DataFrame) and not eqc.empty}
_plot_palette = ["#00a152", "#1E88E5", "#D81B60", "#FF7043", "#AB47BC", "#26A69A", "#78909C", "#FFD54F"]
if _eq_plot_map:
    fig_bt, (_eq_ax, _dd_ax) = plt.subplots(2, 1, figsize=(13, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}, constrained_layout=True)
    for _ci, (_klbl, _ec) in enumerate(list(_eq_plot_map.items())[:8]):
        _curve = _plot_thin(_ec); _col = _plot_palette[_ci % len(_plot_palette)]
        _eq_ax.plot(_curve["dt"], _curve["equity_usd"], color=_col, lw=1.0, label=_klbl)
        _dd_ax.plot(_curve["dt"], -_curve["drawdown_usd"], color=_col, lw=0.8)
    _eq_ax.axhline(INITIAL_ACCOUNT_BALANCE_USD, color="#90A4AE", ls=":", lw=0.8)
    _eq_ax.set_title("Account equity (48M Development — Baseline M15 Ablations)")
    _eq_ax.set_ylabel("USD"); _eq_ax.legend(fontsize=7, ncol=2, loc="upper left"); _eq_ax.grid(alpha=0.2)
    _dd_ax.set_title("Peak-to-trough account drawdown"); _dd_ax.set_ylabel("USD"); _dd_ax.grid(alpha=0.2)
    fig_bt.autofmt_xdate(); plt.show(); plt.close(fig_bt)
```

## Cell 02 Output

```text
[MT5 REFRESH] XAUUSD.vx M15: +1 bars -> 523,706 rows (XAU_15m_data.csv)
[MT5 REFRESH] XAUUSD.vx H1: +5 bars -> 58,599 rows (XAUUSD_H1_DATA.csv)
Selected 5 year(s) from M15 CSV: 2021-12-19 22:00:00+00:00 -> 2026-12-18 07:15:00+00:00 (119,741 bars).
Chronological Split: Development = 48m (before 2025-12-18 07:15:00+00:00) | Frozen Holdout = last 12m.


[Plot Figure Rendered]

[H1 ALIGNMENT] loaded from XAUUSD_H1_DATA.csv | Dev Bull=34.9% | Bear=22.1%
[HOLDOUT SPLIT] RESEARCH_END_IDX=96,219 / 119,741 bars (Holdout starts 2025-12-18 07:15:00+00:00)
[UTC ALIGNMENT CHECK] Offset=-2h | Peak Intraday Vol Hour = 14:00 UTC (expected 13:00-14:00 UTC US macro spike)
[RAW BASELINE SIGNALS (5Y)] TP=751 | VE=299
[RAW M15 INDICATOR SIGNALS (5Y)] BASE=6,803 | ATR_REL_VOL_ADX=1,589 | SUPERTREND_H1=4,502 | IMP_VE=657

[M15 ATR GRID 48M DEV] Best Static Grid: SL=1.75 ATR, TP=3.00 ATR (PF=1.122, Ann.Sharpe=0.709, Net=$360.17, Ret/DD=2.104)

=== CELL 1 BASELINE M15 ABLATIONS (48M DEV — WITH ANN. SHARPE) ===
                                    Strategy  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Max DD  Ret_DD_Ratio  MaxGap(d)
               M15_IND_ALL_CORE_COMBO_LDN_NY     196         51.02          1.165        0.432          80.46    12.59         1.139         67
     M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP    1046         51.15          1.083        0.514         246.17    32.30         1.117         13
         M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP     394         58.88          1.081        0.338          80.06    23.39         0.667         37
                  M15_TP_BASE_LONDON_OVERLAP     271         48.71          1.078        0.276          37.80    13.29         0.548         44
   M15_IND_SUPERTREND_H1_SL1_75_TP2_5_LDN_NY    1220         50.33          1.045        0.300         153.24    46.26         0.477         13
                  M15_VE_BASE_LONDON_OVERLAP     151         48.34          1.062        0.162          19.11    12.35         0.297         56
                M15_PORTFOLIO_ST_DUAL_LDN_NY    1459         50.45          1.003        0.023          12.51    59.57         0.033         13
M15_IND_SUPERTREND_H1_SL1_75_TP2_5_LDN_NY_2H    1291         48.80          0.987       -0.092         -43.95    50.49        -0.131         13
             M15_PORTFOLIO_ST_DUAL_LDN_NY_2H    1551         49.13          0.973       -0.215        -109.13    60.46        -0.284         13
    IMP_DUAL_HYBRID_VWAP_SL1_5_TP2_0_OVERLAP     518         49.03          0.880       -0.609        -153.72    50.39        -0.585         23
 IMP_DUAL_HYBRID_VWAP_SL1_5_TP2_0_OVERLAP_2H     525         48.57          0.871       -0.653        -160.24    50.06        -0.617         23
     IMP_DUAL_HYBRID_VWAP_SL1_5_TP2_0_LDN_NY     554         48.38          0.864       -0.709        -185.14    57.06        -0.624         23
  IMP_DUAL_HYBRID_VWAP_SL1_5_TP2_0_LDN_NY_2H     562         48.04          0.858       -0.744        -189.16    56.36        -0.649         23

[PROMOTED DOWNSTREAM (PROFITABLE ONLY)] 5 baseline strategies -> M15_PROMOTED_STRATEGIES_CELL1.csv

=== 5-YEAR FIXED-LOT SCALING ABLATIONS (0.01 vs 0.02 vs 0.03 LOTS) ===
                                         Strategy  Lot_Size  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Net PnL  Max DD (USD)  %Max DD  MaxGap(d)
    FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP      0.01     502         60.56          1.356        1.137         591.64    118.33        120.06    23.39         37
    FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP      0.02     502         60.56          1.356        1.137        1183.06    236.61        240.11    45.59         37
    FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP      0.03     502         60.56          1.356        1.137        1774.72    354.94        360.17    66.69         37
          FIXED_001_M15_IND_ALL_CORE_COMBO_LDN_NY      0.01     262         51.91          1.289        0.606         293.16     58.63        136.92    21.03         67
          FIXED_002_M15_IND_ALL_CORE_COMBO_LDN_NY      0.02     262         51.91          1.289        0.606         586.19    117.24        273.85    34.13         67
          FIXED_003_M15_IND_ALL_CORE_COMBO_LDN_NY      0.03     262         51.91          1.289        0.606         879.43    175.89        410.77    43.08         67
FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP      0.01    1354         51.40          1.120        0.658         643.07    128.61        250.64    32.30         13
FIXED_002_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP      0.02    1354         51.40          1.120        0.658        1285.93    257.19        501.28    50.98         13
FIXED_003_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP      0.03    1354         51.40          1.120        0.658        1929.13    385.83        751.93    63.16         13
             FIXED_001_M15_TP_BASE_LONDON_OVERLAP      0.01     347         49.86          1.317        0.813         268.23     53.65         69.01    13.29         44
             FIXED_002_M15_TP_BASE_LONDON_OVERLAP      0.02     347         49.86          1.317        0.813         536.43    107.29        138.03    25.62         44
             FIXED_003_M15_TP_BASE_LONDON_OVERLAP      0.03     347         49.86          1.317        0.813         804.68    160.94        207.04    37.10         44
             FIXED_001_M15_VE_BASE_LONDON_OVERLAP      0.01     192         48.96          1.155        0.352          83.18     16.64         64.27    12.35         56
             FIXED_002_M15_VE_BASE_LONDON_OVERLAP      0.02     192         48.96          1.155        0.352         166.32     33.26        128.53    23.78         56
             FIXED_003_M15_VE_BASE_LONDON_OVERLAP      0.03     192         48.96          1.155        0.352         249.43     49.89        192.80    34.37         56

=== 5-YEAR ATR-NORMALIZED DYNAMIC RISK SIZING (DD >= 15% HALVES RISK) ===
                                               Strategy  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Net PnL  Max DD (USD)  %Max DD  Avg Lot  Max Lot  MaxGap(d)
    DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP     502         60.56          1.355        1.140         594.52    118.90        115.73    22.33    0.010     0.02         37
    DYN_1.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP     502         60.56          1.356        1.137         591.64    118.33        120.06    23.39    0.010     0.01         37
    DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP     502         60.56          1.309        1.047         558.44    111.69        150.81    29.52    0.012     0.02         37
DYN_1.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP    1354         51.40          1.122        0.671         656.36    131.27        250.64    31.62    0.010     0.02         13
             DYN_1.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP     347         49.86          1.261        0.713         239.34     47.87        100.30    19.22    0.012     0.02         44
DYN_1.5PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP    1354         51.40          1.107        0.615         615.18    123.04        276.48    38.91    0.011     0.03         13
          DYN_1.0PCT_DD15_M15_IND_ALL_CORE_COMBO_LDN_NY     262         51.91          1.289        0.606         293.16     58.63        136.92    21.03    0.010     0.01         67
          DYN_1.5PCT_DD15_M15_IND_ALL_CORE_COMBO_LDN_NY     262         51.91          1.266        0.581         285.01     57.00        136.92    21.29    0.011     0.02         67
          DYN_2.0PCT_DD15_M15_IND_ALL_CORE_COMBO_LDN_NY     262         51.91          1.221        0.534         276.98     55.40        136.92    21.56    0.015     0.03         67
             DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP     347         49.86          1.245        0.703         246.27     49.25        122.39    22.97    0.013     0.04         44
DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP    1354         51.40          1.105        0.605         616.46    123.29        330.69    42.28    0.012     0.05         13
             DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP     347         49.86          1.197        0.595         224.22     44.84        145.62    26.65    0.015     0.05         44
             DYN_1.0PCT_DD15_M15_VE_BASE_LONDON_OVERLAP     192         48.96          1.155        0.359          85.83     17.17         61.99    11.91    0.011     0.02         56
             DYN_1.5PCT_DD15_M15_VE_BASE_LONDON_OVERLAP     192         48.96          1.105        0.274          72.55     14.51         85.62    16.12    0.015     0.03         56
             DYN_2.0PCT_DD15_M15_VE_BASE_LONDON_OVERLAP     192         48.96          1.064        0.178          52.85     10.57         94.54    18.04    0.020     0.04         56

=== CELL 1 ISOLATED R&D LAB: M15 TECHNICAL INDICATOR ABLATIONS + IMPROVED TP/VE (NOT REWIRED DOWNSTREAM — AWAITING GREEN LIGHT) ===
                      RD_Strategy             Session  Dev_48M_Tr  Dev_PF  Dev_Sharpe  Dev_PnL($)  5Y_Tr  5Y_WR%  5Y_PF  5Y_Sharpe  5Y_PnL($)  5Y_MaxDD%  MaxGap(d)  Y2021($)  Y2022($)  Y2023($)  Y2024($)  Y2025($)  Y2026($)
   IMP_TP_SL2_0_TP1_5_VWAP_LDN_NY           LONDON_NY         269   1.156       0.500       95.30    351   60.11  1.403      0.996     455.78      14.42         44       0.0      -3.8     -27.7       2.3     137.7     347.3
  IMP_TP_SL2_0_TP1_5_VWAP_OVERLAP LONDON_PLUS_OVERLAP         234   1.180       0.556       99.06    301   61.79  1.434      0.992     426.68      13.07         44       0.0       3.9     -29.7       7.8     120.6     324.0
     IMP_DUAL_HYBRID_VWAP_OVERLAP LONDON_PLUS_OVERLAP         510   1.050       0.241       62.44    641   59.75  1.242      0.912     518.34      28.10         23       0.0      27.5     -43.2     -44.5     114.6     463.9
      IMP_DUAL_HYBRID_VWAP_LDN_NY           LONDON_NY         549   1.035       0.174       47.36    697   58.82  1.205      0.813     482.87      30.23         23       0.0      21.2     -48.3     -33.1     109.2     433.9
      M15_IND_ATR_REL_VOL_OVERLAP LONDON_PLUS_OVERLAP        1087   1.058       0.382      193.14   1329   51.92  1.145      0.782     767.54      36.25          9       8.3      52.4    -139.2      20.5     230.1     595.5
  M15_IND_ATR_REL_VOL_ADX_OVERLAP LONDON_PLUS_OVERLAP         692   1.081       0.419      168.30    850   50.94  1.154      0.649     526.71      25.90         17       4.6      59.2     -71.5       1.4     140.3     392.7
       M15_IND_ATR_REL_VOL_LDN_NY           LONDON_NY        1144   1.067       0.445      233.70   1415   51.66  1.113      0.639     664.09      41.93          9       8.3      46.8    -161.9      60.1     259.3     451.5
    M15_IND_SUPERTREND_H1_OVERLAP LONDON_PLUS_OVERLAP        1020   1.063       0.394      197.19   1313   51.71  1.102      0.563     572.19      35.50         13       8.3      91.8    -149.8      88.2     187.6     346.0
   M15_IND_ATR_REL_VOL_ADX_LDN_NY           LONDON_NY         734   1.125       0.647      271.97    917   50.93  1.124      0.550     476.82      31.68         17       4.6      56.9     -88.3      39.5     225.0     239.1
    M15_IND_ALL_CORE_COMBO_LDN_NY           LONDON_NY         206   1.131       0.365       73.53    278   48.92  1.192      0.444     229.86      26.58         67       9.4      24.1       5.7      34.7       6.3     149.6
         M15_IND_BASELINE_OVERLAP LONDON_PLUS_OVERLAP        1512   0.994      -0.049      -30.21   1942   50.72  1.042      0.296     358.33      64.13          9       8.8     -40.2    -201.3      88.0     170.3     332.8
          M15_IND_RSI_MOM_OVERLAP LONDON_PLUS_OVERLAP        1483   0.975      -0.198     -120.13   1905   50.29  1.035      0.245     293.30      71.09          9       8.8     -65.8    -227.9      68.9     151.6     357.7
     M15_IND_SUPERTREND_H1_LDN_NY           LONDON_NY        1346   1.012       0.082       45.01   1722   49.88  1.028      0.175     198.57      57.37          7       6.4      81.6    -232.0      31.1     211.3     100.2
        M15_IND_BB_EXP_ADX_LDN_NY           LONDON_NY         785   1.062       0.332      137.87    954   49.58  1.034      0.162     129.79      41.95         12       8.8      23.2    -125.3      43.3     196.7     -16.9
          M15_IND_ADX_DMI_OVERLAP LONDON_PLUS_OVERLAP         954   1.008       0.050       23.67   1220   49.92  1.026      0.141     138.46      64.35         17       5.1       6.5     -88.2      41.3      92.3      81.5
      M15_IND_DONCHIAN_POS_LDN_NY           LONDON_NY        1892   0.986      -0.123      -80.85   2406   49.25  1.017      0.127     168.59      73.88          7      11.7     -31.9    -256.9      53.8     214.1     177.8
           M15_IND_ADX_DMI_LDN_NY           LONDON_NY        1238   1.037       0.251      131.59   1591   49.78  1.018      0.110     120.53      61.65         10       4.3      17.0    -171.6      38.1     301.4     -68.7
M15_IND_ATR_REL_VOL_ADX_H1_LDN_NY           LONDON_NY         334   1.072       0.268       69.70    407   49.88  1.014      0.047      24.91      41.66         38       1.1      18.3     -66.6      68.3      42.2     -38.4
          M15_IND_BASELINE_LDN_NY           LONDON_NY        1975   0.980      -0.174     -116.98   2524   49.52  1.002      0.016      21.18      82.36          7       8.0     -44.6    -301.0      71.7     229.1      58.0
           M15_IND_RSI_MOM_LDN_NY           LONDON_NY        1939   0.968      -0.282     -187.59   2482   49.27  0.996     -0.031     -41.98      90.02          7       8.0     -65.8    -318.0      52.7     215.7      65.5
   IMP_VE_SL2_0_TP2_0_CAD_OVERLAP LONDON_PLUS_OVERLAP         301   0.877      -0.505     -117.04    370   48.92  0.971     -0.098     -45.53      41.98         40       0.0       6.3       5.4    -129.6     -10.7      83.1
         M15_IND_MACD_HIST_LDN_NY           LONDON_NY         817   0.999      -0.008       -3.38   1060   48.49  0.962     -0.202    -179.99      88.30         13       9.9     -40.6     -53.2      74.5      34.1    -204.7
    IMP_VE_SL2_0_TP2_0_CAD_LDN_NY           LONDON_NY         306   0.857      -0.593     -141.13    378   48.41  0.924     -0.270    -125.74      45.80         40       0.0       6.3      -0.4    -125.3     -33.3      27.0
        M15_IND_MACD_HIST_OVERLAP LONDON_PLUS_OVERLAP         671   0.990      -0.052      -20.95    830   48.19  0.872     -0.661    -499.95     100.00         14       9.9     -24.6     -53.3      67.5     -19.1    -480.2

=== 5D. PARALLEL CHALLENGER SLEEVE: ADAPTIVE CAUSAL VOLUME-CLOCK 48/DAY (from M5) ===
  [RETURN NORMALITY] Time-Clock M15 Kurtosis = 49.44 -> Adaptive Vol-Clock 48/d Kurtosis = 25.79
      Split           Strategy  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Max DD  MaxGap(d)
    48M_DEV ADAPT_VC_48d_HOLD8    1667         46.43          1.028        0.220         153.40   100.00          6
12M_HOLDOUT ADAPT_VC_48d_HOLD8     344         50.00          1.223        1.502         718.78    37.97          5
    FULL_5Y ADAPT_VC_48d_HOLD8    2011         47.04          1.100        0.658         872.18   100.00          6


[Plot Figure Rendered]

[Plot Figure Rendered]
```
