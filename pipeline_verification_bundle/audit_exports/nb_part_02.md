# Strategy_Tester2.ipynb — Audit Export (Part 2/10)

## Cell 2 [Code | exec=1]

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
from matplotlib.collections import LineCollection
from pathlib import Path as _Path

PLOT_MAX_POINTS = 1400

def _plot_thin(frame, max_points=PLOT_MAX_POINTS):
    if len(frame) <= max_points: return frame
    return frame.iloc[np.unique(np.linspace(0, len(frame)-1, max_points, dtype=int))]

# ============================================================================
# 0. PATH CONFIGURATION
# ============================================================================
DATA_YEARS = 5
HOLDOUT_MONTHS = 12  # Last 12 months of the 5-year dataset reserved as untouched OOS holdout
MIN_PROSPECTIVE_HOLDOUT_BARS = 10000
if isinstance(DATA_YEARS, bool) or not isinstance(DATA_YEARS, int) or DATA_YEARS < 1:
    raise ValueError("DATA_YEARS must be a positive whole number, such as 1, 2, or 3")

M5_PATH  = "data/raw/XAU_5m_data.csv"
M15_PATH = "data/raw/XAU_15m_data.csv"
H1_PATH  = "data/raw/XAUUSD_H1_DATA.csv"
H1_CSV_FALLBACK_PATH = _Path(r"C:\GoldRegime_X\data\raw\XAUUSD_H1_DATA.csv")
REPORT_DIR = _Path.cwd() / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SOURCE_TIMEZONE = "UTC"
SESSION_TIMEZONE = "UTC"
M5_TIMESTAMP_CONVENTION = "bar_open"
M15_TIMESTAMP_CONVENTION = "bar_open"
H1_TIMESTAMP_CONVENTION = "bar_open"
CALENDAR_CSV_PATH = _Path(r"C:\GoldRegime_X\data\raw\US_High_Impact_Calendar.csv")
CALENDAR_SOURCE_UTC_OFFSET_HOURS = 2.0
# MT5 copy_rates_from_pos() & exported MT5 CSVs use broker server time (UTC+2), not true UTC.
DATA_SOURCE_UTC_OFFSET_HOURS = CALENDAR_SOURCE_UTC_OFFSET_HOURS
CALENDAR_MIN_ANCHOR_MATCH_RATE = 0.95
FINAL_VALIDATION_START_UTC = None
if M5_TIMESTAMP_CONVENTION not in {"bar_open", "bar_close"}:
    raise ValueError("M5_TIMESTAMP_CONVENTION must be 'bar_open' or 'bar_close'")
if M15_TIMESTAMP_CONVENTION not in {"bar_open", "bar_close"}:
    raise ValueError("M15_TIMESTAMP_CONVENTION must be 'bar_open' or 'bar_close'")
if H1_TIMESTAMP_CONVENTION not in {"bar_open", "bar_close"}:
    raise ValueError("H1_TIMESTAMP_CONVENTION must be 'bar_open' or 'bar_close'")

# Valetax Standard XAUUSD.vx settings
INITIAL_ACCOUNT_BALANCE_USD = 500.0
BROKER_ACCOUNT_TYPE = "STANDARD"
BROKER_SYMBOL = "XAUUSD.vx"
BROKER_CONTRACT_SIZE_OZ_PER_LOT = 100.0
BROKER_MIN_LOT = 0.01
BROKER_MAX_LOT = 50.0
BROKER_LOT_STEP = 0.01
BROKER_TICK_SIZE = 0.01
BROKER_SPREAD_POINTS = 30.0
BROKER_SPREAD_USD_PER_OZ = BROKER_SPREAD_POINTS * BROKER_TICK_SIZE  # $0.30 total spread
BROKER_COMMISSION_USD_PER_LOT = 0.0
BROKER_ENTRY_SLIPPAGE_POINTS = 0.0
BROKER_EXIT_SLIPPAGE_POINTS = 0.0
BROKER_LEVERAGE_TIERS = (
    (1000.0, 2000.0), (3000.0, 1500.0), (5000.0, 1300.0),
    (10000.0, 1000.0), (30000.0, 700.0), (50000.0, 500.0),
    (100000.0, 300.0), (float("inf"), 100.0),
)
BROKER_LEVERAGE_TIER_LEVELS = [1000.0, 3000.0, 5000.0, 10000.0, 30000.0, 50000.0, 100000.0]
BROKER_LEVERAGE_DOWNWARD_HYSTERESIS = {1: 900.0, 2: 2700.0, 3: 4500.0, 4: 9000.0, 5: 27000.0, 6: 45000.0, 7: 90000.0}
BROKER_LEVERAGE_BY_TIER = [2000.0, 1500.0, 1300.0, 1000.0, 700.0, 500.0, 300.0, 100.0]
BROKER_MARGIN_CALL_LEVEL_PCT = 60.0
BROKER_STOP_OUT_LEVEL_PCT = 30.0
BROKER_ROLLOVER_HOUR_UTC = 0
BROKER_ROLLOVER_MINUTE_UTC = 0
BROKER_ROLLOVER_HALF_LEVERAGE_HOURS = 2
BROKER_ROLLOVER_SPECIAL_MINUTES = 15
BROKER_SPECIAL_WINDOW_LEVERAGE_CAP = 200.0
BROKER_SWAP_LONG = 0.0
BROKER_SWAP_SHORT = 0.0
FIXED_LOT_SIZE = BROKER_MIN_LOT
FIXED_EXPOSURE_OZ = FIXED_LOT_SIZE * BROKER_CONTRACT_SIZE_OZ_PER_LOT  # 1 oz
assert FIXED_LOT_SIZE >= BROKER_MIN_LOT and FIXED_LOT_SIZE % BROKER_LOT_STEP < 1e-10

def _valetax_effective_leverage(equity_usd, timestamp, current_tier=None):
    equity = float(equity_usd)
    if equity < 1.0:
        return 0.0, -1
    if equity < 1000.0: upward_tier = 0
    elif equity < 3000.0: upward_tier = 1
    elif equity < 5000.0: upward_tier = 2
    elif equity < 10000.0: upward_tier = 3
    elif equity < 30000.0: upward_tier = 4
    elif equity < 50000.0: upward_tier = 5
    elif equity < 100000.0: upward_tier = 6
    else: upward_tier = 7
    tier = upward_tier if current_tier is None or current_tier < 0 or upward_tier > current_tier else int(current_tier)
    while tier > 0 and equity <= BROKER_LEVERAGE_DOWNWARD_HYSTERESIS[tier]:
        tier -= 1
    normal = BROKER_LEVERAGE_BY_TIER[tier]
    ts = pd.Timestamp(timestamp)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    roll = ts.normalize() + pd.Timedelta(hours=BROKER_ROLLOVER_HOUR_UTC, minutes=BROKER_ROLLOVER_MINUTE_UTC)
    distance = min(abs(ts - (roll + pd.Timedelta(days=d))) for d in (-1, 0, 1))
    if distance <= pd.Timedelta(minutes=BROKER_ROLLOVER_SPECIAL_MINUTES):
        return min(normal, BROKER_SPECIAL_WINDOW_LEVERAGE_CAP), tier
    if distance <= pd.Timedelta(hours=BROKER_ROLLOVER_HALF_LEVERAGE_HOURS):
        return normal * 0.5, tier
    return normal, tier

# ============================================================================
# 1. Broker-Agnostic Automatic MT5 Data Updater (Gold only, M5/M15/H1)
# ============================================================================
AUTO_UPDATE_DATA = True
PREFERRED_GOLD_SYMBOL = None
TF_TO_XAU_RAW = {"M5": M5_PATH, "M15": M15_PATH, "H1": H1_PATH}
TF_MINUTES = {"M5": 5, "M15": 15, "H1": 60}
INITIAL_BACKFILL_BARS = {"M5": 75000, "M15": 25000, "H1": 10000}
FETCH_BUFFER_BARS = 5
MAX_FETCH_BARS = 200000

def _resolve_target(path):
    path = _Path(path)
    if path.exists():
        return path
    alt = _Path.cwd().parent / path
    if alt.exists():
        return alt
    root_alt = _Path(r"C:\GoldRegime_X") / path
    if root_alt.exists():
        return root_alt
    return path

def _detect_csv_sep(path):
    path = _Path(path)
    if not path.exists():
        return ";"
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            hdr = f.readline()
        return ";" if ";" in hdr else ","
    except Exception:
        return ";"

def _parse_xau_timestamps(series):
    ts = pd.to_datetime(series, format="%Y.%m.%d %H:%M", errors="coerce")
    if ts.isna().mean() > 0.5:
        ts = pd.to_datetime(series, errors="coerce")
    return ts

def _read_last_ts(path):
    path = _Path(path)
    if not path.exists():
        return None
    try:
        sep = _detect_csv_sep(path)
        df = pd.read_csv(path, sep=sep, dtype=str)
        dcol = [c for c in df.columns if c.strip().lower() in ("date", "time", "datetime", "timestamp")]
        if not dcol:
            return None
        ts = _parse_xau_timestamps(df[dcol[0]]).dropna()
        return ts.max() if len(ts) else None
    except Exception as exc:
        print("   [warn] could not read last timestamp from %s: %s" % (path.name, exc))
        return None

def _bars_needed(tf, last_dt, now):
    tfu = str(tf).upper()
    if last_dt is None:
        return int(INITIAL_BACKFILL_BARS.get(tfu, 25000))
    minutes = TF_MINUTES.get(tfu, 15)
    gap_min = (now - last_dt).total_seconds() / 60.0
    if gap_min <= 0:
        return int(FETCH_BUFFER_BARS)
    n = int(gap_min // minutes) + int(FETCH_BUFFER_BARS)
    return max(1, min(n, int(MAX_FETCH_BARS)))

def _mt5_connect_and_verify():
    import MetaTrader5 as mt5
    if not mt5.initialize():
        raise RuntimeError("MT5 initialize() failed: %s" % (mt5.last_error(),))
    term_info = mt5.terminal_info()
    acc_info = mt5.account_info()
    if term_info is None or not term_info.connected or acc_info is None:
        mt5.shutdown()
        raise RuntimeError("MT5 is open but not logged in or connected to a broker server.")
    algo_status = "ENABLED" if term_info.trade_allowed else "DISABLED (Data fetch still works)"
    print(f"[mt5-session] Broker: {acc_info.company} | Account: {acc_info.login} ({acc_info.server})")
    print(f"[mt5-session] Algo Trading Button: {algo_status}")
    return mt5

def _resolve_gold_symbol(mt5, override=None):
    if override and mt5.symbol_select(override, True):
        return override
    exact_candidates = [
        "XAUUSD", "XAUUSDm", "XAUUSDc", "XAUUSD.a", "XAUUSD.i",
        "XAUUSD.pro", "XAUUSD.ecn", "XAUUSD.raw", "XAUUSD.vx",
        "GOLD", "GOLDm", "GOLD.i", "GOLD.pro", "XAU/USD"
    ]
    all_syms = mt5.symbols_get()
    if not all_syms:
        raise RuntimeError("Could not retrieve symbol list from MT5 terminal.")
    sym_map = {s.name: s for s in all_syms}
    for cand in exact_candidates:
        if cand in sym_map and mt5.symbol_select(cand, True):
            return cand
    scored = []
    for s in all_syms:
        name_u = s.name.upper()
        desc_u = getattr(s, "description", "").upper()
        if "XAUUSD" in name_u or ("XAU" in name_u and "USD" in name_u):
            scored.append(((0 if s.visible else 10) + len(s.name), s.name))
        elif name_u.startswith("GOLD") and ("USD" in desc_u or "SPOT" in desc_u):
            scored.append(((5 if s.visible else 15) + len(s.name), s.name))
    if scored:
        scored.sort(key=lambda x: x[0])
        for _, best_name in scored:
            if mt5.symbol_select(best_name, True):
                return best_name
    raise RuntimeError("No Gold (XAUUSD / GOLD) symbol found on this broker account.")

def _fetch_mt5(mt5, symbol, tf, n_bars):
    tfu = str(tf).upper()
    tf_const = {"M5": mt5.TIMEFRAME_M5, "M15": mt5.TIMEFRAME_M15, "H1": mt5.TIMEFRAME_H1}.get(tfu)
    if tf_const is None:
        print("   [warn] unsupported timeframe %s" % tf)
        return None
    try:
        if not mt5.symbol_select(symbol, True):
            print("   [warn] could not select %s in Market Watch: %s" % (symbol, mt5.last_error()))
    except Exception as exc:
        print("   [warn] symbol_select(%s) failed: %s" % (symbol, exc))
    rates = mt5.copy_rates_from_pos(symbol, tf_const, 0, int(n_bars) + 1)
    if rates is None or len(rates) == 0:
        print("   [warn] MT5 returned no bars for %s %s: %s" % (symbol, tf, mt5.last_error()))
        return None
    r = pd.DataFrame(rates)
    r["dt"] = pd.to_datetime(r["time"], unit="s", utc=True)
    minutes = int(TF_MINUTES.get(tfu, 15))
    now_utc = pd.Timestamp.now(tz="UTC")
    r = r.loc[(r["dt"] + pd.Timedelta(minutes=minutes)) <= now_utc].copy()
    if r.empty:
        print("   [warn] no completed bars for %s %s after excluding forming candle" % (symbol, tf))
        return None
    r = r.sort_values("dt").drop_duplicates(subset=["dt"], keep="last").reset_index(drop=True)
    assert r["dt"].is_monotonic_increasing and r["dt"].is_unique
    return r

def _append_xau_semicolon(path, r):
    path = _resolve_target(path)
    sep = _detect_csv_sep(path) if path.exists() else ";"
    new = pd.DataFrame({
        "Date": r["dt"].dt.strftime("%Y.%m.%d %H:%M"),
        "Open": r["open"], "High": r["high"], "Low": r["low"], "Close": r["close"],
        "Volume": r["tick_volume"],
    })
    if "spread" in r.columns:
        new["Spread"] = r["spread"]
    if path.exists():
        existing = pd.read_csv(path, sep=sep, dtype=str)
        cols = list(existing.columns)
        date_col = next((c for c in cols if c.strip().lower() in ("date", "time", "datetime", "timestamp")), None)
        if date_col is None:
            raise ValueError("Unexpected XAU schema (no Date/Time column): %s" % cols)
        sample_ts = str(existing[date_col].dropna().iloc[0]) if existing[date_col].dropna().shape[0] else ""
        date_fmt = "%Y-%m-%d %H:%M:%S" if ("-" in sample_ts and sample_ts.count(":") == 2) else (
            "%Y-%m-%d %H:%M" if "-" in sample_ts else "%Y.%m.%d %H:%M"
        )
        new["Date"] = r["dt"].dt.strftime(date_fmt)
        aligned = {}
        for c in cols:
            cl = c.strip().lower()
            if c == date_col: aligned[c] = new["Date"].astype(str)
            elif cl == "open": aligned[c] = new["Open"].astype(str)
            elif cl == "high": aligned[c] = new["High"].astype(str)
            elif cl == "low": aligned[c] = new["Low"].astype(str)
            elif cl == "close": aligned[c] = new["Close"].astype(str)
            elif cl in ("volume", "tickvol", "vol", "tick_volume"): aligned[c] = new["Volume"].astype(str)
            elif cl == "spread": aligned[c] = (new["Spread"].astype(str) if "Spread" in new.columns else pd.Series([""] * len(new)))
            else: aligned[c] = pd.Series([""] * len(new))
        combined = pd.concat([existing, pd.DataFrame(aligned)[cols]], ignore_index=True)
    else:
        date_col = "Date"
        combined = new
        cols = list(new.columns)
    key = _parse_xau_timestamps(combined[date_col])
    combined = combined.assign(_k=key).dropna(subset=["_k"])
    combined = combined.drop_duplicates(subset=["_k"], keep="last").sort_values("_k")
    assert combined["_k"].is_monotonic_increasing and combined["_k"].is_unique
    combined = combined.drop(columns=["_k"])[cols]
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(path, sep=sep, index=False)
    return len(new), len(combined)

if not AUTO_UPDATE_DATA:
    print("[data-updater] AUTO_UPDATE_DATA=False - skipping MT5 refresh; using existing CSVs.")
else:
    try:
        _mt5 = _mt5_connect_and_verify()
    except Exception as _exc:
        _mt5 = None
        print("[data-updater] MT5 unavailable (%s)." % _exc)
        print("               Using existing Gold CSV files unchanged.")
    if _mt5 is not None:
        try:
            _active_symbol = _resolve_gold_symbol(_mt5, PREFERRED_GOLD_SYMBOL)
            _now = pd.Timestamp.now()
            print("=" * 74)
            print(f"MT5 GOLD DATA UPDATE (Symbol: {_active_symbol})  -  {_now.strftime('%Y-%m-%d %H:%M')}")
            print("=" * 74)
            _touched = 0
            for _tf, _path in TF_TO_XAU_RAW.items():
                _resolved = _resolve_target(_path)
                _last = _read_last_ts(_resolved)
                _n = _bars_needed(_tf, _last, _now)
                _r = _fetch_mt5(_mt5, _active_symbol, _tf, _n)
                if _r is None:
                    continue
                _added, _total = _append_xau_semicolon(_path, _r)
                _touched += 1
                _from = _last.strftime("%Y-%m-%d %H:%M") if _last is not None else "(new file)"
                print("  [ok] %-10s %-3s  from %-16s  +%d bars -> %d rows  (%s)"
                      % (_active_symbol, _tf, _from, _added, _total, _resolved.name))
            if _touched == 0:
                print("  (no files updated - check MT5 Market Watch)")
        finally:
            try: _mt5.shutdown()
            except Exception: pass
        print("Data refresh complete. Proceeding to load M5/M15/H1 CSVs, plot sessions, and run backtest...\n")

# ============================================================================
# 2. LOAD & PROCESS 5-YEAR M5 + M15 CSV DATA (WITH ZERO-LOOKAHEAD M15 MERGE)
# ============================================================================
csv_file_m5 = _resolve_target(M5_PATH)
if not csv_file_m5.exists():
    raise FileNotFoundError(f"Could not find M5 CSV at {csv_file_m5}")

raw_df = pd.read_csv(csv_file_m5, sep=_detect_csv_sep(csv_file_m5))
raw_df.columns = [c.strip().capitalize() for c in raw_df.columns]
raw_df["dt"] = _parse_xau_timestamps(raw_df["Date"]) - pd.to_timedelta(DATA_SOURCE_UTC_OFFSET_HOURS, unit="h")
raw_df["dt"] = raw_df["dt"].dt.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT").dt.tz_convert(SESSION_TIMEZONE)
raw_df = raw_df.dropna(subset=["dt"]).copy()
raw_df["signal_dt"] = raw_df["dt"] + (pd.Timedelta(minutes=5) if M5_TIMESTAMP_CONVENTION == "bar_open" else pd.Timedelta(0))
for col in ["Open", "High", "Low", "Close", "Volume", "Spread"]:
    if col in raw_df.columns:
        raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")

raw_df = raw_df.dropna(subset=["dt", "Open", "High", "Low", "Close"]).sort_values("dt").reset_index(drop=True)

latest_ts = raw_df["dt"].max()
data_start_ts = latest_ts - pd.DateOffset(years=DATA_YEARS)
FINAL_VALIDATION_START_UTC = latest_ts - pd.DateOffset(months=HOLDOUT_MONTHS)
df_1y = raw_df[raw_df["dt"] >= data_start_ts].copy().reset_index(drop=True)
if df_1y.empty:
    raise ValueError("No M5 rows remain after applying DATA_YEARS; check the CSV timestamps.")
print(f"Selected {DATA_YEARS} year(s) from M5 CSV: {df_1y['dt'].min()} through latest available {df_1y['dt'].max()} ({len(df_1y):,} bars).")
print(f"Chronological Split: Development/WFO = {DATA_YEARS * 12 - HOLDOUT_MONTHS}m (before {FINAL_VALIDATION_START_UTC}) | Untouched OOS Holdout = last {HOLDOUT_MONTHS}m.")

# Compute M5 Scalping Indicators: EMA 20, EMA 50, ATR 14, and Daily Anchored VWAP
df_1y["EMA_20"] = df_1y["Close"].ewm(span=20, adjust=False).mean()
df_1y["EMA_50"] = df_1y["Close"].ewm(span=50, adjust=False).mean()

tr1 = df_1y["High"] - df_1y["Low"]
tr2 = (df_1y["High"] - df_1y["Close"].shift(1)).abs()
tr3 = (df_1y["Low"] - df_1y["Close"].shift(1)).abs()
df_1y["TR"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
df_1y["ATR_14"] = df_1y["TR"].rolling(14).mean()

df_1y["date_only"] = df_1y["dt"].dt.date
df_1y["session_date"] = df_1y["signal_dt"].dt.date
df_1y["typ_price"] = (df_1y["High"] + df_1y["Low"] + df_1y["Close"]) / 3.0
df_1y["pv"] = df_1y["typ_price"] * df_1y["Volume"].clip(lower=1)
df_1y["VWAP"] = (
    df_1y.groupby("date_only")["pv"].cumsum()
    / df_1y["Volume"].clip(lower=1).groupby(df_1y["date_only"]).cumsum()
)

# Load M15 CSV (or resample from M5 if missing)
csv_file_m15 = _resolve_target(M15_PATH)
if csv_file_m15.exists():
    m15_raw = pd.read_csv(csv_file_m15, sep=_detect_csv_sep(csv_file_m15))
    m15_raw.columns = [c.strip().capitalize() for c in m15_raw.columns]
    m15_raw["dt"] = _parse_xau_timestamps(m15_raw["Date"]) - pd.to_timedelta(DATA_SOURCE_UTC_OFFSET_HOURS, unit="h")
    m15_raw["dt"] = m15_raw["dt"].dt.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT").dt.tz_convert(SESSION_TIMEZONE)
    m15_raw = m15_raw.dropna(subset=["dt"]).copy()
    for col in ["Open", "High", "Low", "Close"]:
        if col in m15_raw.columns:
            m15_raw[col] = pd.to_numeric(m15_raw[col], errors="coerce")
    m15_df = m15_raw.dropna(subset=["dt", "Close"]).sort_values("dt").reset_index(drop=True)
    m15_source = f"loaded from {csv_file_m15.name}"
else:
    m15_df = (
        raw_df.set_index("dt")
        .resample("15min")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
        .dropna()
        .reset_index()
    )
    m15_source = "resampled from M5 (M15 file not found)"
    M15_TIMESTAMP_CONVENTION = "bar_open"

m15_df["M15_EMA_20"] = m15_df["Close"].ewm(span=20, adjust=False).mean()
m15_df["M15_EMA_50"] = m15_df["Close"].ewm(span=50, adjust=False).mean()
m15_df["M15_EMA50_Slope"] = m15_df["M15_EMA_50"].diff(3)

m15_bull = (m15_df["Close"] > m15_df["M15_EMA_50"]) & (m15_df["M15_EMA_20"] > m15_df["M15_EMA_50"]) & (m15_df["M15_EMA50_Slope"] > 0)
m15_bear = (m15_df["Close"] < m15_df["M15_EMA_50"]) & (m15_df["M15_EMA_20"] < m15_df["M15_EMA_50"]) & (m15_df["M15_EMA50_Slope"] < 0)
m15_df["m15_regime"] = np.where(m15_bull, 1, np.where(m15_bear, -1, 0))

# M15 Mean-Reversion / Structural Liquidity-Sweep Module (Strictly Causal, Zero-Lookahead)
_m15_tr = pd.concat([
    m15_df["High"] - m15_df["Low"],
    (m15_df["High"] - m15_df["Close"].shift(1)).abs(),
    (m15_df["Low"] - m15_df["Close"].shift(1)).abs(),
], axis=1).max(axis=1)
m15_df["M15_ATR_14"] = _m15_tr.rolling(14, min_periods=14).mean()
_m15_dm_up = m15_df["High"].diff()
_m15_dm_dn = -m15_df["Low"].diff()
_m15_pdm = pd.Series(np.where((_m15_dm_up > _m15_dm_dn) & (_m15_dm_up > 0), _m15_dm_up, 0.0), index=m15_df.index)
_m15_mdm = pd.Series(np.where((_m15_dm_dn > _m15_dm_up) & (_m15_dm_dn > 0), _m15_dm_dn, 0.0), index=m15_df.index)
_m15_pdi = 100.0 * _m15_pdm.rolling(14, min_periods=14).mean() / m15_df["M15_ATR_14"].replace(0, np.nan)
_m15_mdi = 100.0 * _m15_mdm.rolling(14, min_periods=14).mean() / m15_df["M15_ATR_14"].replace(0, np.nan)
_m15_dx  = 100.0 * (_m15_pdi - _m15_mdi).abs() / (_m15_pdi + _m15_mdi).replace(0, np.nan)
m15_df["M15_ADX_14"] = _m15_dx.rolling(14, min_periods=14).mean()
_m15_bb_mid = m15_df["Close"].rolling(20, min_periods=20).mean()
_m15_bb_std = m15_df["Close"].rolling(20, min_periods=20).std()
_m15_bb_hi  = _m15_bb_mid + 2.0 * _m15_bb_std
_m15_bb_lo  = _m15_bb_mid - 2.0 * _m15_bb_std
_m15_sw_hi  = m15_df["High"].rolling(20, min_periods=20).max().shift(1)
_m15_sw_lo  = m15_df["Low"].rolling(20, min_periods=20).min().shift(1)
_m15_mr_ok  = (m15_df["M15_ADX_14"] <= 30.0) & (m15_df["M15_ATR_14"] > 0)
_m15_sweep_l = (_m15_mr_ok & (m15_df["Low"] < _m15_sw_lo) & (m15_df["Low"] <= _m15_bb_lo) & (m15_df["Close"] > _m15_sw_lo) & (m15_df["Close"] > m15_df["Open"])).fillna(False)
_m15_sweep_s = (_m15_mr_ok & (m15_df["High"] > _m15_sw_hi) & (m15_df["High"] >= _m15_bb_hi) & (m15_df["Close"] < _m15_sw_hi) & (m15_df["Close"] < m15_df["Open"])).fillna(False)
m15_df["m15_sweep_sig"] = np.where(_m15_sweep_l, 1, np.where(_m15_sweep_s, -1, 0)).astype(int)

# M15 Volatility Squeeze Breakout (BB(20, 2.0) inside KC(20, 1.5*ATR) -> directional expansion)
_m15_kc_mid = m15_df["Close"].ewm(span=20, adjust=False).mean()
_m15_kc_hi  = _m15_kc_mid + 1.5 * m15_df["M15_ATR_14"]
_m15_kc_lo  = _m15_kc_mid - 1.5 * m15_df["M15_ATR_14"]
_m15_sqz_on = (_m15_bb_hi < _m15_kc_hi) & (_m15_bb_lo > _m15_kc_lo)
_m15_sqz_recent = _m15_sqz_on.shift(1).fillna(False) | _m15_sqz_on.shift(2).fillna(False)
_m15_sqz_fire_l = (_m15_sqz_recent & (~_m15_sqz_on) & (m15_df["Close"] > _m15_bb_hi) & (m15_df["Close"] > m15_df["Open"]) & (m15_df["m15_regime"] == 1)).fillna(False)
_m15_sqz_fire_s = (_m15_sqz_recent & (~_m15_sqz_on) & (m15_df["Close"] < _m15_bb_lo) & (m15_df["Close"] < m15_df["Open"]) & (m15_df["m15_regime"] == -1)).fillna(False)
m15_df["m15_squeeze_sig"] = np.where(_m15_sqz_fire_l, 1, np.where(_m15_sqz_fire_s, -1, 0)).astype(int)

m15_aligned = m15_df[["dt", "M15_EMA_50", "m15_regime", "m15_sweep_sig", "m15_squeeze_sig"]].copy()
m15_aligned["dt_available"] = m15_aligned["dt"] + (
    pd.Timedelta(minutes=15) if M15_TIMESTAMP_CONVENTION == "bar_open" else pd.Timedelta(0)
)

df_1y = pd.merge_asof(
    df_1y.sort_values("dt"),
    m15_aligned[["dt_available", "M15_EMA_50", "m15_regime", "m15_sweep_sig", "m15_squeeze_sig"]].sort_values("dt_available"),
    left_on="signal_dt",
    right_on="dt_available",
    direction="backward"
)
df_1y["m15_regime"] = df_1y["m15_regime"].fillna(0).astype(int)
# Fire M15 sweep & squeeze strictly once on the exact M5 bar closing at M15 bar close
df_1y["m15_sweep_sig"] = np.where(df_1y["signal_dt"] == df_1y["dt_available"], df_1y["m15_sweep_sig"].fillna(0), 0).astype(int)
df_1y["m15_squeeze_sig"] = np.where(df_1y["signal_dt"] == df_1y["dt_available"], df_1y["m15_squeeze_sig"].fillna(0), 0).astype(int)

# Load H1 CSV (or resample from M5 if missing) for Strictly Causal H1 Macro-Trend Filter (+60m shift)
csv_file_h1 = _resolve_target(H1_PATH)
if not csv_file_h1.exists() and H1_CSV_FALLBACK_PATH.exists():
    csv_file_h1 = H1_CSV_FALLBACK_PATH
if csv_file_h1.exists():
    h1_raw = pd.read_csv(csv_file_h1, sep=_detect_csv_sep(csv_file_h1))
    h1_raw.columns = [c.strip().capitalize() for c in h1_raw.columns]
    _h1_dcol = next((c for c in h1_raw.columns if c.lower() in ("date", "time", "datetime", "timestamp")), "Date")
    h1_raw["dt"] = _parse_xau_timestamps(h1_raw[_h1_dcol]) - pd.to_timedelta(DATA_SOURCE_UTC_OFFSET_HOURS, unit="h")
    h1_raw["dt"] = h1_raw["dt"].dt.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT").dt.tz_convert(SESSION_TIMEZONE)
    h1_raw["Close"] = pd.to_numeric(h1_raw["Close"], errors="coerce")
    h1_df = h1_raw.dropna(subset=["dt", "Close"]).sort_values("dt").drop_duplicates("dt", keep="last").reset_index(drop=True)
    _h1_conv_use = H1_TIMESTAMP_CONVENTION
else:
    h1_df = raw_df.set_index("dt").resample("60min").agg({"Close": "last"}).dropna().reset_index()
    _h1_conv_use = "bar_open"
h1_df["H1_EMA_20"] = h1_df["Close"].ewm(span=20, adjust=False).mean()
h1_df["H1_EMA_50"] = h1_df["Close"].ewm(span=50, adjust=False).mean()
h1_df["H1_EMA50_Slope"] = h1_df["H1_EMA_50"].diff(3)
_h1_bull = (h1_df["Close"] > h1_df["H1_EMA_50"]) & (h1_df["H1_EMA_20"] > h1_df["H1_EMA_50"]) & (h1_df["H1_EMA50_Slope"] > 0)
_h1_bear = (h1_df["Close"] < h1_df["H1_EMA_50"]) & (h1_df["H1_EMA_20"] < h1_df["H1_EMA_50"]) & (h1_df["H1_EMA50_Slope"] < 0)
h1_df["h1_regime"] = np.where(_h1_bull, 1, np.where(_h1_bear, -1, 0)).astype(int)
h1_aligned = h1_df[["dt", "h1_regime"]].copy()
h1_aligned["h1_dt_available"] = h1_aligned["dt"] + (pd.Timedelta(minutes=60) if _h1_conv_use == "bar_open" else pd.Timedelta(0))
df_1y = pd.merge_asof(
    df_1y.sort_values("dt"),
    h1_aligned[["h1_dt_available", "h1_regime"]].sort_values("h1_dt_available"),
    left_on="signal_dt",
    right_on="h1_dt_available",
    direction="backward"
)
df_1y["h1_regime"] = df_1y["h1_regime"].fillna(0).astype(int)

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
        for d in (24, 25, 26):
            hols.add(pd.Timestamp(year=y, month=12, day=d).date())
        hols.add(pd.Timestamp(year=y, month=12, day=31).date())
        hols.add(pd.Timestamp(year=y, month=1, day=1).date())
        hols.add(pd.Timestamp(year=y, month=1, day=2).date())
        easter = _easter_sunday(y)
        hols.add((pd.Timestamp(easter) - pd.Timedelta(days=2)).date())
        jul4 = pd.Timestamp(year=y, month=7, day=4)
        hols.add(jul4.date())
        if jul4.dayofweek == 5: hols.add(pd.Timestamp(year=y, month=7, day=3).date())
        elif jul4.dayofweek == 6: hols.add(pd.Timestamp(year=y, month=7, day=5).date())
        nov1 = pd.Timestamp(year=y, month=11, day=1)
        thu_offset = (3 - nov1.dayofweek) % 7
        thanksgiving = nov1 + pd.Timedelta(days=thu_offset + 21)
        hols.add(thanksgiving.date())
        hols.add((thanksgiving + pd.Timedelta(days=1)).date())
        may31 = pd.Timestamp(year=y, month=5, day=31)
        hols.add((may31 - pd.Timedelta(days=(may31.dayofweek - 0) % 7)).date())
        sep1 = pd.Timestamp(year=y, month=9, day=1)
        hols.add((sep1 + pd.Timedelta(days=(0 - sep1.dayofweek) % 7)).date())
    return hols

_sig_et = df_1y["signal_dt"].dt.tz_convert("America/New_York")
_bar_et = df_1y["dt"].dt.tz_convert("America/New_York")
df_1y["et_dow"] = _bar_et.dt.dayofweek.astype(int)
df_1y["et_min"] = (_bar_et.dt.hour * 60 + _bar_et.dt.minute).astype(int)
df_1y["sig_et_dow"] = _sig_et.dt.dayofweek.astype(int)
df_1y["sig_et_min"] = (_sig_et.dt.hour * 60 + _sig_et.dt.minute).astype(int)

WEEKEND_BLOCK_ENTRY_ET_MIN = 15 * 60 + 30
WEEKEND_FLATTEN_ET_MIN     = 16 * 60 + 30
DAILY_CLOSE_BLOCK_ET_MIN   = 16 * 60
DAILY_CLOSE_FLATTEN_ET_MIN = 16 * 60 + 45

_all_years = sorted(set(_bar_et.dt.year.unique()).union(set(_sig_et.dt.year.unique())))
MAJOR_MARKET_HOLIDAYS_ET = _build_major_market_holidays(range(min(_all_years) - 1, max(_all_years) + 2))
df_1y["is_holiday"] = (
    _bar_et.dt.date.isin(MAJOR_MARKET_HOLIDAYS_ET) |
    _sig_et.dt.date.isin(MAJOR_MARKET_HOLIDAYS_ET)
)
df_1y["is_weekend"] = (
    df_1y["et_dow"].isin([5, 6]) |
    df_1y["sig_et_dow"].isin([5, 6]) |
    ((df_1y["sig_et_dow"] == 4) & (df_1y["sig_et_min"] >= WEEKEND_BLOCK_ENTRY_ET_MIN)) |
    ((df_1y["et_dow"] == 4) & (df_1y["et_min"] >= WEEKEND_BLOCK_ENTRY_ET_MIN))
)
df_1y["is_market_locked"] = df_1y["is_weekend"] | df_1y["is_holiday"]
df_1y["is_weekday_open"] = ~df_1y["is_market_locked"]
print(f"[MARKET HARD LOCKS] Weekend/Fri>=15:30 ET bars locked: {int(df_1y['is_weekend'].sum()):,} | Major Holiday bars locked (Mon-Fri): {int((df_1y['is_holiday'] & ~df_1y['et_dow'].isin([5,6])).sum()):,}")

time_float = df_1y["signal_dt"].dt.hour + df_1y["signal_dt"].dt.minute / 60.0
df_1y["is_asian"]   = df_1y["is_weekday_open"] & (time_float >= 0.0) & (time_float < 8.0)
df_1y["in_london"]  = df_1y["is_weekday_open"] & (time_float >= 8.0) & (time_float <= 16.5)
df_1y["in_ny"]      = df_1y["is_weekday_open"] & (time_float >= 13.0) & (time_float <= 21.0)
df_1y["in_ldn_ny_overlap"] = df_1y["is_weekday_open"] & (time_float >= 13.0) & (time_float < 17.0)
df_1y["in_london_plus_overlap"] = df_1y["in_london"] | df_1y["in_ldn_ny_overlap"]
df_1y["in_ldn_ny"]  = df_1y["in_london"] | df_1y["in_ny"]

asian_hi_running = df_1y["High"].where(df_1y["is_asian"]).groupby(df_1y["session_date"]).cummax()
asian_lo_running = df_1y["Low"].where(df_1y["is_asian"]).groupby(df_1y["session_date"]).cummin()
df_1y["asian_high"] = asian_hi_running.groupby(df_1y["session_date"]).ffill()
df_1y["asian_low"]  = asian_lo_running.groupby(df_1y["session_date"]).ffill()

print(f"Timestamp assumptions: source={SOURCE_TIMEZONE}; sessions={SESSION_TIMEZONE}; M5={M5_TIMESTAMP_CONVENTION}; M15={M15_TIMESTAMP_CONVENTION}; H1={H1_TIMESTAMP_CONVENTION}")
_development_rows = df_1y[df_1y["dt"] < FINAL_VALIDATION_START_UTC]
print(f"Development M5 Dataset: {len(_development_rows):,} bars ({_development_rows['dt'].min()} -> {_development_rows['dt'].max()}); prospective holdout bars currently available={(df_1y['dt'] >= FINAL_VALIDATION_START_UTC).sum():,}")
print(f"M15 Regime Filter ({m15_source}, development only): Bullish={(_development_rows['m15_regime']==1).mean()*100:.1f}% | Bearish={(_development_rows['m15_regime']==-1).mean()*100:.1f}% | Neutral={(_development_rows['m15_regime']==0).mean()*100:.1f}%")

# ============================================================================
# 3. CHART 1: M5 CANDLESTICK + SHADED SESSIONS + M15 EMA 50 + ASIAN RANGE
# ============================================================================
PLOT_RECENT_DAYS = 10
_latest_plot_end = df_1y["dt"].max()
cutoff_plot = _latest_plot_end - pd.Timedelta(days=PLOT_RECENT_DAYS)
plot_df = df_1y[df_1y["dt"] >= cutoff_plot].copy()

_plot_df = _plot_thin(plot_df, PLOT_MAX_POINTS).copy()
_plot_x = mdates.date2num(pd.to_datetime(_plot_df["dt"]).dt.to_pydatetime())
_p_start_str = pd.Timestamp(plot_df["dt"].min()).strftime("%Y-%m-%d")
_p_end_str = pd.Timestamp(plot_df["dt"].max()).strftime("%Y-%m-%d")
fig_candles, (_ax_price, _ax_atr) = plt.subplots(2,1,figsize=(14,7),sharex=True,gridspec_kw={"height_ratios":[3,1]},constrained_layout=True)
fig_candles.suptitle(f"XAUUSD M5: latest {PLOT_RECENT_DAYS} days ({_p_start_str} to {_p_end_str}) | Latest Close=${float(plot_df['Close'].iloc[-1]):,.2f}")
_wicks=[ [(_plot_x[i],float(lo)),(_plot_x[i],float(hi))] for i,(lo,hi) in enumerate(zip(_plot_df["Low"],_plot_df["High"])) ]
_ax_price.add_collection(LineCollection(_wicks,colors="#59636e",linewidths=0.55))
_cw=np.median(np.diff(_plot_x))*0.68 if len(_plot_x)>1 else 0.002
for _x,_o,_c in zip(_plot_x,_plot_df["Open"],_plot_df["Close"]):
    _color="#14866d" if _c>=_o else "#d1495b"
    _ax_price.add_patch(Rectangle((_x-_cw/2,min(_o,_c)),_cw,max(abs(float(_c)-float(_o)),0.001),facecolor=_color,edgecolor=_color,linewidth=0.3))
for _col,_label,_color,_style in [("VWAP","VWAP","#e0a800","-"),("EMA_20","EMA20","#00a6c8","-"),("EMA_50","EMA50","#d81b60","-"),("M15_EMA_50","M15 EMA50","#2e8b57","--"),("asian_high","Asian high","#667085",":"),("asian_low","Asian low","#667085",":")]:
    if _col in _plot_df: _ax_price.plot(_plot_x,_plot_df[_col],label=_label,color=_color,linewidth=.8,linestyle=_style)
_ax_price.set_ylabel("Gold price"); _ax_price.grid(alpha=.2); _ax_price.legend(fontsize=7,ncol=3,loc="upper left")
_ax_atr.plot(_plot_x,_plot_df["ATR_14"],color="#7a3e9d",linewidth=.8); _ax_atr.set_ylabel("ATR(14)"); _ax_atr.grid(alpha=.2)
_ax_atr.xaxis_date(); _ax_atr.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
fig_candles.autofmt_xdate(); plt.show(); plt.close(fig_candles)

# ============================================================================
# 4. UPGRADED BACKTEST ENGINE (WITH PRICE-NORMALIZED MIN_NATR_FILTER = 10 BPS)
# ============================================================================
bt = df_1y.copy().sort_values("dt").reset_index(drop=True)
RESEARCH_END_IDX = int(bt["dt"].searchsorted(FINAL_VALIDATION_START_UTC, side="left"))
if RESEARCH_END_IDX < 1000:
    raise ValueError("Development window absent/too short; verify the frozen holdout cutoff and timestamp convention.")
print(f"Frozen prospective holdout starts {FINAL_VALIDATION_START_UTC}; historical simulations stop before it (bar index {RESEARCH_END_IDX:,}).")

bt["spread_usd"] = BROKER_SPREAD_USD_PER_OZ
time_float_bt = bt["signal_dt"].dt.hour + bt["signal_dt"].dt.minute / 60.0
bt["news_1330_window"] = False

ldn_ny_high_so_far = bt["High"].where(bt["in_ldn_ny"]).groupby(bt["session_date"]).cummax()
ldn_ny_low_so_far  = bt["Low"].where(bt["in_ldn_ny"]).groupby(bt["session_date"]).cummin()
bt["swept_asian_low_today"]  = (ldn_ny_low_so_far < bt["asian_low"]).fillna(False)
bt["swept_asian_high_today"] = (ldn_ny_high_so_far > bt["asian_high"]).fillna(False)

bt["asian_bull_ok"] = (
    (bt["Close"] > bt["asian_high"]) |
    (bt["swept_asian_low_today"] & (bt["Close"] > bt["asian_low"]))
)
bt["asian_bear_ok"] = (
    (bt["Close"] < bt["asian_low"]) |
    (bt["swept_asian_high_today"] & (bt["Close"] < bt["asian_high"]))
)

# Dual ATR floor: nominal spread-multiple floor ($2.10) + price-normalized 10 bps floor
# Prevents nominal gold price drift ($1,750 -> $2,750+) from letting low-vol chop pass in 2024+
MIN_ATR_SPREAD_MULT = 7.0
MIN_ATR_FILTER = max(2.00, MIN_ATR_SPREAD_MULT * BROKER_SPREAD_USD_PER_OZ)
MIN_NATR_FILTER = 0.0010  # 10 bps (0.10% of Close)
atr = bt["ATR_14"].replace(0, np.nan)
natr_bar = (bt["ATR_14"] / bt["Close"].replace(0, np.nan))
body = (bt["Close"] - bt["Open"]).abs()
lower_wick = np.minimum(bt["Open"], bt["Close"]) - bt["Low"]
upper_wick = bt["High"] - np.maximum(bt["Open"], bt["Close"])
ema20_slope = bt["EMA_20"].diff(3) / atr
ema50_slope = bt["EMA_50"].diff(3) / atr
vol_ok = (bt["ATR_14"] >= MIN_ATR_FILTER) & (natr_bar >= MIN_NATR_FILTER)

long_regime = (
    (bt["Close"] > bt["VWAP"]) &
    (bt["EMA_20"] > bt["EMA_50"]) &
    (ema20_slope > 0.05) &
    (ema50_slope > 0.03)
)
short_regime = (
    (bt["Close"] < bt["VWAP"]) &
    (bt["EMA_20"] < bt["EMA_50"]) &
    (ema20_slope < -0.05) &
    (ema50_slope < -0.03)
)
long_pullback = (
    (bt["Low"] <= bt["EMA_20"] + 0.12 * atr) &
    (bt["Low"] >= bt["EMA_50"] - 0.25 * atr) &
    (bt["Close"] > bt["EMA_20"]) &
    (bt["Close"] > bt["Open"]) &
    ((body >= 0.25 * atr) | (lower_wick >= 1.2 * body))
)
short_pullback = (
    (bt["High"] >= bt["EMA_20"] - 0.12 * atr) &
    (bt["High"] <= bt["EMA_50"] + 0.25 * atr) &
    (bt["Close"] < bt["EMA_20"]) &
    (bt["Close"] < bt["Open"]) &
    ((body >= 0.25 * atr) | (upper_wick >= 1.2 * body))
)

long_signal_base  = (long_regime & long_pullback & vol_ok).fillna(False).to_numpy()
short_signal_base = (short_regime & short_pullback & vol_ok).fillna(False).to_numpy()

OPENS   = bt["Open"].to_numpy(dtype=float)
HIGHS   = bt["High"].to_numpy(dtype=float)
LOWS    = bt["Low"].to_numpy(dtype=float)
CLOSES  = bt["Close"].to_numpy(dtype=float)
ATRS    = bt["ATR_14"].to_numpy(dtype=float)
SPREADS = np.full(len(bt), BROKER_SPREAD_USD_PER_OZ, dtype=float)
DTS        = bt["dt"].to_numpy()
SIGNAL_DTS = bt["signal_dt"].to_numpy()
ET_DOW     = bt["et_dow"].to_numpy(dtype=int)
ET_MIN     = bt["et_min"].to_numpy(dtype=int)
IS_WEEKEND       = bt["is_weekend"].to_numpy(dtype=bool)
IS_HOLIDAY       = bt["is_holiday"].to_numpy(dtype=bool)
IS_MARKET_LOCKED = bt["is_market_locked"].to_numpy(dtype=bool)
IN_SES  = bt["in_ldn_ny"].to_numpy(dtype=bool)
SESSION_MASKS = {
    "LONDON_NY": IN_SES,
    "LONDON_PLUS_OVERLAP": bt["in_london_plus_overlap"].to_numpy(dtype=bool),
    "DUAL_SESSION_HYBRID": IN_SES,
}
IN_OVERLAP_MASK = SESSION_MASKS["LONDON_PLUS_OVERLAP"]
M15_REG = bt["m15_regime"].to_numpy(dtype=int) if "m15_regime" in bt.columns else np.zeros(len(bt), dtype=int)
H1_REG  = bt["h1_regime"].to_numpy(dtype=int) if "h1_regime" in bt.columns else np.zeros(len(bt), dtype=int)
SIG_HOURS_UTC = bt["signal_dt"].dt.hour.to_numpy(dtype=int)
M15_SWEEP_L = ((bt["m15_sweep_sig"] == 1) & vol_ok).fillna(False).to_numpy(dtype=bool)
M15_SWEEP_S = ((bt["m15_sweep_sig"] == -1) & vol_ok).fillna(False).to_numpy(dtype=bool)
M15_SQUEEZE_L = ((bt["m15_squeeze_sig"] == 1) & vol_ok).fillna(False).to_numpy(dtype=bool)
M15_SQUEEZE_S = ((bt["m15_squeeze_sig"] == -1) & vol_ok).fillna(False).to_numpy(dtype=bool)

# Strictly Causal London (08:00-08:15 UTC) & NY (13:30-13:45 UTC) 15-Minute Opening Range Breakout (ORB)
_orb_min = (bt["dt"].dt.hour * 60 + bt["dt"].dt.minute).to_numpy(dtype=int)
_ldn_or_mask = (_orb_min >= 8 * 60) & (_orb_min < 8 * 60 + 15)
_ny_or_mask  = (_orb_min >= 13 * 60 + 30) & (_orb_min < 13 * 60 + 45)
_ldn_or_hi = bt["High"].where(_ldn_or_mask).groupby(bt["date_only"]).cummax().groupby(bt["date_only"]).ffill()
_ldn_or_lo = bt["Low"].where(_ldn_or_mask).groupby(bt["date_only"]).cummin().groupby(bt["date_only"]).ffill()
_ny_or_hi  = bt["High"].where(_ny_or_mask).groupby(bt["date_only"]).cummax().groupby(bt["date_only"]).ffill()
_ny_or_lo  = bt["Low"].where(_ny_or_mask).groupby(bt["date_only"]).cummin().groupby(bt["date_only"]).ffill()
_in_ldn_orb = (_orb_min >= 8 * 60 + 15) & (_orb_min <= 10 * 60 + 30)
_in_ny_orb  = (_orb_min >= 13 * 60 + 45) & (_orb_min <= 16 * 60)
_orb_hi_cur = pd.Series(np.where(_in_ny_orb, _ny_or_hi, np.where(_in_ldn_orb, _ldn_or_hi, np.nan)), index=bt.index)
_orb_lo_cur = pd.Series(np.where(_in_ny_orb, _ny_or_lo, np.where(_in_ldn_orb, _ldn_or_lo, np.nan)), index=bt.index)
_orb_win_id = np.where(_in_ny_orb, 2, np.where(_in_ldn_orb, 1, 0))
_orb_raw_l = ((_orb_win_id > 0) & (bt["Close"] > _orb_hi_cur) & (bt["Close"].shift(1) <= _orb_hi_cur) & (bt["Close"] > bt["VWAP"]) & (bt["Close"] > bt["Open"]) & (M15_REG == 1) & vol_ok).fillna(False)
_orb_raw_s = ((_orb_win_id > 0) & (bt["Close"] < _orb_lo_cur) & (bt["Close"].shift(1) >= _orb_lo_cur) & (bt["Close"] < bt["VWAP"]) & (bt["Close"] < bt["Open"]) & (M15_REG == -1) & vol_ok).fillna(False)
# Cap at 1 ORB signal per session window (London / NY) per day
_orb_key = bt["date_only"].astype(str) + "_" + pd.Series(_orb_win_id, index=bt.index).astype(str)
_orb_any = (_orb_raw_l | _orb_raw_s).astype(int)
_orb_first = (_orb_any.groupby(_orb_key).cumsum() == 1) & (_orb_any == 1)
ORB_L = (_orb_raw_l & _orb_first).to_numpy(dtype=bool)
ORB_S = (_orb_raw_s & _orb_first).to_numpy(dtype=bool)
ASIAN_L = bt["asian_bull_ok"].fillna(False).to_numpy(dtype=bool)
ASIAN_S = bt["asian_bear_ok"].fillna(False).to_numpy(dtype=bool)

_ATR_REL = (bt["ATR_14"] / bt["Close"].replace(0, np.nan))
_VOL_REF = _ATR_REL.rolling(20 * 288, min_periods=20 * 36).median().shift(1)
ATR_REL_VOL_OK = (_ATR_REL > _VOL_REF).fillna(False).to_numpy(dtype=bool)
_DM_UP = bt["High"].diff()
_DM_DOWN = -bt["Low"].diff()
_PLUS_DM = pd.Series(np.where((_DM_UP > _DM_DOWN) & (_DM_UP > 0), _DM_UP, 0.0), index=bt.index)
_MINUS_DM = pd.Series(np.where((_DM_DOWN > _DM_UP) & (_DM_DOWN > 0), _DM_DOWN, 0.0), index=bt.index)
_DM_ATR = bt["ATR_14"].replace(0, np.nan)
_PLUS_DI = 100.0 * _PLUS_DM.rolling(14, min_periods=14).mean() / _DM_ATR
_MINUS_DI = 100.0 * _MINUS_DM.rolling(14, min_periods=14).mean() / _DM_ATR
_DX = 100.0 * (_PLUS_DI - _MINUS_DI).abs() / (_PLUS_DI + _MINUS_DI).replace(0, np.nan)
_ADX = _DX.rolling(14, min_periods=14).mean()
ADX_LONG_OK = ((_ADX >= 20.0) & (_PLUS_DI > _MINUS_DI)).fillna(False).to_numpy(dtype=bool)
ADX_SHORT_OK = ((_ADX >= 20.0) & (_MINUS_DI > _PLUS_DI)).fillna(False).to_numpy(dtype=bool)
_DONCHIAN_HI = bt["High"].rolling(20, min_periods=20).max().shift(1)
_DONCHIAN_LO = bt["Low"].rolling(20, min_periods=20).min().shift(1)
_DONCHIAN_POS = (bt["Close"] - _DONCHIAN_LO) / (_DONCHIAN_HI - _DONCHIAN_LO).replace(0, np.nan)
DONCHIAN_LONG_OK = (_DONCHIAN_POS >= 0.5).fillna(False).to_numpy(dtype=bool)
DONCHIAN_SHORT_OK = (_DONCHIAN_POS <= 0.5).fillna(False).to_numpy(dtype=bool)
ATR_REL_VOL_ADX_LONG_OK = ATR_REL_VOL_OK & ADX_LONG_OK
ATR_REL_VOL_ADX_SHORT_OK = ATR_REL_VOL_OK & ADX_SHORT_OK
INDICATOR_FILTERS = {
    "BASELINE": (None, None),
    "ATR_REL_VOL": (ATR_REL_VOL_OK, ATR_REL_VOL_OK),
    "ADX_DMI": (ADX_LONG_OK, ADX_SHORT_OK),
    "ATR_REL_VOL_ADX": (ATR_REL_VOL_ADX_LONG_OK, ATR_REL_VOL_ADX_SHORT_OK),
    "DONCHIAN_POSITION": (DONCHIAN_LONG_OK, DONCHIAN_SHORT_OK),
}
PRIMARY_INDICATOR_MODE = "ATR_REL_VOL_ADX"


def _run_fast_backtest(
    session_filtered=True,
    session_mode="LONDON_NY",
    use_m15_filter=True,
    use_asian_filter=True,
    use_triple_barrier=True,
    sl_atr_mult=1.5,
    tp_atr_mult=2.5,
    late_ny_tp_atr_mult=None,
    max_hold_bars=12,
    be_trigger_r=1.0,
    be_lock_r=0.15,
    trail_atr_mult=None,
    cooldown_bars=3,
    simulation_end_idx=None,
    indicator_mode="BASELINE",
    event_post_pause_minutes=None,
    event_pre_pause_minutes=15,
    flatten_before_events=False,
    event_flatten_lead_minutes=5,
    fixed_lot_size=None,
    risk_per_trade_pct=None,
    dd_throttle_pct=15.0,
    dd_throttle_factor=0.5,
    max_lots=5.0,
    use_m15_sweep_complement=False,
    m15_sweep_only=False,
    use_h1_filter=False,
    exclude_hours_utc=None,
    adaptive_low_atr_tp_mult=None,
    adaptive_atr_threshold=3.50,
    use_orb_complement=False,
    orb_only=False,
    use_squeeze_complement=False,
    squeeze_only=False,
):
    l_sig = long_signal_base.copy()
    s_sig = short_signal_base.copy()
    if indicator_mode not in INDICATOR_FILTERS:
        raise ValueError(f"Unknown indicator_mode={indicator_mode!r}")
    _ind_l, _ind_s = INDICATOR_FILTERS[indicator_mode]
    if _ind_l is not None:
        l_sig &= _ind_l; s_sig &= _ind_s
    if session_filtered:
        if session_mode not in SESSION_MASKS:
            raise ValueError(f"Unknown session_mode={session_mode!r}; choose from {tuple(SESSION_MASKS)}")
        _session_mask = SESSION_MASKS[session_mode]
        l_sig &= _session_mask; s_sig &= _session_mask
    if use_m15_filter:
        l_sig &= (M15_REG == 1); s_sig &= (M15_REG == -1)
    if use_h1_filter:
        l_sig &= (H1_REG == 1); s_sig &= (H1_REG == -1)
    if use_asian_filter:
        l_sig &= ASIAN_L; s_sig &= ASIAN_S

    sig = np.where(l_sig, 1, np.where(s_sig, -1, 0))
    if m15_sweep_only or use_m15_sweep_complement:
        _sw_l = M15_SWEEP_L.copy()
        _sw_s = M15_SWEEP_S.copy()
        if session_filtered:
            _sw_l &= _session_mask; _sw_s &= _session_mask
        _sw_sig = np.where(_sw_l, 1, np.where(_sw_s, -1, 0))
        sig = _sw_sig if m15_sweep_only else np.where(sig != 0, sig, _sw_sig)
    if orb_only or use_orb_complement:
        _ol = ORB_L.copy(); _os = ORB_S.copy()
        if use_h1_filter:
            _ol &= (H1_REG == 1); _os &= (H1_REG == -1)
        _osig = np.where(_ol, 1, np.where(_os, -1, 0))
        sig = _osig if orb_only else np.where(sig != 0, sig, _osig)
    if squeeze_only or use_squeeze_complement:
        _ql = M15_SQUEEZE_L.copy(); _qs = M15_SQUEEZE_S.copy()
        if session_filtered:
            _ql &= _session_mask; _qs &= _session_mask
        if use_h1_filter:
            _ql &= (H1_REG == 1); _qs &= (H1_REG == -1)
        _qsig = np.where(_ql, 1, np.where(_qs, -1, 0))
        sig = _qsig if squeeze_only else np.where(sig != 0, sig, _qsig)
    if exclude_hours_utc is not None:
        sig[np.isin(SIG_HOURS_UTC, list(exclude_hours_utc))] = 0
    sig[IS_MARKET_LOCKED] = 0
    sig[(ET_MIN >= DAILY_CLOSE_BLOCK_ET_MIN) & (ET_MIN < 18 * 60)] = 0
    if event_post_pause_minutes is not None:
        if "EVENT_TIMES_UTC" not in globals(): raise RuntimeError("Run Cell 2 first to load EVENT_TIMES_UTC before requesting a Cell 1 news pause.")
        _st=pd.to_datetime(SIGNAL_DTS,utc=True).tz_localize(None).to_numpy(dtype="datetime64[ns]")
        _pos=np.searchsorted(EVENT_TIMES_UTC,_st,side="left"); _pr=np.maximum(_pos-1,0); _nx=np.minimum(_pos,len(EVENT_TIMES_UTC)-1)
        _dp=np.abs((_st-EVENT_TIMES_UTC[_pr]).astype("timedelta64[s]").astype(np.int64)); _dn=np.abs((EVENT_TIMES_UTC[_nx]-_st).astype("timedelta64[s]").astype(np.int64))
        sig[((_st>=EVENT_TIMES_UTC[0])&(_dp<=int(event_pre_pause_minutes)*60))|((_st<=EVENT_TIMES_UTC[-1])&(_dn<=int(event_post_pause_minutes)*60))]=0
    n_bars = len(sig)
    simulation_end_idx = RESEARCH_END_IDX if simulation_end_idx is None else min(n_bars, int(simulation_end_idx))
    if simulation_end_idx <= 0:
        raise ValueError("simulation_end_idx must be positive")
    candidate_indices = np.flatnonzero((sig != 0) & (np.arange(n_bars) < simulation_end_idx))
    records = []
    next_free_idx = 0
    censored_tail_signals = 0
    account_balance = INITIAL_ACCOUNT_BALANCE_USD
    run_peak_equity = INITIAL_ACCOUNT_BALANCE_USD
    leverage_tier = None

    for idx in candidate_indices:
        if idx < next_free_idx:
            continue
        entry_idx = idx + 1
        if IS_MARKET_LOCKED[entry_idx] or (DAILY_CLOSE_BLOCK_ET_MIN <= ET_MIN[entry_idx] < 18 * 60):
            continue
        if entry_idx + max_hold_bars >= simulation_end_idx:
            censored_tail_signals += 1
            continue
        direction = int(sig[idx])
        entry_price = OPENS[entry_idx]
        atr_val = ATRS[idx]
        spread_cost = BROKER_SPREAD_USD_PER_OZ
        if np.isnan(entry_price) or np.isnan(atr_val) or atr_val <= 0 or account_balance <= 0:
            continue

        sl_dist = float(sl_atr_mult) * atr_val
        if account_balance > run_peak_equity:
            run_peak_equity = account_balance
        if risk_per_trade_pct is not None:
            _dd_now = (100.0 * (run_peak_equity - account_balance) / run_peak_equity) if run_peak_equity > 0 else 0.0
            _eff_risk_pct = float(risk_per_trade_pct) * (float(dd_throttle_factor) if (dd_throttle_pct is not None and _dd_now >= float(dd_throttle_pct)) else 1.0)
            _unit_risk = (sl_dist + spread_cost) * BROKER_CONTRACT_SIZE_OZ_PER_LOT
            _raw_lots = (account_balance * (_eff_risk_pct / 100.0)) / _unit_risk if _unit_risk > 0 else FIXED_LOT_SIZE
            lots = max(BROKER_MIN_LOT, min(float(max_lots), BROKER_MAX_LOT, float(np.floor(_raw_lots / BROKER_LOT_STEP) * BROKER_LOT_STEP)))
            lots = round(lots, 2)
            qty_oz = lots * BROKER_CONTRACT_SIZE_OZ_PER_LOT
        else:
            lots = round(float(fixed_lot_size), 2) if fixed_lot_size is not None else FIXED_LOT_SIZE
            qty_oz = lots * BROKER_CONTRACT_SIZE_OZ_PER_LOT
        effective_leverage, leverage_tier = _valetax_effective_leverage(
            account_balance, DTS[entry_idx], leverage_tier
        )
        if effective_leverage <= 0:
            continue
        margin_used = entry_price * qty_oz / effective_leverage
        curr_sl = (entry_price - sl_dist) if direction == 1 else (entry_price + sl_dist)
        be_active = False
        tsl_active = False
        best_fav_px = entry_price
        margin_call_observed = False
        max_adverse_move_usd = 0.0
        exit_idx = entry_idx + max_hold_bars - 1
        exit_price = CLOSES[exit_idx]
        exit_reason = "TIME"

        _eff_tp_mult = (float(late_ny_tp_atr_mult) if (late_ny_tp_atr_mult is not None and not IN_OVERLAP_MASK[idx]) else float(tp_atr_mult))
        if adaptive_low_atr_tp_mult is not None and atr_val < float(adaptive_atr_threshold):
            _eff_tp_mult = min(_eff_tp_mult, float(adaptive_low_atr_tp_mult))
        if use_triple_barrier:
            tp_dist = _eff_tp_mult * atr_val
            tp_price = (entry_price + tp_dist) if direction == 1 else (entry_price - tp_dist)
            be_trigger_dist = min(float(be_trigger_r)*sl_dist,0.80*tp_dist) if be_trigger_r is not None else None
        else:
            tp_price = None
            be_trigger_dist = float(be_trigger_r)*sl_dist if be_trigger_r is not None else None
            curr_sl = None

        for step in range(max_hold_bars):
            bar = entry_idx + step
            bar_high, bar_low = HIGHS[bar], LOWS[bar]
            if IS_HOLIDAY[bar]:
                exit_idx, exit_price, exit_reason = bar, OPENS[bar], "HOLIDAY_FLAT"
                break
            if (ET_DOW[bar] in (5, 6)) or (ET_DOW[bar] == 4 and ET_MIN[bar] >= WEEKEND_FLATTEN_ET_MIN):
                exit_idx, exit_price, exit_reason = bar, OPENS[bar], "WEEKEND_FLAT"
                break
            if DAILY_CLOSE_FLATTEN_ET_MIN <= ET_MIN[bar] < 18 * 60:
                exit_idx, exit_price, exit_reason = bar, OPENS[bar], "DAILY_CLOSE_FLAT"
                break
            if flatten_before_events and "EVENT_TIMES_UTC" in globals() and len(EVENT_TIMES_UTC):
                _bt=np.datetime64(pd.Timestamp(DTS[bar]).to_datetime64(),"ns"); _ei=np.searchsorted(EVENT_TIMES_UTC,_bt,side="left")
                if _ei<len(EVENT_TIMES_UTC):
                    _mins=(EVENT_TIMES_UTC[_ei]-_bt).astype("timedelta64[s]").astype(int)/60.0
                    if 0<_mins<=float(event_flatten_lead_minutes): exit_idx,exit_price,exit_reason=bar,OPENS[bar],"NEWS_FLAT"; break
            if direction == 1:
                hit_sl = curr_sl is not None and bar_low <= curr_sl
                hit_tp = use_triple_barrier and bar_high >= tp_price
            else:
                hit_sl = curr_sl is not None and bar_high >= curr_sl
                hit_tp = use_triple_barrier and bar_low <= tp_price

            if hit_sl and hit_tp:
                exit_idx, exit_price = bar, curr_sl
                exit_reason = "TSL" if tsl_active else ("BE" if be_active else "SL")
                break
            if hit_sl:
                exit_idx, exit_price = bar, curr_sl
                exit_reason = "TSL" if tsl_active else ("BE" if be_active else "SL")
                break
            if hit_tp:
                exit_idx, exit_price, exit_reason = bar, tp_price, "TP"
                break

            adverse_px = bar_low if direction == 1 else bar_high
            adverse_pnl_usd = qty_oz * (direction * (adverse_px - entry_price) - spread_cost)
            if -adverse_pnl_usd > max_adverse_move_usd:
                max_adverse_move_usd = -adverse_pnl_usd
            adverse_equity = account_balance + adverse_pnl_usd
            adverse_margin = max(adverse_px * qty_oz / effective_leverage, 1e-12)
            margin_level_pct = adverse_equity / adverse_margin * 100.0
            if margin_level_pct <= BROKER_MARGIN_CALL_LEVEL_PCT:
                margin_call_observed = True
            if margin_level_pct <= BROKER_STOP_OUT_LEVEL_PCT:
                exit_idx, exit_price, exit_reason = bar, adverse_px, "MARGIN_STOP_OUT"
                break

            if direction==1: best_fav_px=max(best_fav_px,bar_high); favorable=best_fav_px-entry_price
            else: best_fav_px=min(best_fav_px,bar_low); favorable=entry_price-best_fav_px
            if be_trigger_dist is not None and not be_active and favorable>=be_trigger_dist:
                _be_px=entry_price+float(be_lock_r)*sl_dist if direction==1 else entry_price-float(be_lock_r)*sl_dist
                curr_sl=_be_px if curr_sl is None else (max(curr_sl,_be_px) if direction==1 else min(curr_sl,_be_px)); be_active=True
            if trail_atr_mult is not None and be_active and favorable>=sl_dist:
                _td=float(trail_atr_mult)*atr_val; _cand=best_fav_px-_td if direction==1 else best_fav_px+_td
                if curr_sl is None or (direction==1 and _cand>curr_sl) or (direction==-1 and _cand<curr_sl): curr_sl=_cand; tsl_active=True

        if not use_triple_barrier and exit_reason == "TIME" and exit_idx == entry_idx + max_hold_bars - 1:
            exit_idx = entry_idx + max_hold_bars
            exit_price = OPENS[exit_idx]
        gross_pnl = direction * (exit_price - entry_price) * qty_oz
        commission_cost = (BROKER_COMMISSION_USD_PER_LOT * lots)
        slippage_cost = ((BROKER_ENTRY_SLIPPAGE_POINTS + BROKER_EXIT_SLIPPAGE_POINTS) * BROKER_TICK_SIZE * qty_oz)
        net_pnl = gross_pnl - spread_cost * qty_oz - commission_cost - slippage_cost
        raw_account_pnl = net_pnl
        balance_before = account_balance
        account_net_pnl = max(-balance_before, raw_account_pnl)
        if raw_account_pnl < -balance_before:
            exit_reason = "INSOLVENCY_STOP"
        account_balance = max(0.0, balance_before + account_net_pnl)
        bars_held = int(exit_idx - entry_idx + 1)
        next_free_idx = exit_idx + cooldown_bars
        trade_dir_str = "LONG" if direction == 1 else "SHORT"
        trade_loss_pct_acct = (max(0.0, -account_net_pnl) / balance_before * 100.0) if balance_before > 0 else 0.0
        intratrade_dd_usd = min(balance_before, max(0.0, max_adverse_move_usd, -account_net_pnl))
        intratrade_dd_pct_acct = (intratrade_dd_usd / balance_before * 100.0) if balance_before > 0 else 0.0
        records.append({
            "trade_direction": trade_dir_str, "side": trade_dir_str, "dir": direction,
            "signal_idx": idx, "entry_idx": entry_idx, "exit_idx": exit_idx,
            "signal_dt": SIGNAL_DTS[idx], "dt": DTS[entry_idx], "exit_dt": DTS[exit_idx],
            "entry_price": entry_price, "signal_close": CLOSES[idx],
            "exit_price": exit_price, "atr_at_signal": atr_val,
            "initial_stop_distance": sl_dist,
            "initial_stop_price": ((entry_price - sl_dist) if direction == 1 else (entry_price + sl_dist)) if use_triple_barrier else np.nan,
            "target_price": ((entry_price + _eff_tp_mult * atr_val) if direction == 1 else (entry_price - _eff_tp_mult * atr_val)) if use_triple_barrier else np.nan,
            "be_trigger_r": be_trigger_r, "be_lock_r": be_lock_r, "trail_atr_mult": trail_atr_mult,
            "be_activated": bool(be_active), "tsl_activated": bool(tsl_active),
            "stop_price_at_exit": exit_price if exit_reason in {"BE", "TSL", "SL", "MARGIN_STOP_OUT", "INSOLVENCY_STOP"} else np.nan,
            "bars_held": bars_held, "exit_reason": exit_reason,
            "spread_usd": spread_cost, "commission_usd": commission_cost,
            "slippage_usd": slippage_cost, "gross_pnl": gross_pnl, "net_pnl": net_pnl,
            "lots": lots, "qty_oz": qty_oz, "margin_used_usd": margin_used,
            "effective_leverage": effective_leverage, "leverage_tier": leverage_tier,
            "margin_call_observed": margin_call_observed,
            "account_balance_before": balance_before, "account_net_pnl": account_net_pnl,
            "account_balance_after": account_balance,
            "trade_loss_pct_of_account": round(trade_loss_pct_acct, 4),
            "intratrade_max_dd_usd": round(intratrade_dd_usd, 4),
            "intratrade_max_dd_pct": round(intratrade_dd_pct_acct, 4),
        })

    trades = pd.DataFrame(records)
    if trades.empty:
        trades.attrs["censored_tail_signals"] = censored_tail_signals
        trades.attrs["equity_curve"] = pd.DataFrame()
        return trades

    trades["cum_pnl"] = trades["net_pnl"].cumsum()
    equity_values = np.full(n_bars, INITIAL_ACCOUNT_BALANCE_USD, dtype=float)
    realized_balance = INITIAL_ACCOUNT_BALANCE_USD
    previous_exit = -1
    for tr in trades.itertuples(index=False):
        entry_bar, exit_bar = int(tr.entry_idx), int(tr.exit_idx)
        equity_values[previous_exit + 1:entry_bar] = realized_balance
        for bar in range(entry_bar, exit_bar):
            floating = tr.dir * (CLOSES[bar] - tr.entry_price) * tr.qty_oz - tr.spread_usd * tr.qty_oz
            equity_values[bar] = max(0.0, tr.account_balance_before + floating)
        equity_values[exit_bar] = max(0.0, tr.account_balance_after)
        realized_balance = max(0.0, tr.account_balance_after)
        previous_exit = exit_bar
    equity_values[previous_exit + 1:] = realized_balance
    equity_curve = pd.DataFrame({"bar_idx": np.arange(n_bars), "dt": DTS, "equity_usd": equity_values})
    equity_curve["peak_equity_usd"] = equity_curve["equity_usd"].cummax()
    equity_curve["drawdown_usd"] = equity_curve["peak_equity_usd"] - equity_curve["equity_usd"]
    equity_curve["drawdown_pct"] = np.where(
        equity_curve["peak_equity_usd"] > 0,
        equity_curve["drawdown_usd"] / equity_curve["peak_equity_usd"] * 100.0,
        np.nan,
    )
    trades["equity_at_exit"] = trades["exit_idx"].map(dict(zip(equity_curve["bar_idx"], equity_curve["equity_usd"])))
    trades["peak_equity_at_exit"] = trades["exit_idx"].map(dict(zip(equity_curve["bar_idx"], equity_curve["peak_equity_usd"])))
    trades["drawdown_usd_at_exit"] = trades["peak_equity_at_exit"] - trades["equity_at_exit"]
    trades["drawdown_pct_at_exit"] = np.where(
        trades["peak_equity_at_exit"] > 0,
        trades["drawdown_usd_at_exit"] / trades["peak_equity_at_exit"] * 100.0,
        np.nan,
    )
    trades["dd"] = trades["drawdown_usd_at_exit"]
    trades.attrs["censored_tail_signals"] = censored_tail_signals
    trades.attrs["equity_curve"] = equity_curve
    return trades

def _summarize(tdf, label):
    if tdf.empty:
        return {
            "Strategy": label, "Trades": 0, "Win Rate (%)": 0.0, "Profit Factor": 0.0,
            "Exp. Value ($/oz)": 0.0, "Total Net PnL ($/oz)": 0.0, "%Net PnL": 0.0,
            "Max DD ($/oz)": 0.0, "%Max DD": 0.0, "Net PnL (USD)": 0.0,
            "Max DD (USD)": 0.0, "Censored Tail Signals": tdf.attrs.get("censored_tail_signals", 0),
            "Margin Calls": 0, "Margin Stop-Outs": 0, "Insolvency Stops": 0,
            "Long Trades": 0, "Short Trades": 0,
            "Worst Trade Loss (% Acct)": 0.0, "Worst Trade Intra-DD (% Acct)": 0.0,
            "Sharpe (trade-level, nonannualized)": 0.0, "Ann. Sharpe": 0.0, "TSL Exits (%)": 0.0, "Exit Mix (TP/BE/SL/Time %)": "-"
        }
    _acct = tdf["account_net_pnl"] if "account_net_pnl" in tdf.columns else tdf["net_pnl"]
    wins   = _acct[_acct > 0]
    losses = _acct[_acct <= 0]
    pf     = wins.sum() / abs(losses.sum()) if len(losses) and losses.sum() != 0 else np.inf
    sharpe = (_acct.mean() / _acct.std()) * np.sqrt(len(_acct)) if _acct.std() > 0 else 0.0
    if "dt" in tdf.columns and len(tdf) >= 2:
        _dts_s = pd.to_datetime(tdf["dt"], utc=True, errors="coerce").dropna()
        _span_yrs = max((_dts_s.max() - _dts_s.min()).total_seconds() / (365.25 * 86400.0), 0.25) if len(_dts_s) >= 2 else 1.0
    else:
        _span_yrs = 1.0
    ann_sharpe = (_acct.mean() / _acct.std()) * np.sqrt(len(_acct) / _span_yrs) if _acct.std() > 0 else 0.0

    tp_pct = (tdf["exit_reason"] == "TP").mean() * 100
    be_pct = (tdf["exit_reason"] == "BE").mean() * 100
    sl_pct = (tdf["exit_reason"] == "SL").mean() * 100
    tm_pct = (tdf["exit_reason"] == "TIME").mean() * 100
    tsl_pct = (tdf["exit_reason"] == "TSL").mean() * 100

    net_pnl_sum = tdf["net_pnl"].sum()
    per_oz_dd = tdf["cum_pnl"] - tdf["cum_pnl"].cummax().clip(lower=0)
    max_dd = float(-per_oz_dd.min())

    curve = tdf.attrs.get("equity_curve", pd.DataFrame())
    if len(curve):
        net_account_pnl = float(curve["equity_usd"].iloc[-1] - INITIAL_ACCOUNT_BALANCE_USD)
        account_return_pct = 100.0 * net_account_pnl / INITIAL_ACCOUNT_BALANCE_USD
        max_dd_account = float(curve["drawdown_usd"].max())
        max_dd_pct = float(curve["drawdown_pct"].max())
    else:
        net_account_pnl = 0.0
        account_return_pct = 0.0
        max_dd_account = 0.0
        max_dd_pct = 0.0
    return {
        "Strategy": label,
        "Trades": len(tdf),
        "Win Rate (%)": round((tdf["net_pnl"] > 0).mean() * 100, 2),
        "Profit Factor": round(pf, 2),
        "Exp. Value ($/oz)": round(tdf["net_pnl"].mean(), 3),
        "Total Net PnL ($/oz)": round(net_pnl_sum, 2),
        "%Net PnL": round(account_return_pct, 2),
        "Max DD ($/oz)": round(max_dd, 2),
        "%Max DD": round(max_dd_pct, 2),
        "Net PnL (USD)": round(net_account_pnl, 2),
        "Max DD (USD)": round(max_dd_account, 2),
        "Censored Tail Signals": int(tdf.attrs.get("censored_tail_signals", 0)),
        "Margin Calls": int(tdf["margin_call_observed"].sum()),
        "Margin Stop-Outs": int((tdf["exit_reason"] == "MARGIN_STOP_OUT").sum()),
        "Insolvency Stops": int((tdf["exit_reason"] == "INSOLVENCY_STOP").sum()),
        "Long Trades": int((tdf["side"] == "LONG").sum()) if "side" in tdf.columns else 0,
        "Short Trades": int((tdf["side"] == "SHORT").sum()) if "side" in tdf.columns else 0,
        "Worst Trade Loss (% Acct)": round(float(tdf["trade_loss_pct_of_account"].max()), 2) if "trade_loss_pct_of_account" in tdf.columns else 0.0,
        "Worst Trade Intra-DD (% Acct)": round(float(tdf["intratrade_max_dd_pct"].max()), 2) if "intratrade_max_dd_pct" in tdf.columns else 0.0,
        "Sharpe (trade-level, nonannualized)": round(sharpe, 2),
        "Ann. Sharpe": round(float(ann_sharpe), 2),
        "TSL Exits (%)": round(tsl_pct, 2),
        "Exit Mix (TP/BE/SL/Time %)": f"{tp_pct:.0f}/{be_pct:.0f}/{sl_pct:.0f}/{tm_pct:.0f}"
    }

# ============================================================================
# 5. RUN PAIRED BREAK-EVEN ABLATIONS + FAST 2D GRID SWEEP
# ============================================================================
SL_GRID = [1.0, 1.25, 1.5, 1.75, 2.0]
TP_GRID = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
MAX_HOLD = 12

grid_rows = []
TRADE_LOG_PARTS = []
def _collect_trade_run(trades, run_label, run_type, sl_atr=None, tp_atr=None, be_trigger=None, be_lock=None):
    if trades is None or trades.empty:
        return
    logged = trades.copy()
    logged.attrs = {}
    logged.insert(0, "run_label", run_label)
    logged.insert(1, "run_type", run_type)
    logged["run_sl_atr"] = sl_atr
    logged["run_tp_atr"] = tp_atr
    logged["run_be_trigger_r"] = be_trigger
    logged["run_be_lock_r"] = be_lock
    TRADE_LOG_PARTS.append(logged)

best_trades = pd.DataFrame()
best_score = -np.inf
best_pair = (1.5, 2.5)

for sl_m in SL_GRID:
    for tp_m in TP_GRID:
        t_df = _run_fast_backtest(
            session_filtered=True, use_m15_filter=True, use_asian_filter=True,
            use_triple_barrier=True, sl_atr_mult=sl_m, tp_atr_mult=tp_m,
            max_hold_bars=MAX_HOLD, be_trigger_r=1.0, be_lock_r=0.15
        )
        _collect_trade_run(t_df, f"GRID_SL{sl_m:.2f}_TP{tp_m:.2f}_BE_ON", "GRID_SEARCH", sl_m, tp_m, 1.0, 0.15)
        stats = _summarize(t_df, f"SL={sl_m}x | TP={tp_m}x")
        stats["SL_ATR"] = sl_m
        stats["TP_ATR"] = tp_m
        stats["RR_Ratio"] = round(tp_m / sl_m, 2)
        grid_rows.append(stats)

        if stats["Trades"] >= 40 and stats["Profit Factor"] > 1.0:
            score = stats["Sharpe (trade-level, nonannualized)"] + 2.0 * np.log(max(stats["Profit Factor"], 1e-6))
            if score > best_score:
                best_score = score
                best_pair = (sl_m, tp_m)
                best_trades = t_df.copy()

grid_df = pd.DataFrame(grid_rows)

_IND_ABLATION_ROWS = []
_IND_ABLATION_LOGS = []
for _ind_mode in ("BASELINE", "ATR_REL_VOL", "ADX_DMI", "ATR_REL_VOL_ADX", "DONCHIAN_POSITION"):
    for _ind_be_name, _ind_be in (("BE_OFF", None), ("BE_ON", 1.0)):
        _ind_trades = _run_fast_backtest(session_filtered=True, session_mode="LONDON_NY",
            use_m15_filter=True, use_asian_filter=True, use_triple_barrier=True,
            sl_atr_mult=2.0, tp_atr_mult=4.0, max_hold_bars=MAX_HOLD,
            be_trigger_r=_ind_be, be_lock_r=0.15, indicator_mode=_ind_mode)
        _ind_label = f"IND_{_ind_mode}_SL2.0_TP4.0_{_ind_be_name}"
        _ind_row = _summarize(_ind_trades, _ind_label)
        _ind_row.update({"Indicator group": _ind_mode, "BE": _ind_be_name,
                         "SL_ATR": 2.0, "TP_ATR": 4.0, "Exploratory full sample": True})
        _IND_ABLATION_ROWS.append(_ind_row)
        if not _ind_trades.empty:
            _ind_log = _ind_trades.copy(); _ind_log.attrs = {}
            _ind_log.insert(0, "run_label", _ind_label); _ind_log.insert(1, "run_type", "INDICATOR_ABLATION")
            _ind_log["indicator_group"] = _ind_mode; _ind_log["be_mode"] = _ind_be_name
            _IND_ABLATION_LOGS.append(_ind_log)
_IND_ABLATION_RESULTS = pd.DataFrame(_IND_ABLATION_ROWS)
print("\n=== SEPARATE SINGLE-GROUP INDICATOR ABLATIONS (EXPLORATORY FULL SAMPLE) ===")
print(_IND_ABLATION_RESULTS[["Strategy", "Indicator group", "BE", "Trades", "Net PnL (USD)",
      "%Net PnL", "Max DD (USD)", "%Max DD", "Profit Factor", "Ann. Sharpe", "Sharpe (trade-level, nonannualized)"]].to_string(index=False))
_IND_ABLATION_RESULTS.to_csv(REPORT_DIR / "M5_INDICATOR_ABLATIONS.csv", index=False)
(pd.concat(_IND_ABLATION_LOGS, ignore_index=True, sort=False) if _IND_ABLATION_LOGS else pd.DataFrame()).to_csv(
    REPORT_DIR / "M5_INDICATOR_ABLATION_TRADE_LOG.csv", index=False)

best_sl, best_tp = best_pair

t1_raw = _run_fast_backtest(session_filtered=False, use_m15_filter=False, use_asian_filter=False, use_triple_barrier=False, max_hold_bars=6, be_trigger_r=None)
t1_raw_be = _run_fast_backtest(session_filtered=False, use_m15_filter=False, use_asian_filter=False, use_triple_barrier=False, max_hold_bars=6, be_trigger_r=1.0)
t2_ses = _run_fast_backtest(session_filtered=True, use_m15_filter=False, use_asian_filter=False, use_triple_barrier=False, max_hold_bars=6, be_trigger_r=None)
t2_ses_be = _run_fast_backtest(session_filtered=True, use_m15_filter=False, use_asian_filter=False, use_triple_barrier=False, max_hold_bars=6, be_trigger_r=1.0)
t2_london_overlap = _run_fast_backtest(session_filtered=True, session_mode="LONDON_PLUS_OVERLAP", use_m15_filter=False, use_asian_filter=False, use_triple_barrier=False, max_hold_bars=6, be_trigger_r=None)
t2_london_overlap_be = _run_fast_backtest(session_filtered=True, session_mode="LONDON_PLUS_OVERLAP", use_m15_filter=False, use_asian_filter=False, use_triple_barrier=False, max_hold_bars=6, be_trigger_r=1.0)
t3_m15 = _run_fast_backtest(session_filtered=True, use_m15_filter=True, use_asian_filter=False, use_triple_barrier=True, sl_atr_mult=1.5, tp_atr_mult=2.5, max_hold_bars=MAX_HOLD, be_trigger_r=None)
t3_m15_be = _run_fast_backtest(session_filtered=True, use_m15_filter=True, use_asian_filter=False, use_triple_barrier=True, sl_atr_mult=1.5, tp_atr_mult=2.5, max_hold_bars=MAX_HOLD, be_trigger_r=1.0)
t4_asian = _run_fast_backtest(session_filtered=True, use_m15_filter=True, use_asian_filter=True, use_triple_barrier=True, sl_atr_mult=1.5, tp_atr_mult=2.5, max_hold_bars=MAX_HOLD, be_trigger_r=None)
t4_asian_be = _run_fast_backtest(session_filtered=True, use_m15_filter=True, use_asian_filter=True, use_triple_barrier=True, sl_atr_mult=1.5, tp_atr_mult=2.5, max_hold_bars=MAX_HOLD, be_trigger_r=1.0)
t5_opt = best_trades if not best_trades.empty else _run_fast_backtest(session_filtered=True, use_m15_filter=True, use_asian_filter=True, use_triple_barrier=True, sl_atr_mult=best_sl, tp_atr_mult=best_tp, max_hold_bars=MAX_HOLD, be_trigger_r=1.0)
t5_opt_no_be = _run_fast_backtest(session_filtered=True, use_m15_filter=True, use_asian_filter=True, use_triple_barrier=True, sl_atr_mult=best_sl, tp_atr_mult=best_tp, max_hold_bars=MAX_HOLD, be_trigger_r=None)
t5_overlap_no_be = _run_fast_backtest(session_filtered=True, session_mode="LONDON_PLUS_OVERLAP", use_m15_filter=True, use_asian_filter=True, use_triple_barrier=True, sl_atr_mult=best_sl, tp_atr_mult=best_tp, max_hold_bars=MAX_HOLD, be_trigger_r=None)
t5_overlap_be = _run_fast_backtest(session_filtered=True, session_mode="LONDON_PLUS_OVERLAP", use_m15_filter=True, use_asian_filter=True, use_triple_barrier=True, sl_atr_mult=best_sl, tp_atr_mult=best_tp, max_hold_bars=MAX_HOLD, be_trigger_r=1.0)

for _trades, _label, _sl, _tp, _be in [
    (t1_raw, "A1_UNFILTERED_BE_OFF", 1.5, np.nan, None),
    (t1_raw_be, "A1_UNFILTERED_BE_ON", 1.5, np.nan, 1.0),
    (t2_ses, "A2_SESSION_BE_OFF", 1.5, np.nan, None),
    (t2_ses_be, "A2_SESSION_BE_ON", 1.5, np.nan, 1.0),
    (t2_london_overlap, "A2_LONDON_PLUS_OVERLAP_BE_OFF", 1.5, np.nan, None),
    (t2_london_overlap_be, "A2_LONDON_PLUS_OVERLAP_BE_ON", 1.5, np.nan, 1.0),
    (t3_m15, "A3_M15_BE_OFF", 1.5, 2.5, None),
    (t3_m15_be, "A3_M15_BE_ON", 1.5, 2.5, 1.0),
    (t4_asian, "A4_ASIAN_BE_OFF", 1.5, 2.5, None),
    (t4_asian_be, "A4_ASIAN_BE_ON", 1.5, 2.5, 1.0),
    (t5_opt_no_be, f"A5_GRID_LEADER_{best_sl:.2f}_{best_tp:.2f}_BE_OFF", best_sl, best_tp, None),
    (t5_opt, f"A5_GRID_LEADER_{best_sl:.2f}_{best_tp:.2f}_BE_ON", best_sl, best_tp, 1.0),
    (t5_overlap_no_be, f"A5_LONDON_PLUS_OVERLAP_{best_sl:.2f}_{best_tp:.2f}_BE_OFF", best_sl, best_tp, None),
    (t5_overlap_be, f"A5_LONDON_PLUS_OVERLAP_{best_sl:.2f}_{best_tp:.2f}_BE_ON", best_sl, best_tp, 1.0),
]:
    _collect_trade_run(_trades, _label, "PAIRED_ABLATION", _sl, _tp, _be, 0.15 if _be is not None else None)

M5_ABLATION_TRADE_LOG = pd.concat(TRADE_LOG_PARTS, ignore_index=True, sort=False) if TRADE_LOG_PARTS else pd.DataFrame()
trade_log_path = REPORT_DIR / "M5_ABLATION_TRADE_LOG.csv"
M5_ABLATION_TRADE_LOG.to_csv(trade_log_path, index=False)
print(f"[TRADE LOG] {len(M5_ABLATION_TRADE_LOG):,} trade rows saved to {trade_log_path}")

ablation_df = pd.DataFrame([
    _summarize(t1_raw, "1A. Unfiltered 24h, 6-bar, BE off"),
    _summarize(t1_raw_be, "1B. Unfiltered 24h, 6-bar, BE lock-only"),
    _summarize(t2_ses, "2A. London/NY, 6-bar, BE off"),
    _summarize(t2_ses_be, "2B. London/NY, 6-bar, BE lock-only"),
    _summarize(t2_london_overlap, "2C. London + overlap, 6-bar, BE off"),
    _summarize(t2_london_overlap_be, "2D. London + overlap, 6-bar, BE on"),
    _summarize(t3_m15, "3A. London/NY + M15 + barriers, BE off"),
    _summarize(t3_m15_be, "3B. London/NY + M15 + barriers, BE on"),
    _summarize(t4_asian, "4A. + Asian filter + barriers, BE off"),
    _summarize(t4_asian_be, "4B. + Asian filter + barriers, BE on"),
    _summarize(t5_opt_no_be, f"5A. Grid leader {best_sl}x/{best_tp}x, BE off"),
    _summarize(t5_opt, f"5B. Grid leader {best_sl}x/{best_tp}x, BE on"),
    _summarize(t5_overlap_no_be, f"5C. London + overlap {best_sl}x/{best_tp}x, BE off"),
    _summarize(t5_overlap_be, f"5D. London + overlap {best_sl}x/{best_tp}x, BE on"),
])

print("\n=== VALETAX 0.01-LOT ACCOUNT RESULTS: PAIRED BREAK-EVEN ABLATIONS ===")
print(f"Assumptions: USD {INITIAL_ACCOUNT_BALANCE_USD:.2f}; {BROKER_SYMBOL}; lot={FIXED_LOT_SIZE:.2f}; exposure={FIXED_EXPOSURE_OZ:.2f} oz; spread={BROKER_SPREAD_POINTS:g} points (${BROKER_SPREAD_USD_PER_OZ:.2f}/oz); MIN_ATR_FILTER=${MIN_ATR_FILTER:.2f} & MIN_NATR_FILTER={MIN_NATR_FILTER*100:.2f}%; leverage=tiered/rollover-adjusted; margin-call={BROKER_MARGIN_CALL_LEVEL_PCT:g}%; stop-out={BROKER_STOP_OUT_LEVEL_PCT:g}%; commission/slippage=0.")
_account_result_cols = [c for c in ablation_df.columns if "$/oz" not in c]
print(ablation_df[_account_result_cols].to_string(index=False))

_tsl_rows=[]; _tsl_logs=[]
for _label,_trail in [("BE_ON (No TSL)",None),("BE_ON + TSL 1.25x ATR",1.25),("BE_ON + TSL 1.35x ATR",1.35),("BE_ON + TSL 1.50x ATR",1.50)]:
    _t=_run_fast_backtest(session_filtered=True,session_mode="LONDON_PLUS_OVERLAP",use_m15_filter=True,use_asian_filter=True,use_triple_barrier=True,
        sl_atr_mult=2.0,tp_atr_mult=4.0,max_hold_bars=MAX_HOLD,be_trigger_r=1.0,be_lock_r=0.15,trail_atr_mult=_trail,indicator_mode=PRIMARY_INDICATOR_MODE,simulation_end_idx=len(bt))
    _r=_summarize(_t,f"{PRIMARY_INDICATOR_MODE} LONDON_PLUS_OVERLAP | {_label}"); _r["TSL Exits (%)"]=round((_t["exit_reason"]=="TSL").mean()*100,2) if not _t.empty else 0.0; _tsl_rows.append(_r)
    if not _t.empty:
        _lg=_t.copy(); _lg.attrs={}; _lg.insert(0,"run_label",f"TSL_DIAGNOSTIC_{_label}"); _lg.insert(1,"run_type","DELAYED_ATR_TSL_DIAGNOSTIC"); _tsl_logs.append(_lg)
_tsl_df=pd.DataFrame(_tsl_rows)
print("\n=== DELAYED ATR TRAILING SL COMPARISON (2.0/4.0 ATR; WIDE M5 EXPLORATORY TEST) ===")
print(_tsl_df[["Strategy","Trades","Win Rate (%)","Profit Factor","Ann. Sharpe","Net PnL (USD)","%Net PnL","Max DD (USD)","%Max DD","TSL Exits (%)","Exit Mix (TP/BE/SL/Time %)"]].to_string(index=False))
_tsl_df.drop(columns=[c for c in _tsl_df.columns if "$/oz" in c],errors="ignore").to_csv(REPORT_DIR/"M5_DELAYED_ATR_TSL_DIAGNOSTIC.csv",index=False)
(pd.concat(_tsl_logs,ignore_index=True,sort=False) if _tsl_logs else pd.DataFrame()).to_csv(REPORT_DIR/"M5_DELAYED_ATR_TSL_TRADE_LOG.csv",index=False)

_dyn_rows = []; _dyn_logs = []; _dyn_plot_runs = []
_dyn_configs = [
    # (label, session_mode, sl, tp, late_ny_tp, max_hold, use_h1, use_orb, adap_tp, fixed_lot, risk_pct, trail_atr_mult)
    ("FIXED_001_SL2.0_TP2.5_LDN_NY",                       "LONDON_NY",           2.0, 2.5, None, 12, False, False, None, 0.01, None, None),
    ("FIXED_002_SL2.0_TP2.5_LDN_NY",                       "LONDON_NY",           2.0, 2.5, None, 12, False, False, None, 0.02, None, None),
    ("FIXED_003_SL2.0_TP2.5_LDN_NY",                       "LONDON_NY",           2.0, 2.5, None, 12, False, False, None, 0.03, None, None),
    ("FIXED_001_SL2.0_TP4.0_OVERLAP",                      "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, 12, False, False, None, 0.01, None, None),
    ("FIXED_002_SL2.0_TP4.0_OVERLAP",                      "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, 12, False, False, None, 0.02, None, None),
    ("FIXED_003_SL2.0_TP4.0_OVERLAP",                      "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, 12, False, False, None, 0.03, None, None),
    ("FIXED_001_DUAL_HYBRID_40_25_TSL150",                 "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, False, False, None, 0.01, None, 1.50),
    ("FIXED_002_DUAL_HYBRID_40_25_TSL150",                 "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, False, False, None, 0.02, None, 1.50),
    ("FIXED_003_DUAL_HYBRID_40_25_TSL150",                 "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, False, False, None, 0.03, None, 1.50),
    # Promoted 2022-2024 Remedy Winners (0.01 / 0.02 / 0.03 Fixed-Lot + DYN 2.0%)
    ("FIXED_001_DUAL_HYBRID_H1_TREND_TSL150",              "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, True,  False, None, 0.01, None, 1.50),
    ("FIXED_002_DUAL_HYBRID_H1_TREND_TSL150",              "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, True,  False, None, 0.02, None, 1.50),
    ("FIXED_003_DUAL_HYBRID_H1_TREND_TSL150",              "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, True,  False, None, 0.03, None, 1.50),
    ("DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150",        "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, True,  False, None, None, 2.0,  1.50),
    ("FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150",          "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, True,  True,  None, 0.01, None, 1.50),
    ("FIXED_002_DUAL_HYBRID_ORB_H1_TREND_TSL150",          "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, True,  True,  None, 0.02, None, 1.50),
    ("FIXED_003_DUAL_HYBRID_ORB_H1_TREND_TSL150",          "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, True,  True,  None, 0.03, None, 1.50),
    ("DYN_2.0PCT_DD15_DUAL_HYBRID_ORB_H1_TREND_TSL150",    "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, True,  True,  None, None, 2.0,  1.50),
    ("FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150",     "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  18, False, False, 2.5,  0.01, None, 1.50),
    ("FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150",     "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  18, False, False, 2.5,  0.02, None, 1.50),
    ("FIXED_003_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150",     "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  18, False, False, 2.5,  0.03, None, 1.50),
    ("DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150","DUAL_SESSION_HYBRID",2.0, 4.0, 2.5,  18, False, False, 2.5,  None, 2.0,  1.50),
    # Existing %Risk Dynamic Ablations (Intact)
    ("DYN_1.5PCT_DD15_SL2.0_TP2.5_LDN_NY",                 "LONDON_NY",           2.0, 2.5, None, 12, False, False, None, None, 1.5,  None),
    ("DYN_2.0PCT_DD15_SL2.0_TP2.5_LDN_NY",                 "LONDON_NY",           2.0, 2.5, None, 12, False, False, None, None, 2.0,  None),
    ("DYN_2.0PCT_DD15_SL2.0_TP4.0_OVERLAP",                "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, 12, False, False, None, None, 2.0,  None),
    ("DYN_2.0PCT_DD15_SL2.0_TP4.0_OVERLAP_TSL150",         "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, 12, False, False, None, None, 2.0,  1.50),
]
for _dlabel, _dses, _dsl, _dtp, _dlny, _dhold, _dh1, _dorb, _dadap, _dflot, _drisk, _dtrail in _dyn_configs:
    _dt = _run_fast_backtest(
        session_filtered=True, session_mode=_dses, use_m15_filter=True, use_asian_filter=True,
        use_triple_barrier=True, sl_atr_mult=_dsl, tp_atr_mult=_dtp, late_ny_tp_atr_mult=_dlny, max_hold_bars=_dhold,
        be_trigger_r=1.0, be_lock_r=0.15, trail_atr_mult=_dtrail, indicator_mode=PRIMARY_INDICATOR_MODE,
        use_h1_filter=_dh1, use_orb_complement=_dorb, adaptive_low_atr_tp_mult=_dadap, adaptive_atr_threshold=3.50,
        fixed_lot_size=_dflot, risk_per_trade_pct=_drisk, dd_throttle_pct=15.0, dd_throttle_factor=0.5,
        simulation_end_idx=len(bt),
    )
    _dr = _summarize(_dt, f"{PRIMARY_INDICATOR_MODE} | {_dlabel}")
    _dr["Avg Lot"] = round(float(_dt["lots"].mean()), 3) if not _dt.empty else 0.0
    _dr["Max Lot"] = round(float(_dt["lots"].max()), 2) if not _dt.empty else 0.0
    _dyn_rows.append(_dr)
    if _dlabel in ("FIXED_001_SL2.0_TP4.0_OVERLAP", "DYN_2.0PCT_DD15_SL2.0_TP2.5_LDN_NY", "DYN_2.0PCT_DD15_SL2.0_TP4.0_OVERLAP"):
        _dyn_plot_runs.append((_dt, _dlabel))
    if not _dt.empty:
        _dlg = _dt.copy(); _dlg.attrs = {}
        _dlg.insert(0, "run_label", f"DYN_{_dlabel}"); _dlg.insert(1, "run_type", "DYNAMIC_RISK_SIZING")
        _dyn_logs.append(_dlg)
_dyn_df = pd.DataFrame(_dyn_rows)
print("\n=== 5-YEAR ATR-NORMALIZED DYNAMIC RISK SIZING (DD >= 15% HALVES RISK) ===")
print(_dyn_df[["Strategy", "Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Net PnL", "Max DD (USD)", "%Max DD", "Avg Lot", "Max Lot"]].to_string(index=False))
_dyn_df.drop(columns=[c for c in _dyn_df.columns if "$/oz" in c], errors="ignore").to_csv(REPORT_DIR / "M5_DYNAMIC_RISK_SUMMARY.csv", index=False)
(pd.concat(_dyn_logs, ignore_index=True, sort=False) if _dyn_logs else pd.DataFrame()).to_csv(REPORT_DIR / "M5_DYNAMIC_RISK_TRADE_LOG.csv", index=False)

if _dyn_plot_runs:
    _yr_tdf, _yr_lbl = _dyn_plot_runs[-1]
    if not _yr_tdf.empty:
        _yt = _yr_tdf.copy()
        _yt["Year"] = pd.to_datetime(_yt["dt"], utc=True).dt.year
        _ygrp = _yt.groupby("Year").agg(
            Trades=("account_net_pnl", "count"),
            Avg_Lot=("lots", "mean"),
            Med_ATR=("atr_at_signal", "median"),
            Net_PnL_USD=("account_net_pnl", "sum"),
            End_Balance=("account_balance_after", "last"),
        )
        _ygrp["Net_PF"] = _yt.groupby("Year")["account_net_pnl"].apply(lambda s: s[s > 0].sum() / abs(s[s < 0].sum()) if (s < 0).any() else np.nan)
        print(f"\n=== YEAR-BY-YEAR BREAKDOWN ({PRIMARY_INDICATOR_MODE} | {_yr_lbl}) ===")
        print(_ygrp.round(2).to_string())

# M15 Mean-Reversion / Liquidity-Sweep Complementary Module Ablations (Full 5Y + Yearly Stress)
_sw_rows = []; _sw_logs = []
_sw_configs = [
    ("M15_SWEEP_ONLY_LDN_NY_SL2.0_TP2.5_BE_OFF",       "LONDON_NY",           2.0, 2.5, None, None, None, False, True),
    ("M15_SWEEP_ONLY_LDN_NY_SL2.0_TP2.5_TSL150",       "LONDON_NY",           2.0, 2.5, None, 1.0,  1.50, False, True),
    ("M5_ONLY_LDN_NY_SL2.0_TP2.5_TSL150",              "LONDON_NY",           2.0, 2.5, None, 1.0,  1.50, False, False),
    ("M5_PLUS_M15_SWEEP_LDN_NY_SL2.0_TP2.5_TSL150",    "LONDON_NY",           2.0, 2.5, None, 1.0,  1.50, True,  False),
    ("M5_ONLY_DUAL_HYBRID_40_25_TSL150",               "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  1.0,  1.50, False, False),
    ("M5_PLUS_M15_SWEEP_DUAL_HYBRID_40_25_TSL150",     "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  1.0,  1.50, True,  False),
]
for _sw_lbl, _sw_ses, _sw_sl, _sw_tp, _sw_lny, _sw_be, _sw_tsl, _sw_comp, _sw_only in _sw_configs:
    _swt = _run_fast_backtest(
        session_filtered=True, session_mode=_sw_ses, use_m15_filter=True, use_asian_filter=True,
        use_triple_barrier=True, sl_atr_mult=_sw_sl, tp_atr_mult=_sw_tp, late_ny_tp_atr_mult=_sw_lny,
        max_hold_bars=MAX_HOLD, be_trigger_r=_sw_be, be_lock_r=0.15, trail_atr_mult=_sw_tsl,
        indicator_mode=PRIMARY_INDICATOR_MODE, simulation_end_idx=len(bt),
        use_m15_sweep_complement=_sw_comp, m15_sweep_only=_sw_only,
    )
    _swr = _summarize(_swt, _sw_lbl)
    _swr["Session"] = _sw_ses
    if not _swt.empty:
        _sw_yrs = pd.to_datetime(_swt["dt"], utc=True).dt.year
        for _y in (2022, 2023, 2024, 2025, 2026):
            _swr[f"{_y}_PnL"] = round(float(_swt.loc[_sw_yrs == _y, "account_net_pnl"].sum()), 2)
        _swlg = _swt.copy(); _swlg.attrs = {}
        _swlg.insert(0, "run_label", f"SWEEP_ABL_{_sw_lbl}"); _swlg.insert(1, "run_type", "M15_SWEEP_ABLATION")
        _sw_logs.append(_swlg)
    _sw_rows.append(_swr)
_sw_df = pd.DataFrame(_sw_rows)
print("\n=== M15 MEAN-REVERSION / LIQUIDITY-SWEEP COMPLEMENTARY MODULE ABLATIONS (5-YEAR + YEARLY) ===")
_sw_cols = ["Strategy", "Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Max DD"] + [c for c in _sw_df.columns if c.endswith("_PnL")]
print(_sw_df[_sw_cols].to_string(index=False))
_sw_df.drop(columns=[c for c in _sw_df.columns if "$/oz" in c], errors="ignore").to_csv(REPORT_DIR / "M5_M15_SWEEP_ABLATION_SUMMARY.csv", index=False)
(pd.concat(_sw_logs, ignore_index=True, sort=False) if _sw_logs else pd.DataFrame()).to_csv(REPORT_DIR / "M5_M15_SWEEP_ABLATION_TRADE_LOG.csv", index=False)

# 2022-2024 Remedy Ablations: H1 Trend, Bleed-Hour Filter (12h/16h UTC), Adaptive ATR TP, London/NY ORB & M15 Squeeze
_rem_rows = []; _rem_logs = []
_rem_configs = [
    # (label, session_mode, sl, tp, lny_tp, max_hold, use_h1, excl_hrs, adap_tp, orb_comp, orb_only, sqz_comp, sqz_only)
    ("0_CONTROL_M5_DUAL_HYBRID_40_25_TSL150",           "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, False, None,     None, False, False, False, False),
    ("1_M5_PLUS_H1_TREND_FILTER",                       "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, True,  None,     None, False, False, False, False),
    ("2A_M5_NO_12H_16H_LONDON_FIX",                     "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, False, (12, 16), None, False, False, False, False),
    ("2B_M5_ADAPTIVE_TP2.5_LOW_ATR_HOLD18",             "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  18, False, None,     2.5,  False, False, False, False),
    ("2C_M5_NO_12H_16H_PLUS_H1_TREND",                  "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, True,  (12, 16), None, False, False, False, False),
    ("3A_ORB_ONLY_LDN_NY_SL2.0_TP3.0_TSL150",           "LONDON_NY",           2.0, 3.0, None, 12, False, None,     None, False, True,  False, False),
    ("3B_M5_PLUS_ORB_DUAL_HYBRID_TSL150",               "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, False, None,     None, True,  False, False, False),
    ("3C_M5_PLUS_ORB_PLUS_H1_TREND_TSL150",             "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, True,  None,     None, True,  False, False, False),
    ("4A_SQUEEZE_ONLY_M15_SL2.0_TP3.0_TSL150",          "LONDON_NY",           2.0, 3.0, None, 12, False, None,     None, False, False, False, True),
    ("4B_M5_PLUS_SQUEEZE_DUAL_HYBRID_TSL150",           "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, False, None,     None, False, False, True,  False),
    ("4C_M5_PLUS_SQUEEZE_PLUS_H1_TREND_TSL150",         "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  12, True,  None,     None, False, False, True,  False),
    ("5_COMBO_M5_ORB_H1_NO12_16_ADAP_TP25",             "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  18, True,  (12, 16), 2.5,  True,  False, False, False),
]
for _rlbl, _rses, _rsl, _rtp, _rlny, _rhold, _rh1, _rexh, _radap, _rorbc, _rorbo, _rsqzc, _rsqzo in _rem_configs:
    _rt = _run_fast_backtest(
        session_filtered=True, session_mode=_rses, use_m15_filter=True, use_asian_filter=True,
        use_triple_barrier=True, sl_atr_mult=_rsl, tp_atr_mult=_rtp, late_ny_tp_atr_mult=_rlny,
        max_hold_bars=_rhold, be_trigger_r=1.0, be_lock_r=0.15, trail_atr_mult=1.50,
        indicator_mode=PRIMARY_INDICATOR_MODE, simulation_end_idx=len(bt),
        use_h1_filter=_rh1, exclude_hours_utc=_rexh,
        adaptive_low_atr_tp_mult=_radap, adaptive_atr_threshold=3.50,
        use_orb_complement=_rorbc, orb_only=_rorbo,
        use_squeeze_complement=_rsqzc, squeeze_only=_rsqzo,
    )
    _rr = _summarize(_rt, _rlbl)
    _rr["Session"] = _rses
    if not _rt.empty:
        _ryrs = pd.to_datetime(_rt["dt"], utc=True).dt.year
        for _y in (2022, 2023, 2024, 2025, 2026):
            _rr[f"{_y}_PnL"] = round(float(_rt.loc[_ryrs == _y, "account_net_pnl"].sum()), 2)
        _rr["2022_24_Sum"] = round(_rr["2022_PnL"] + _rr["2023_PnL"] + _rr["2024_PnL"], 2)
        _rlg = _rt.copy(); _rlg.attrs = {}
        _rlg.insert(0, "run_label", f"REMEDY_ABL_{_rlbl}"); _rlg.insert(1, "run_type", "REMEDY_2022_2024_ABLATION")
        _rem_logs.append(_rlg)
    _rem_rows.append(_rr)
_rem_df = pd.DataFrame(_rem_rows)
print("\n=== 2022-2024 REMEDY ABLATIONS: H1 TREND, BLEED-HOUR FILTER, ADAPTIVE TP, ORB & M15 SQUEEZE (5-YEAR + YEARLY) ===")
_rem_cols = ["Strategy", "Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Max DD", "2022_PnL", "2023_PnL", "2024_PnL", "2022_24_Sum", "2025_PnL", "2026_PnL"]
print(_rem_df[_rem_cols].to_string(index=False))
_rem_df.drop(columns=[c for c in _rem_df.columns if "$/oz" in c], errors="ignore").to_csv(REPORT_DIR / "M5_2022_2024_REMEDY_ABLATION_SUMMARY.csv", index=False)
(pd.concat(_rem_logs, ignore_index=True, sort=False) if _rem_logs else pd.DataFrame()).to_csv(REPORT_DIR / "M5_2022_2024_REMEDY_ABLATION_TRADE_LOG.csv", index=False)

# ============================================================================
# 5B. STANDALONE M15 STRUCTURE / DONCHIAN TREND-CONTINUATION BREAKOUT SLEEVE
#     Independent of M5 ATR_REL_VOL — designed to capture steady M15 trends
#     and reduce MaxGap(d) during 2022-2024 low-ATR M5 sessions.
#     Strictly causal (closed-bar M15 + +60m shifted H1), Valetax 0.01-lot parity.
# ============================================================================
_m15_bt = m15_df[m15_df["dt"] >= data_start_ts].copy().sort_values("dt").reset_index(drop=True)
_m15_bt["signal_dt"] = _m15_bt["dt"] + (pd.Timedelta(minutes=15) if M15_TIMESTAMP_CONVENTION == "bar_open" else pd.Timedelta(0))
_m15_bt = pd.merge_asof(
    _m15_bt.sort_values("dt"),
    h1_aligned[["h1_dt_available", "h1_regime"]].sort_values("h1_dt_available"),
    left_on="signal_dt",
    right_on="h1_dt_available",
    direction="backward",
)
_m15_bt["h1_regime"] = _m15_bt["h1_regime"].fillna(0).astype(int)

# Recompute M15 DI+/DI- cleanly on _m15_bt for directional confirmation
_m15_dm_u = _m15_bt["High"].diff()
_m15_dm_d = -_m15_bt["Low"].diff()
_m15_pdm_s = pd.Series(np.where((_m15_dm_u > _m15_dm_d) & (_m15_dm_u > 0), _m15_dm_u, 0.0), index=_m15_bt.index)
_m15_mdm_s = pd.Series(np.where((_m15_dm_d > _m15_dm_u) & (_m15_dm_d > 0), _m15_dm_d, 0.0), index=_m15_bt.index)
_m15_atr_safe = _m15_bt["M15_ATR_14"].replace(0, np.nan)
_m15_pdi_s = 100.0 * _m15_pdm_s.rolling(14, min_periods=14).mean() / _m15_atr_safe
_m15_mdi_s = 100.0 * _m15_mdm_s.rolling(14, min_periods=14).mean() / _m15_atr_safe
_m15_natr = _m15_bt["M15_ATR_14"] / _m15_bt["Close"].replace(0, np.nan)

# DST-aware America/New_York hard locks + London/NY session mask (08:00-20:00 UTC)
_m15_bar_et = _m15_bt["dt"].dt.tz_convert("America/New_York")
_m15_sig_et = _m15_bt["signal_dt"].dt.tz_convert("America/New_York")
_m15_et_dow = _m15_bar_et.dt.dayofweek.to_numpy(dtype=int)
_m15_et_min = (_m15_bar_et.dt.hour * 60 + _m15_bar_et.dt.minute).to_numpy(dtype=int)
_m15_sig_et_dow = _m15_sig_et.dt.dayofweek.to_numpy(dtype=int)
_m15_sig_et_min = (_m15_sig_et.dt.hour * 60 + _m15_sig_et.dt.minute).to_numpy(dtype=int)
_m15_is_hol = (_m15_bar_et.dt.date.isin(MAJOR_MARKET_HOLIDAYS_ET) | _m15_sig_et.dt.date.isin(MAJOR_MARKET_HOLIDAYS_ET)).to_numpy(dtype=bool)
_m15_is_wknd = (
    np.isin(_m15_et_dow, [5, 6]) | np.isin(_m15_sig_et_dow, [5, 6])
    | ((_m15_sig_et_dow == 4) & (_m15_sig_et_min >= WEEKEND_BLOCK_ENTRY_ET_MIN))
    | ((_m15_et_dow == 4) & (_m15_et_min >= WEEKEND_BLOCK_ENTRY_ET_MIN))
)
_m15_locked = _m15_is_wknd | _m15_is_hol
_m15_tf = (_m15_bt["signal_dt"].dt.hour + _m15_bt["signal_dt"].dt.minute / 60.0).to_numpy(dtype=float)
_m15_in_ses = (~_m15_locked) & (_m15_tf >= 8.0) & (_m15_tf <= 20.0)

_M15_O = _m15_bt["Open"].to_numpy(dtype=float)
_M15_H = _m15_bt["High"].to_numpy(dtype=float)
_M15_L = _m15_bt["Low"].to_numpy(dtype=float)
_M15_C = _m15_bt["Close"].to_numpy(dtype=float)
_M15_ATR = _m15_bt["M15_ATR_14"].to_numpy(dtype=float)
_M15_DTS = _m15_bt["dt"].to_numpy()
_M15_SIG_DTS = _m15_bt["signal_dt"].to_numpy()

def _calc_max_gap_days(tdf):
    if tdf is None or tdf.empty or "dt" not in tdf.columns:
        return 0
    _d = sorted(pd.to_datetime(tdf["dt"], utc=True).dt.date.unique())
    return max(((_d[k] - _d[k - 1]).days for k in range(1, len(_d))), default=0)

def _run_m15_sleeve_backtest(
    donch_len=12,
    use_h1_filter=True,
    adx_min=18.0,
    min_atr_usd=2.50,
    min_natr=0.0012,
    sl_atr_mult=1.5,
    tp_atr_mult=3.0,
    be_trigger_r=1.0,
    be_lock_r=0.15,
    trail_atr_mult=1.50,
    max_hold_bars=12,
    cooldown_bars=2,
    fixed_lot=FIXED_LOT_SIZE,
):
    """Standalone M15 Structure/Donchian Trend-Continuation Breakout backtester (Valetax 0.01-lot parity)."""
    d_hi = _m15_bt["High"].rolling(int(donch_len), min_periods=int(donch_len)).max().shift(1)
    d_lo = _m15_bt["Low"].rolling(int(donch_len), min_periods=int(donch_len)).min().shift(1)
    vol_m15_ok = (_m15_bt["M15_ATR_14"] >= float(min_atr_usd)) & (_m15_natr >= float(min_natr))
    adx_ok = (_m15_bt["M15_ADX_14"] >= float(adx_min))

    brk_l = (
        (_m15_bt["Close"] > d_hi) & (_m15_bt["Close"].shift(1) <= d_hi.shift(1))
        & (_m15_bt["Close"] > _m15_bt["Open"])
        & (_m15_bt["m15_regime"] == 1) & adx_ok & (_m15_pdi_s > _m15_mdi_s) & vol_m15_ok
    )
    brk_s = (
        (_m15_bt["Close"] < d_lo) & (_m15_bt["Close"].shift(1) >= d_lo.shift(1))
        & (_m15_bt["Close"] < _m15_bt["Open"])
        & (_m15_bt["m15_regime"] == -1) & adx_ok & (_m15_mdi_s > _m15_pdi_s) & vol_m15_ok
    )
    if use_h1_filter:
        brk_l &= (_m15_bt["h1_regime"] == 1)
        brk_s &= (_m15_bt["h1_regime"] == -1)

    sig = np.where(brk_l.fillna(False).to_numpy() & _m15_in_ses, 1,
          np.where(brk_s.fillna(False).to_numpy() & _m15_in_ses, -1, 0))
    sig[_m15_locked] = 0
    sig[(_m15_et_min >= DAILY_CLOSE_BLOCK_ET_MIN) & (_m15_et_min < 18 * 60)] = 0

    n_bars = len(sig)
    cands = np.flatnonzero(sig != 0)
    recs = []
    next_free = 0
    bal = INITIAL_ACCOUNT_BALANCE_USD
    lev_tier = None
    lots = round(float(fixed_lot), 2)
    qty_oz = lots * BROKER_CONTRACT_SIZE_OZ_PER_LOT
    spread_cost = BROKER_SPREAD_USD_PER_OZ

    for idx in cands:
        if idx < next_free:
            continue
        entry_idx = idx + 1
        if entry_idx + max_hold_bars >= n_bars:
            continue
        if _m15_locked[entry_idx] or (DAILY_CLOSE_BLOCK_ET_MIN <= _m15_et_min[entry_idx] < 18 * 60):
            continue
        direction = int(sig[idx])
        entry_px = _M15_O[entry_idx]
        atr_val = _M15_ATR[idx]
        if np.isnan(entry_px) or np.isnan(atr_val) or atr_val <= 0 or bal <= 0:
            continue

        sl_dist = float(sl_atr_mult) * atr_val
        tp_dist = float(tp_atr_mult) * atr_val
        curr_sl = (entry_px - sl_dist) if direction == 1 else (entry_px + sl_dist)
        tp_px = (entry_px + tp_dist) if direction == 1 else (entry_px - tp_dist)
        be_trig = min(float(be_trigger_r) * sl_dist, 0.80 * tp_dist) if be_trigger_r is not None else None
        be_active = False
        tsl_active = False
        best_fav = entry_px
        max_adv_usd = 0.0
        eff_lev, lev_tier = _valetax_effective_leverage(bal, _M15_DTS[entry_idx], lev_tier)
        if eff_lev <= 0:
            continue
        margin_used = entry_px * qty_oz / eff_lev
        mc_obs = False

        exit_idx = entry_idx + max_hold_bars - 1
        exit_px = _M15_C[exit_idx]
        exit_reason = "TIME"

        for step in range(max_hold_bars):
            bar = entry_idx + step
            bh, bl = _M15_H[bar], _M15_L[bar]
            if _m15_is_hol[bar]:
                exit_idx, exit_px, exit_reason = bar, _M15_O[bar], "HOLIDAY_FLAT"; break
            if (_m15_et_dow[bar] in (5, 6)) or (_m15_et_dow[bar] == 4 and _m15_et_min[bar] >= WEEKEND_FLATTEN_ET_MIN):
                exit_idx, exit_px, exit_reason = bar, _M15_O[bar], "WEEKEND_FLAT"; break
            if DAILY_CLOSE_FLATTEN_ET_MIN <= _m15_et_min[bar] < 18 * 60:
                exit_idx, exit_px, exit_reason = bar, _M15_O[bar], "DAILY_CLOSE_FLAT"; break

            hit_sl = (bl <= curr_sl) if direction == 1 else (bh >= curr_sl)
            hit_tp = (bh >= tp_px) if direction == 1 else (bl <= tp_px)
            if hit_sl:
                exit_idx, exit_px = bar, curr_sl
                exit_reason = "TSL" if tsl_active else ("BE" if be_active else "SL")
                break
            if hit_tp:
                exit_idx, exit_px, exit_reason = bar, tp_px, "TP"
                break

            adv_px = bl if direction == 1 else bh
            adv_pnl = qty_oz * (direction * (adv_px - entry_px) - spread_cost)
            if -adv_pnl > max_adv_usd:
                max_adv_usd = -adv_pnl
            adv_eq = bal + adv_pnl
            adv_mgn = max(adv_px * qty_oz / eff_lev, 1e-12)
            ml_pct = adv_eq / adv_mgn * 100.0
            if ml_pct <= BROKER_MARGIN_CALL_LEVEL_PCT:
                mc_obs = True
            if ml_pct <= BROKER_STOP_OUT_LEVEL_PCT:
                exit_idx, exit_px, exit_reason = bar, adv_px, "MARGIN_STOP_OUT"; break

            if direction == 1:
                best_fav = max(best_fav, bh); fav = best_fav - entry_px
            else:
                best_fav = min(best_fav, bl); fav = entry_px - best_fav
            if be_trig is not None and not be_active and fav >= be_trig:
                _be_px = entry_px + float(be_lock_r) * sl_dist if direction == 1 else entry_px - float(be_lock_r) * sl_dist
                curr_sl = max(curr_sl, _be_px) if direction == 1 else min(curr_sl, _be_px)
                be_active = True
            if trail_atr_mult is not None and be_active and fav >= sl_dist:
                _cand = (best_fav - float(trail_atr_mult) * atr_val) if direction == 1 else (best_fav + float(trail_atr_mult) * atr_val)
                if (direction == 1 and _cand > curr_sl) or (direction == -1 and _cand < curr_sl):
                    curr_sl = _cand; tsl_active = True

        gross = direction * (exit_px - entry_px) * qty_oz
        comm = BROKER_COMMISSION_USD_PER_LOT * lots
        slip = (BROKER_ENTRY_SLIPPAGE_POINTS + BROKER_EXIT_SLIPPAGE_POINTS) * BROKER_TICK_SIZE * qty_oz
        net = gross - spread_cost * qty_oz - comm - slip
        bal_before = bal
        acct_net = max(-bal_before, net)
        if net < -bal_before:
            exit_reason = "INSOLVENCY_STOP"
        bal = max(0.0, bal_before + acct_net)
        next_free = exit_idx + int(cooldown_bars)
        tdir = "LONG" if direction == 1 else "SHORT"
        intra_dd_usd = min(bal_before, max(0.0, max_adv_usd, -acct_net))
        recs.append({
            "trade_direction": tdir, "side": tdir, "dir": direction,
            "signal_idx": idx, "entry_idx": entry_idx, "exit_idx": exit_idx,
            "signal_dt": _M15_SIG_DTS[idx], "dt": _M15_DTS[entry_idx], "exit_dt": _M15_DTS[exit_idx],
            "entry_price": entry_px, "exit_price": exit_px, "atr_at_signal": atr_val,
            "initial_stop_distance": sl_dist, "bars_held": int(exit_idx - entry_idx + 1),
            "exit_reason": exit_reason, "spread_usd": spread_cost, "commission_usd": comm,
            "slippage_usd": slip, "gross_pnl": gross, "net_pnl": net, "lots": lots, "qty_oz": qty_oz,
            "margin_used_usd": margin_used, "effective_leverage": eff_lev, "leverage_tier": lev_tier,
            "margin_call_observed": mc_obs, "account_balance_before": bal_before,
            "account_net_pnl": acct_net, "account_balance_after": bal,
            "trade_loss_pct_of_account": round((max(0.0, -acct_net) / bal_before * 100.0) if bal_before > 0 else 0.0, 4),
            "intratrade_max_dd_usd": round(intra_dd_usd, 4),
            "intratrade_max_dd_pct": round((intra_dd_usd / bal_before * 100.0) if bal_before > 0 else 0.0, 4),
        })

    tdf = pd.DataFrame(recs)
    if tdf.empty:
        tdf.attrs["equity_curve"] = pd.DataFrame()
        return tdf
    tdf["cum_pnl"] = tdf["net_pnl"].cumsum()
    eq = np.full(n_bars, INITIAL_ACCOUNT_BALANCE_USD, dtype=float)
    rbal = INITIAL_ACCOUNT_BALANCE_USD
    prev_ex = -1
    for tr in tdf.itertuples(index=False):
        eb, xb = int(tr.entry_idx), int(tr.exit_idx)
        eq[prev_ex + 1:eb] = rbal
        for b in range(eb, xb):
            eq[b] = max(0.0, tr.account_balance_before + tr.dir * (_M15_C[b] - tr.entry_price) * tr.qty_oz - tr.spread_usd * tr.qty_oz)
        eq[xb] = max(0.0, tr.account_balance_after)
        rbal = max(0.0, tr.account_balance_after)
        prev_ex = xb
    eq[prev_ex + 1:] = rbal
    ec = pd.DataFrame({"bar_idx": np.arange(n_bars), "dt": _M15_DTS, "equity_usd": eq})
    ec["peak_equity_usd"] = ec["equity_usd"].cummax()
    ec["drawdown_usd"] = ec["peak_equity_usd"] - ec["equity_usd"]
    ec["drawdown_pct"] = np.where(ec["peak_equity_usd"] > 0, ec["drawdown_usd"] / ec["peak_equity_usd"] * 100.0, np.nan)
    tdf.attrs["equity_curve"] = ec
    return tdf

_m15_sleeve_rows = []
_m15_sleeve_logs = []
_m15_sleeve_cache = {}
_m15_sleeve_configs = [
    # (label, donch_len, use_h1, adx_min, sl, tp, tsl, max_hold)
    ("M15_DONCH12_SL1.5_TP3.0_TSL150",            12, False, 18.0, 1.5, 3.0, 1.50, 12),
    ("M15_DONCH12_H1_TREND_SL1.5_TP3.0_TSL150",   12, True,  18.0, 1.5, 3.0, 1.50, 12),
    ("M15_DONCH20_SL1.5_TP3.0_TSL150",            20, False, 18.0, 1.5, 3.0, 1.50, 16),
    ("M15_DONCH20_H1_TREND_SL1.5_TP3.0_TSL150",   20, True,  18.0, 1.5, 3.0, 1.50, 16),
    ("M15_DONCH12_H1_TREND_SL2.0_TP4.0_TSL150",   12, True,  18.0, 2.0, 4.0, 1.50, 16),
]

for _mlbl, _dlen, _mh1, _madx, _msl, _mtp, _mtsl, _mhold in _m15_sleeve_configs:
    _mt = _run_m15_sleeve_backtest(
        donch_len=_dlen, use_h1_filter=_mh1, adx_min=_madx,
        sl_atr_mult=_msl, tp_atr_mult=_mtp, trail_atr_mult=_mtsl, max_hold_bars=_mhold,
    )
    _m15_sleeve_cache[_mlbl] = _mt
    _mr = _summarize(_mt, _mlbl)
    _mr["MaxGap(d)"] = _calc_max_gap_days(_mt)
    if not _mt.empty:
        _myrs = pd.to_datetime(_mt["dt"], utc=True).dt.year
        for _y in (2022, 2023, 2024, 2025, 2026):
            _mr[f"{_y}_PnL"] = round(float(_mt.loc[_myrs == _y, "account_net_pnl"].sum()), 2)
        _mr["2022_24_Sum"] = round(_mr["2022_PnL"] + _mr["2023_PnL"] + _mr["2024_PnL"], 2)
        _mlg = _mt.copy(); _mlg.attrs = {}
        _mlg.insert(0, "run_label", _mlbl); _mlg.insert(1, "run_type", "M15_STANDALONE_SLEEVE")
        _m15_sleeve_logs.append(_mlg)
    else:
        for _y in (2022, 2023, 2024, 2025, 2026):
            _mr[f"{_y}_PnL"] = 0.0
        _mr["2022_24_Sum"] = 0.0
    _m15_sleeve_rows.append(_mr)

# Compare M5 Control (3C ORB+H1) vs Combined M5 + Best M15 Sleeve Portfolio Blend (MaxGap & PnL Synergy)
_m5_ref_df = next((lg for lg in _rem_logs if str(lg["run_label"].iloc[0]) == "REMEDY_ABL_3C_M5_PLUS_ORB_PLUS_H1_TREND_TSL150"), pd.DataFrame())
if not _m5_ref_df.empty and _m15_sleeve_rows:
    _m5_gap = _calc_max_gap_days(_m5_ref_df)
    _best_m15_lbl = max(_m15_sleeve_rows, key=lambda r: (r["Profit Factor"] if r["Trades"] >= 80 else -1.0, r["Net PnL (USD)"]))["Strategy"]
    _best_m15_t = _m15_sleeve_cache[_best_m15_lbl]
    if not _best_m15_t.empty:
        _blend = pd.concat([
            _m5_ref_df[["dt", "exit_dt", "net_pnl", "account_net_pnl", "exit_reason", "side"]].assign(sleeve="M5"),
            _best_m15_t[["dt", "exit_dt", "net_pnl", "account_net_pnl", "exit_reason", "side"]].assign(sleeve="M15"),
        ], ignore_index=True)
        _blend["dt"] = pd.to_datetime(_blend["dt"], utc=True)
        _blend = _blend.sort_values("dt", kind="stable").reset_index(drop=True)
        _eq_b = INITIAL_ACCOUNT_BALANCE_USD + _blend["account_net_pnl"].cumsum()
        _pk_b = _eq_b.cummax().clip(lower=INITIAL_ACCOUNT_BALANCE_USD)
        _dd_b = _pk_b - _eq_b
        _dd_pct_b = (_dd_b / _pk_b * 100.0).max()
        _w_b = _blend.loc[_blend["account_net_pnl"] > 0, "account_net_pnl"].sum()
        _l_b = abs(_blend.loc[_blend["account_net_pnl"] <= 0, "account_net_pnl"].sum())
        _byrs = _blend["dt"].dt.year
        _b_span = max((_blend["dt"].max() - _blend["dt"].min()).total_seconds() / (365.25 * 86400.0), 0.25) if len(_blend) >= 2 else 1.0
        _b_std = float(_blend["account_net_pnl"].std())
        _b_sh = (float(_blend["account_net_pnl"].mean()) / _b_std) * np.sqrt(len(_blend)) if _b_std > 0 else 0.0
        _b_ann_sh = (float(_blend["account_net_pnl"].mean()) / _b_std) * np.sqrt(len(_blend) / _b_span) if _b_std > 0 else 0.0
        _b_row = {
            "Strategy": f"PORTFOLIO_M5_3C_PLUS_{_best_m15_lbl}",
            "Trades": int(len(_blend)),
            "Win Rate (%)": round(float((_blend["account_net_pnl"] > 0).mean() * 100.0), 2),
            "Profit Factor": round(float(_w_b / _l_b), 2) if _l_b > 0 else np.inf,
            "Sharpe (trade-level, nonannualized)": round(_b_sh, 2),
            "Ann. Sharpe": round(_b_ann_sh, 2),
            "Net PnL (USD)": round(float(_blend["account_net_pnl"].sum()), 2),
            "%Max DD": round(float(_dd_pct_b), 2),
            "MaxGap(d)": _calc_max_gap_days(_blend),
        }
        for _y in (2022, 2023, 2024, 2025, 2026):
            _b_row[f"{_y}_PnL"] = round(float(_blend.loc[_byrs == _y, "account_net_pnl"].sum()), 2)
        _b_row["2022_24_Sum"] = round(_b_row["2022_PnL"] + _b_row["2023_PnL"] + _b_row["2024_PnL"], 2)
        _m15_sleeve_rows.append(_b_row)
        print(f"\n[M15 SLEEVE SYNERGY] M5_3C Raw MaxGap={_m5_gap}d -> Combined Portfolio MaxGap={_b_row['MaxGap(d)']}d (Best M15 Sleeve: {_best_m15_lbl})")

_m15_sleeve_df = pd.DataFrame(_m15_sleeve_rows)
print("\n=== STANDALONE M15 DONCHIAN TREND-CONTINUATION SLEEVE ABLATIONS (5-YEAR + YEARLY + MaxGap) ===")
_m15_disp_cols = ["Strategy", "Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Max DD", "MaxGap(d)", "2022_PnL", "2023_PnL", "2024_PnL", "2022_24_Sum", "2025_PnL", "2026_PnL"]
print(_m15_sleeve_df[[c for c in _m15_disp_cols if c in _m15_sleeve_df.columns]].to_string(index=False))
_m15_sleeve_df.drop(columns=[c for c in _m15_sleeve_df.columns if "$/oz" in c], errors="ignore").to_csv(REPORT_DIR / "M15_STANDALONE_SLEEVE_ABLATION_SUMMARY.csv", index=False)
(pd.concat(_m15_sleeve_logs, ignore_index=True, sort=False) if _m15_sleeve_logs else pd.DataFrame()).to_csv(REPORT_DIR / "M15_STANDALONE_SLEEVE_ABLATION_TRADE_LOG.csv", index=False)
print(f"[M15 SLEEVE] Saved summary & trade log -> {REPORT_DIR / 'M15_STANDALONE_SLEEVE_ABLATION_SUMMARY.csv'}")


print(f"\n=== EXPLORATORY IN-SAMPLE TOP 10 GRID COMBINATIONS (NOT OOS) ===")
top_grid = grid_df.sort_values(["Profit Factor", "Sharpe (trade-level, nonannualized)"], ascending=[False, False]).head(10)
print(top_grid[[
    "SL_ATR", "TP_ATR", "RR_Ratio", "Trades", "Win Rate (%)", "Profit Factor",
    "Net PnL (USD)", "%Net PnL", "Max DD (USD)", "%Max DD",
    "Ann. Sharpe", "Sharpe (trade-level, nonannualized)", "Exit Mix (TP/BE/SL/Time %)"
]].to_string(index=False))

# ============================================================================
# 6. PLOT 2D GRID HEATMAPS + EQUITY CURVE COMPARISON
# ============================================================================
pf_pivot = grid_df.pivot(index="SL_ATR", columns="TP_ATR", values="Profit Factor")
sh_pivot = grid_df.pivot(index="SL_ATR", columns="TP_ATR", values="Sharpe (trade-level, nonannualized)")

fig_heat, _axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
for _ax,_pivot,_title,_cmap in [(_axs[0],pf_pivot,"Profit factor","viridis"),(_axs[1],sh_pivot,"Trade Sharpe (nonannualized)","plasma")]:
    _im=_ax.imshow(_pivot.values,aspect="auto",cmap=_cmap); _ax.set_title(_title)
    _ax.set_xticks(range(len(_pivot.columns)),labels=[str(x) for x in _pivot.columns]); _ax.set_yticks(range(len(_pivot.index)),labels=[str(x) for x in _pivot.index])
    _ax.set_xlabel("TP ATR"); _ax.set_ylabel("SL ATR")
    for _r in range(_pivot.shape[0]):
        for _c in range(_pivot.shape[1]):
            _v=_pivot.iloc[_r,_c]
            if pd.notna(_v): _ax.text(_c,_r,f"{_v:.2f}",ha="center",va="center",fontsize=7)
    fig_heat.colorbar(_im,ax=_ax,fraction=.046,pad=.04)
fig_heat.suptitle("M5 ATR parameter grid"); plt.show(); plt.close(fig_heat)

fig_bt,(_eq,_dd)=plt.subplots(2,1,figsize=(13,7),sharex=True,gridspec_kw={"height_ratios":[2,1]},constrained_layout=True)
curves=[(t1_raw,"1A raw off","#78909C","--"),(t1_raw_be,"1B raw on","#78909C","-"),(t2_ses,"2A London/NY off","#29B6F6","--"),(t2_ses_be,"2B London/NY on","#29B6F6","-"),(t2_london_overlap,"2C overlap off","#26A69A","--"),(t2_london_overlap_be,"2D overlap on","#26A69A","-"),(t3_m15,"3A M15 off","#AB47BC","--"),(t3_m15_be,"3B M15 on","#AB47BC","-"),(t4_asian,"4A Asian off","#FFD54F","--"),(t4_asian_be,"4B Asian on","#FFD54F","-"),(t5_opt_no_be,f"5A {best_sl}/{best_tp} off","#00a152","--"),(t5_opt,f"5B {best_sl}/{best_tp} on","#00a152","-"),(t5_overlap_no_be,f"5C overlap {best_sl}/{best_tp} off","#FF7043","--"),(t5_overlap_be,f"5D overlap {best_sl}/{best_tp} on","#FF7043","-")]
_dyn_colors = ["#1E88E5", "#D81B60", "#000000"]
for (_dtdf, _dlbl), _dcol in zip(_dyn_plot_runs, _dyn_colors):
    curves.append((_dtdf, _dlbl, _dcol, "-"))
for _tdf,_name,_color,_style in curves:
    if _tdf.empty: continue
    _curve=_tdf.attrs.get("equity_curve",pd.DataFrame())
    if _curve.empty: continue
    _curve=_plot_thin(_curve if _name.startswith(("FIXED_","DYN_")) else _curve.loc[_curve["bar_idx"]<RESEARCH_END_IDX])
    if _curve.empty: continue
    _eq.plot(_curve["dt"],_curve["equity_usd"],color=_color,linestyle=_style,lw=.8,label=_name)
    _dd.plot(_curve["dt"],-_curve["drawdown_usd"],color=_color,linestyle=_style,lw=.7)
_eq.set_title("Account equity"); _eq.set_ylabel("USD"); _eq.legend(fontsize=6,ncol=2); _eq.grid(alpha=.2)
_dd.set_title("Peak-to-trough account drawdown"); _dd.set_ylabel("USD"); _dd.grid(alpha=.2)
fig_bt.autofmt_xdate(); plt.show(); plt.close(fig_bt)
```

### Cell 2 Output

```text
[mt5-session] Broker: Valetax Global Limited | Account: 641471534 (ValetaxGlobal-Live3)
[mt5-session] Algo Trading Button: ENABLED
==========================================================================
MT5 GOLD DATA UPDATE (Symbol: XAUUSD.vx)  -  2026-12-12 17:59
==========================================================================
  [ok] XAUUSD.vx  M5   from 2026-12-11 23:50  +223 bars -> 1530824 rows  (XAU_5m_data.csv)
  [ok] XAUUSD.vx  M15  from 2026-12-11 23:45  +78 bars -> 523312 rows  (XAU_15m_data.csv)
  [ok] XAUUSD.vx  H1   from 2026-12-11 23:00  +24 bars -> 58498 rows  (XAUUSD_H1_DATA.csv)
Data refresh complete. Proceeding to load M5/M15/H1 CSVs, plot sessions, and run backtest...

Selected 5 year(s) from M5 CSV: 2021-12-12 22:00:00+00:00 through latest available 2026-12-11 21:50:00+00:00 (359,173 bars).
Chronological Split: Development/WFO = 48m (before 2025-12-11 21:50:00+00:00) | Untouched OOS Holdout = last 12m.
[MARKET HARD LOCKS] Weekend/Fri>=15:30 ET bars locked: 23,943 | Major Holiday bars locked (Mon-Fri): 8,730
Timestamp assumptions: source=UTC; sessions=UTC; M5=bar_open; M15=bar_open; H1=bar_open
Development M5 Dataset: 288,741 bars (2021-12-12 22:00:00+00:00 -> 2025-12-11 21:45:00+00:00); prospective holdout bars currently available=70,432
M15 Regime Filter (loaded from XAU_15m_data.csv, development only): Bullish=45.2% | Bearish=37.2% | Neutral=17.6%

Frozen prospective holdout starts 2025-12-11 21:50:00+00:00; historical simulations stop before it (bar index 288,741).

=== SEPARATE SINGLE-GROUP INDICATOR ABLATIONS (EXPLORATORY FULL SAMPLE) ===
                                Strategy   Indicator group     BE  Trades  Net PnL (USD)  %Net PnL  Max DD (USD)  %Max DD  Profit Factor  Ann. Sharpe  Sharpe (trade-level, nonannualized)
         IND_BASELINE_SL2.0_TP4.0_BE_OFF          BASELINE BE_OFF     820          65.74     13.15        204.56    30.83           1.03         0.15                                 0.30
          IND_BASELINE_SL2.0_TP4.0_BE_ON          BASELINE  BE_ON     824          65.08     13.02        188.91    31.87           1.03         0.15                                 0.31
      IND_ATR_REL_VOL_SL2.0_TP4.0_BE_OFF       ATR_REL_VOL BE_OFF     789          63.64     12.73        190.49    29.20           1.03         0.15                                 0.30
       IND_ATR_REL_VOL_SL2.0_TP4.0_BE_ON       ATR_REL_VOL  BE_ON     793          73.21     14.64        178.95    30.17           1.04         0.18                                 0.36
          IND_ADX_DMI_SL2.0_TP4.0_BE_OFF           ADX_DMI BE_OFF     545         153.24     30.65        184.55    22.11           1.10         0.43                                 0.87
           IND_ADX_DMI_SL2.0_TP4.0_BE_ON           ADX_DMI  BE_ON     548         181.48     36.30        189.67    21.85           1.13         0.53                                 1.06
  IND_ATR_REL_VOL_ADX_SL2.0_TP4.0_BE_OFF   ATR_REL_VOL_ADX BE_OFF     525         176.72     35.34        156.03    18.80           1.13         0.51                                 1.03
   IND_ATR_REL_VOL_ADX_SL2.0_TP4.0_BE_ON   ATR_REL_VOL_ADX  BE_ON     528         208.41     41.68        157.71    18.27           1.16         0.62                                 1.24
IND_DONCHIAN_POSITION_SL2.0_TP4.0_BE_OFF DONCHIAN_POSITION BE_OFF     767          55.02     11.00        186.14    28.96           1.02         0.13                                 0.26
 IND_DONCHIAN_POSITION_SL2.0_TP4.0_BE_ON DONCHIAN_POSITION  BE_ON     770          40.26      8.05        194.59    32.31           1.02         0.10                                 0.20
[TRADE LOG] 41,493 trade rows saved to c:\GoldRegime_X\pipeline_verification_bundle\reports\M5_ABLATION_TRADE_LOG.csv

=== VALETAX 0.01-LOT ACCOUNT RESULTS: PAIRED BREAK-EVEN ABLATIONS ===
Assumptions: USD 500.00; XAUUSD.vx; lot=0.01; exposure=1.00 oz; spread=30 points ($0.30/oz); MIN_ATR_FILTER=$2.10 & MIN_NATR_FILTER=0.10%; leverage=tiered/rollover-adjusted; margin-call=60%; stop-out=30%; commission/slippage=0.
                               Strategy  Trades  Win Rate (%)  Profit Factor  %Net PnL  %Max DD  Net PnL (USD)  Max DD (USD)  Censored Tail Signals  Margin Calls  Margin Stop-Outs  Insolvency Stops  Long Trades  Short Trades  Worst Trade Loss (% Acct)  Worst Trade Intra-DD (% Acct)  Sharpe (trade-level, nonannualized)  Ann. Sharpe  TSL Exits (%) Exit Mix (TP/BE/SL/Time %)
      1A. Unfiltered 24h, 6-bar, BE off    1566         50.00           1.06     41.13    46.47         205.67        253.17                      0             0                 0                 0          753           813                       8.06                          11.99                                 0.75         0.38            0.0                  0/0/0/100
1B. Unfiltered 24h, 6-bar, BE lock-only    1585         52.93           1.01      8.34    45.14          41.70        244.97                      0             0                 0                 0          765           820                       7.07                           8.15                                 0.16         0.08            0.0                   0/8/0/92
           2A. London/NY, 6-bar, BE off    1323         50.04           1.06     34.33    33.04         171.66        188.18                      0             0                 0                 0          628           695                       6.19                           9.21                                 0.71         0.35            0.0                  0/0/0/100
     2B. London/NY, 6-bar, BE lock-only    1338         53.21           1.01      5.48    31.52          27.39        177.69                      0             0                 0                 0          637           701                       7.19                           8.70                                 0.12         0.06            0.0                   0/8/0/92
    2C. London + overlap, 6-bar, BE off    1169         49.79           1.06     27.99    25.47         139.97        195.91                      0             0                 0                 0          557           612                       5.65                           8.10                                 0.63         0.31            0.0                  0/0/0/100
     2D. London + overlap, 6-bar, BE on    1184         53.12           0.99     -2.47    31.33         -12.36        193.02                      0             0                 0                 0          566           618                       7.11                           8.94                                -0.06        -0.03            0.0                   0/9/0/91
 3A. London/NY + M15 + barriers, BE off    1017         45.23           0.98     -8.46    35.21         -42.29        196.61                      0             0                 0                 0          510           507                       3.92                           3.92                                -0.21        -0.10            0.0                 21/0/39/40
  3B. London/NY + M15 + barriers, BE on    1035         51.88           0.97    -14.57    32.39         -72.85        172.02                      0             0                 0                 0          521           514                       4.34                           4.34                                -0.37        -0.18            0.0                18/13/36/32
  4A. + Asian filter + barriers, BE off     845         46.27           1.03     13.46    21.83          67.30        157.09                      0             0                 0                 0          436           409                       3.14                           3.14                                 0.36         0.18            0.0                 22/0/38/40
   4B. + Asian filter + barriers, BE on     860         52.56           1.00      1.12    22.43           5.60        144.80                      0             0                 0                 0          446           414                       3.53                           3.53                                 0.03         0.02            0.0                18/14/35/33
      5A. Grid leader 2.0x/1.5x, BE off     866         56.24           1.03     13.21    18.15          66.04        124.83                      0             0                 0                 0          446           420                       4.13                           4.13                                 0.38         0.19            0.0                 44/0/25/31
       5B. Grid leader 2.0x/1.5x, BE on     886         60.27           1.04     16.31    17.98          81.53        126.82                      0             0                 0                 0          456           430                       4.03                           4.03                                 0.47         0.24            0.0                39/11/23/26
 5C. London + overlap 2.0x/1.5x, BE off     742         56.47           1.04     13.05    24.67          65.27        151.18                      0             0                 0                 0          382           360                       4.29                           4.29                                 0.41         0.20            0.0                 44/0/26/30
  5D. London + overlap 2.0x/1.5x, BE on     762         60.89           1.05     17.23    24.34          86.13        144.72                      0             0                 0                 0          393           369                       4.19                           4.19                                 0.55         0.27            0.0                39/12/24/26

=== DELAYED ATR TRAILING SL COMPARISON (2.0/4.0 ATR; WIDE M5 EXPLORATORY TEST) ===
                                                   Strategy  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Net PnL  Max DD (USD)  %Max DD  TSL Exits (%) Exit Mix (TP/BE/SL/Time %)
       ATR_REL_VOL_ADX LONDON_PLUS_OVERLAP | BE_ON (No TSL)     660         54.70           1.33         1.07         698.96    139.79        279.24    33.36           0.00                  9/8/25/58
ATR_REL_VOL_ADX LONDON_PLUS_OVERLAP | BE_ON + TSL 1.25x ATR     665         54.74           1.28         0.99         605.31    121.06        272.26    36.73          20.90                  6/0/25/48
ATR_REL_VOL_ADX LONDON_PLUS_OVERLAP | BE_ON + TSL 1.35x ATR     664         54.82           1.29         1.01         612.29    122.46        277.44    36.25          19.73                  6/0/25/49
ATR_REL_VOL_ADX LONDON_PLUS_OVERLAP | BE_ON + TSL 1.50x ATR     663         54.75           1.34         1.12         717.25    143.45        281.39    35.19          17.35                  7/0/25/51

=== 5-YEAR ATR-NORMALIZED DYNAMIC RISK SIZING (DD >= 15% HALVES RISK) ===
                                                              Strategy  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Net PnL  Max DD (USD)  %Max DD  Avg Lot  Max Lot
                        ATR_REL_VOL_ADX | FIXED_001_SL2.0_TP2.5_LDN_NY     794         55.16           1.30         1.18         759.32    151.86        286.14    33.40    0.010     0.01
                        ATR_REL_VOL_ADX | FIXED_002_SL2.0_TP2.5_LDN_NY     794         55.16           1.30         1.18        1518.63    303.73        572.27    47.17    0.020     0.02
                        ATR_REL_VOL_ADX | FIXED_003_SL2.0_TP2.5_LDN_NY     794         55.16           1.30         1.18        2277.95    455.59        858.41    54.68    0.030     0.03
                       ATR_REL_VOL_ADX | FIXED_001_SL2.0_TP4.0_OVERLAP     660         54.70           1.33         1.07         698.96    139.79        279.24    33.36    0.010     0.01
                       ATR_REL_VOL_ADX | FIXED_002_SL2.0_TP4.0_OVERLAP     660         54.70           1.33         1.07        1397.92    279.58        558.49    47.56    0.020     0.02
                       ATR_REL_VOL_ADX | FIXED_003_SL2.0_TP4.0_OVERLAP     660         54.70           1.33         1.07        2096.88    419.38        837.73    55.43    0.030     0.03
                  ATR_REL_VOL_ADX | FIXED_001_DUAL_HYBRID_40_25_TSL150     791         55.25           1.35         1.26         884.20    176.84        274.72    33.10    0.010     0.01
                  ATR_REL_VOL_ADX | FIXED_002_DUAL_HYBRID_40_25_TSL150     791         55.25           1.35         1.26        1768.39    353.68        549.43    47.36    0.020     0.02
                  ATR_REL_VOL_ADX | FIXED_003_DUAL_HYBRID_40_25_TSL150     791         55.25           1.35         1.26        2652.59    530.52        824.15    55.30    0.030     0.03
               ATR_REL_VOL_ADX | FIXED_001_DUAL_HYBRID_H1_TREND_TSL150     482         58.30           1.56         1.45         816.74    163.35        146.28    17.10    0.010     0.01
               ATR_REL_VOL_ADX | FIXED_002_DUAL_HYBRID_H1_TREND_TSL150     482         58.30           1.56         1.45        1633.49    326.70        292.56    24.17    0.020     0.02
               ATR_REL_VOL_ADX | FIXED_003_DUAL_HYBRID_H1_TREND_TSL150     482         58.30           1.56         1.45        2450.23    490.05        438.84    28.02    0.030     0.03
         ATR_REL_VOL_ADX | DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150     482         58.30           1.53         1.52        1019.19    203.84        146.28    15.45    0.015     0.03
           ATR_REL_VOL_ADX | FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150     830         54.34           1.26         1.05         746.74    149.35        192.65    23.11    0.010     0.01
           ATR_REL_VOL_ADX | FIXED_002_DUAL_HYBRID_ORB_H1_TREND_TSL150     830         54.34           1.26         1.05        1493.47    298.69        385.29    33.00    0.020     0.02
           ATR_REL_VOL_ADX | FIXED_003_DUAL_HYBRID_ORB_H1_TREND_TSL150     830         54.34           1.26         1.05        2240.21    448.04        577.94    38.50    0.030     0.03
     ATR_REL_VOL_ADX | DYN_2.0PCT_DD15_DUAL_HYBRID_ORB_H1_TREND_TSL150     830         54.34           1.23         1.02         859.96    171.99        192.65    22.63    0.014     0.03
      ATR_REL_VOL_ADX | FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150     778         53.08           1.32         1.21         905.25    181.05        382.76    43.33    0.010     0.01
      ATR_REL_VOL_ADX | FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150     778         53.08           1.32         1.21        1810.50    362.10        765.52    60.43    0.020     0.02
      ATR_REL_VOL_ADX | FIXED_003_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150     778         53.08           1.32         1.21        2715.76    543.15       1148.28    69.59    0.030     0.03
ATR_REL_VOL_ADX | DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150     778         53.08           1.28         1.16        1007.47    201.49        382.76    42.44    0.014     0.03
                  ATR_REL_VOL_ADX | DYN_1.5PCT_DD15_SL2.0_TP2.5_LDN_NY     794         55.16           1.30         1.21         788.33    157.67        286.14    32.58    0.010     0.02
                  ATR_REL_VOL_ADX | DYN_2.0PCT_DD15_SL2.0_TP2.5_LDN_NY     794         55.16           1.29         1.24         971.01    194.20        286.14    29.79    0.015     0.03
                 ATR_REL_VOL_ADX | DYN_2.0PCT_DD15_SL2.0_TP4.0_OVERLAP     660         54.70           1.32         1.10         818.84    163.77        279.24    32.24    0.013     0.03
          ATR_REL_VOL_ADX | DYN_2.0PCT_DD15_SL2.0_TP4.0_OVERLAP_TSL150     663         54.75           1.33         1.18         864.21    172.84        281.39    32.79    0.014     0.03

=== YEAR-BY-YEAR BREAKDOWN (ATR_REL_VOL_ADX | DYN_2.0PCT_DD15_SL2.0_TP4.0_OVERLAP) ===
      Trades  Avg_Lot  Med_ATR  Net_PnL_USD  End_Balance  Net_PF
Year                                                            
2021       1     0.02     2.11        -3.56       496.44    0.00
2022     122     0.01     2.57       121.65       618.09    1.41
2023      84     0.02     2.65       132.92       751.02    1.56
2024     129     0.02     3.15      -102.45       648.57    0.78
2025     132     0.01     4.88        95.99       744.56    1.20
2026     192     0.01     7.46       574.28      1318.84    1.53

=== M15 MEAN-REVERSION / LIQUIDITY-SWEEP COMPLEMENTARY MODULE ABLATIONS (5-YEAR + YEARLY) ===
                                   Strategy  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Max DD  2022_PnL  2023_PnL  2024_PnL  2025_PnL  2026_PnL
   M15_SWEEP_ONLY_LDN_NY_SL2.0_TP2.5_BE_OFF     348         41.38           0.65        -1.46        -500.00   100.00    -96.11    -42.63    -26.73    -94.46   -238.44
   M15_SWEEP_ONLY_LDN_NY_SL2.0_TP2.5_TSL150     348         44.25           0.63        -1.53        -500.00   100.00    -90.86    -43.83    -40.57   -127.07   -196.05
          M5_ONLY_LDN_NY_SL2.0_TP2.5_TSL150     795         55.22           1.30         1.21         779.20    33.27     95.74     54.98     38.48     46.62    551.14
M5_PLUS_M15_SWEEP_LDN_NY_SL2.0_TP2.5_TSL150    1155         50.82           1.04         0.20         155.84    87.73     -4.97     11.46    -63.61    -92.20    314.55
           M5_ONLY_DUAL_HYBRID_40_25_TSL150     791         55.25           1.35         1.26         884.20    33.10     82.71     50.33     32.36     45.37    681.18
 M5_PLUS_M15_SWEEP_DUAL_HYBRID_40_25_TSL150    1140         50.88           1.05         0.26         218.97    91.82    -17.95     21.29    -75.58   -107.49    408.09

=== 2022-2024 REMEDY ABLATIONS: H1 TREND, BLEED-HOUR FILTER, ADAPTIVE TP, ORB & M15 SQUEEZE (5-YEAR + YEARLY) ===
                               Strategy  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Max DD  2022_PnL  2023_PnL  2024_PnL  2022_24_Sum  2025_PnL  2026_PnL
  0_CONTROL_M5_DUAL_HYBRID_40_25_TSL150     791         55.25           1.35         1.26         884.20    33.10     82.71     50.33     32.36       165.40     45.37    681.18
              1_M5_PLUS_H1_TREND_FILTER     482         58.30           1.56         1.45         816.74    17.10    133.93     28.41     48.22       210.56     99.88    514.06
            2A_M5_NO_12H_16H_LONDON_FIX     675         56.00           1.41         1.36         870.74    30.23     44.41     44.52     -7.22        81.71      1.41    795.37
    2B_M5_ADAPTIVE_TP2.5_LOW_ATR_HOLD18     778         53.08           1.32         1.21         905.25    43.33     63.57     78.78     44.60       186.95     10.19    716.50
         2C_M5_NO_12H_16H_PLUS_H1_TREND     404         58.91           1.62         1.44         743.14    16.87     94.83     14.43     11.74       121.00    108.58    521.33
  3A_ORB_ONLY_LDN_NY_SL2.0_TP3.0_TSL150     758         50.53           1.03         0.13          88.51    66.14    -59.87     32.86    -48.33       -75.34     40.22    120.53
      3B_M5_PLUS_ORB_DUAL_HYBRID_TSL150    1327         53.35           1.20         1.03         925.32    45.65     44.50    123.44    -40.64       127.30    132.31    670.38
    3C_M5_PLUS_ORB_PLUS_H1_TREND_TSL150     830         54.34           1.26         1.05         746.74    23.11    125.03     46.07      7.69       178.79    112.89    459.73
 4A_SQUEEZE_ONLY_M15_SL2.0_TP3.0_TSL150     300         46.67           0.93        -0.19         -92.10    51.45     -2.66      9.03    -14.84        -8.47    -67.07    -19.66
  4B_M5_PLUS_SQUEEZE_DUAL_HYBRID_TSL150    1019         53.39           1.21         0.92         763.62    38.30     82.70     53.80     51.68       188.18    -40.55    620.65
4C_M5_PLUS_SQUEEZE_PLUS_H1_TREND_TSL150     622         55.63           1.36         1.19         765.04    16.96    136.11     13.03     29.96       179.10     71.11    519.49
    5_COMBO_M5_ORB_H1_NO12_16_ADAP_TP25     736         54.48           1.30         1.17         841.88    28.43     47.88     79.42     10.95       138.25    103.55    605.01

[M15 SLEEVE SYNERGY] M5_3C Raw MaxGap=22d -> Combined Portfolio MaxGap=20d (Best M15 Sleeve: M15_DONCH20_H1_TREND_SL1.5_TP3.0_TSL150)

=== STANDALONE M15 DONCHIAN TREND-CONTINUATION SLEEVE ABLATIONS (5-YEAR + YEARLY + MaxGap) ===
                                                    Strategy  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Max DD  MaxGap(d)  2022_PnL  2023_PnL  2024_PnL  2022_24_Sum  2025_PnL  2026_PnL
                              M15_DONCH12_SL1.5_TP3.0_TSL150    1093         49.95           0.86        -0.89        -500.00   100.00         14     13.58     99.61   -168.08       -54.89   -252.98   -190.70
                     M15_DONCH12_H1_TREND_SL1.5_TP3.0_TSL150     920         49.89           0.98        -0.10         -85.05    77.35         20    -10.80     52.79    -71.91       -29.92   -197.86    137.68
                              M15_DONCH20_SL1.5_TP3.0_TSL150    1042         49.33           0.86        -0.87        -500.00   100.00         14    -52.60     82.10   -148.54      -119.04   -197.21   -183.41
                     M15_DONCH20_H1_TREND_SL1.5_TP3.0_TSL150     856         49.88           1.06         0.24         211.17    58.49         20    -29.95     56.89    -85.07       -58.13    -90.40    353.43
                     M15_DONCH12_H1_TREND_SL2.0_TP4.0_TSL150     679         48.60           0.84        -0.81        -500.00   100.00         20      0.23     31.87   -112.15       -80.05   -183.47   -243.95
PORTFOLIO_M5_3C_PLUS_M15_DONCH20_H1_TREND_SL1.5_TP3.0_TSL150    1686         52.08           1.14         0.85         957.91    35.94         20     95.07    102.96    -77.38       120.65     22.49    813.15
[M15 SLEEVE] Saved summary & trade log -> c:\GoldRegime_X\pipeline_verification_bundle\reports\M15_STANDALONE_SLEEVE_ABLATION_SUMMARY.csv

=== EXPLORATORY IN-SAMPLE TOP 10 GRID COMBINATIONS (NOT OOS) ===
 SL_ATR  TP_ATR  RR_Ratio  Trades  Win Rate (%)  Profit Factor  Net PnL (USD)  %Net PnL  Max DD (USD)  %Max DD  Ann. Sharpe  Sharpe (trade-level, nonannualized) Exit Mix (TP/BE/SL/Time %)
   2.00     1.5      0.75     886         60.27           1.04          81.53     16.31        126.82    17.98         0.24                                 0.47                39/11/23/26
   2.00     2.0      1.00     848         55.07           1.04          81.43     16.29        132.81    22.56         0.22                                 0.44                 27/8/26/39
   2.00     2.5      1.25     835         51.74           1.04          82.78     16.56        156.26    25.71         0.21                                 0.42                 21/4/27/48
   2.00     3.0      1.50     833         51.62           1.04          84.93     16.99        168.68    27.66         0.21                                 0.42                 15/6/27/52
   2.00     4.0      2.00     824         51.58           1.03          65.08     13.02        188.91    31.87         0.15                                 0.31                  8/8/27/57
   1.75     3.0      1.71     844         51.42           1.02          51.49     10.30        162.48    27.36         0.13                                 0.26                 14/9/31/45
   2.00     3.5      1.75     827         51.51           1.02          50.52     10.10        192.38    32.76         0.12                                 0.25                 10/7/27/55
   1.75     2.5      1.43     846         51.42           1.02          37.81      7.56        147.35    25.67         0.10                                 0.20                 20/7/31/41
   1.75     4.0      2.29     834         51.44           1.02          40.45      8.09        187.54    31.73         0.10                                 0.20                 8/11/31/50
   1.50     2.0      1.33     866         52.54           1.02          30.85      6.17        102.96    17.31         0.09                                 0.18                26/10/35/29
```

---
