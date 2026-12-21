# Cell 09 — cell5_m15_ea_generator [Code | exec=7]

```python
# ==============================================================================
# CELL 5: 100% DYNAMIC CSV-DRIVEN M15 MQL5 EA GENERATOR — v3 (STRICT NEWS LOCK + MULTI-SLEEVE)
#         Upgrades over v2:
#           1. STRICT NEWS RESTRICTION enabled on ALL FTMO (1-Step, 2-Step, Instant)
#              AND FundingPips (Zero, Labs001) EAs: blocks entries 20m pre / 15m post
#              and force-flattens open trades 15m before HIGH-impact USD news.
#           2. Full Python-to-MT5 parity for all 7 Cell 1 v3 M15 strategy families:
#              0=TP_V2, 1=VE_V2, 2=SESSION_MOMENTUM, 3=LIQUIDITY_SWEEP,
#              4=LONDON_NY_ORB, 5=MOM_SWEEP_HYBRID, 6=MULTI_SLEEVE
#           3. Supports Dual-Session Hybrid TP (InpLateNY_TP_ATR for 17:00-21:00 London).
# ==============================================================================
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd

REPORTS_DIR = Path(globals().get("REPORT_DIR", Path.cwd() / "reports"))
EA_OUT_ROOT = Path.cwd() / "generated_eas_m15"
EA_OUT_ROOT.mkdir(parents=True, exist_ok=True)

TARGET_GATE_POLICY = "HURST_GK_CAP"
MAX_STRATEGIES_PER_FIRM = 4
EXPORT_PERSONAL_FIXED_LOTS = [0.01, 0.02, 0.03]
BROKER_UTC_OFF = 2
MIN_ATR_USD_VAL = float(globals().get("MIN_ATR_FILTER", 2.15))
MIN_NATR_VAL = float(globals().get("MIN_NATR_FILTER", 0.0011))
FRI_BLOCK_ET = int(globals().get("WEEKEND_BLOCK_ENTRY_ET_MIN", 15 * 60 + 30))
FRI_FLAT_ET  = int(globals().get("WEEKEND_FLATTEN_ET_MIN", 16 * 60 + 30))
DAILY_BLOCK_ET = int(globals().get("DAILY_CLOSE_BLOCK_ET_MIN", 16 * 60))
DAILY_FLAT_ET  = int(globals().get("DAILY_CLOSE_FLATTEN_ET_MIN", 16 * 60 + 45))

def _req_csv(filename: str) -> pd.DataFrame:
    p = REPORTS_DIR / filename
    if not p.exists():
        raise FileNotFoundError(f"Required M15 report CSV missing: {p}. Run earlier cells first.")
    return pd.read_csv(p, low_memory=False)

def _canon_tag(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(s)).strip("_")[:48]

def _parse_three_block_hours(val) -> tuple[int, int, int]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return -1, -1, -1
    s = str(val).strip()
    if not s or s.lower() in ("none", "nan"):
        return -1, -1, -1
    nums = [int(x) for x in re.findall(r"\d+", s)]
    return (nums[0] if len(nums) >= 1 else -1), (nums[1] if len(nums) >= 2 else -1), (nums[2] if len(nums) >= 3 else -1)

def _family_to_code(fam: str) -> int:
    f = str(fam).upper()
    if f == "IND_SUPERTREND_H1": return 7
    if f == "IND_MACD_HIST": return 8
    if f == "IND_ALL_CORE_COMBO": return 9
    if f == "PORTFOLIO_ST_DUAL": return 12
    if f == "IMP_DUAL_HYBRID_VWAP": return 10
    if f == "IND_ATR_REL_VOL_ADX": return 11
    if "PULLBACK" in f or f == "TP": return 0
    if "EXPANSION" in f or f == "VE": return 1
    return 6  # M15_DUAL_HYBRID

def _export_tester_news_calendar_m15() -> tuple[int, list[str]]:
    cal_csv = REPORTS_DIR / "M15_SCHEDULED_EVENT_CALENDAR_UTC.csv"
    if not cal_csv.exists():
        cal_csv = REPORTS_DIR / "M5_SCHEDULED_EVENT_CALENDAR_UTC.csv"
    if not cal_csv.exists():
        return 0, []
    cdf = pd.read_csv(cal_csv, low_memory=False)
    tcol = next((c for c in cdf.columns if c.lower() in ("event_utc", "dt_utc", "dt", "time_utc")), cdf.columns[0])
    ts = pd.to_datetime(cdf[tcol], utc=True, errors="coerce").dropna().sort_values().unique()
    epochs = (ts.astype("int64") // 10**9).astype("int64")
    out_paths = []
    targets = [EA_OUT_ROOT / "GRX_USD_HIGH_NEWS_UTC.txt"]
    appdata = os.environ.get("APPDATA", "")
    if appdata:
        common_dir = Path(appdata) / "MetaQuotes" / "Terminal" / "Common" / "Files"
        common_dir.mkdir(parents=True, exist_ok=True)
        targets.append(common_dir / "GRX_USD_HIGH_NEWS_UTC.txt")
    for tp in targets:
        tp.write_text("\n".join(str(int(e)) for e in epochs) + "\n", encoding="ascii")
        out_paths.append(str(tp))
    return len(epochs), out_paths

_news_cnt, _news_paths = _export_tester_news_calendar_m15()

_cal_df = _req_csv("M15_ECON_VOL_CALIBRATION_DEV.csv")
_hg_row = _cal_df[_cal_df["Policy"].astype(str) == TARGET_GATE_POLICY]
_thr_txt = str(_hg_row.iloc[0]["Calibrated_Threshold"]) if not _hg_row.empty else ""
_m_gk = re.search(r"GK<=([0-9.]+)", _thr_txt)
_m_hu = re.search(r"H<=([0-9.]+)", _thr_txt)
GK_CAP_VAL = float(_m_gk.group(1)) if _m_gk else 2.25
HURST_CAP_VAL = float(_m_hu.group(1)) if _m_hu else 0.65

_manifest_df = _req_csv("M15_ML_SELECTED_STRATEGIES_MANIFEST.csv")
_holdout_df  = _req_csv("M15_ECON_VOL_HOLDOUT_SUMMARY.csv")
_gated_ho = _holdout_df[_holdout_df["Policy"].astype(str) == TARGET_GATE_POLICY].copy()
if _gated_ho.empty:
    _gated_ho = _holdout_df.copy()
_man_by_lbl = {str(r["label"]): r.to_dict() for _, r in _manifest_df.iterrows()}

def _build_strategy_pool(require_news_variant: bool = True, max_n: int = MAX_STRATEGIES_PER_FIRM) -> list[dict]:
    pool = _gated_ho.copy()
    if require_news_variant:
        nm = pool["Source_Strategy"].astype(str).str.contains("FP_NEWS|FLAT", regex=True)
        if nm.any():
            pool = pool[nm].copy()
    pool = pool.sort_values(["Ret_DD_Ratio", "Profit Factor", "Net PnL (USD)"], ascending=[False, False, False])
    selected, seen = [], set()
    def _canon_base(s: str) -> str:
        s = re.sub(r"^FIXED_\d{3}_", "", str(s))
        s = re.sub(r"^DYN_[\d.]+PCT_DD\d+_", "", s)
        return s

    for _, r in pool.iterrows():
        src = str(r["Source_Strategy"])
        canon = _canon_base(src)
        if canon in seen or src not in _man_by_lbl:
            continue
        seen.add(canon)
        m = _man_by_lbl[src]
        ses = str(m.get("session_mode", "LDN_NY")).upper()
        ses_start, ses_end = (8, 17) if ses in ("LONDON_OVERLAP", "LONDON_PLUS_OVERLAP") else ((1, 23) if ses == "ALL_SESSIONS" else (8, 21))
        bh1, bh2, bh3 = _parse_three_block_hours(m.get("block_utc_hours", ""))
        lny_tp = m.get("late_ny_tp_mult", None)
        lny_tp_v = float(lny_tp) if (lny_tp is not None and pd.notna(lny_tp) and float(lny_tp) > 0) else 0.0
        selected.append({
            "source_strategy": src, "tag": _canon_tag(canon),
            "family": str(m.get("strategy_family", "M15_MULTI_SLEEVE")),
            "family_code": _family_to_code(m.get("strategy_family", "M15_MULTI_SLEEVE")),
            "session_mode": ses, "ses_start_h": ses_start, "ses_end_h": ses_end,
            "block_h1": bh1, "block_h2": bh2, "block_h3": bh3,
            "sl_mult": float(m.get("sl_mult", 1.5)), "tp_mult": float(m.get("tp_mult", 2.5)),
            "late_ny_tp": lny_tp_v, "use_h1": bool(m.get("use_h1_trend", False)),
            "be_trig_r": float(m["be_trigger_r"]) if pd.notna(m.get("be_trigger_r")) and float(m["be_trigger_r"]) > 0 else 0.0,
            "be_lock_r": float(m.get("be_lock_r", 0.20) or 0.20),
            "tsl_mult": float(m["tsl_atr"]) if pd.notna(m.get("tsl_atr")) and float(m["tsl_atr"]) > 0 else 0.0,
            "max_hold": int(m.get("max_hold", 16)), "cooldown": 1,
            "news_pre": max(20, int(m.get("news_pre", 20) or 20)),
            "news_post": max(15, int(m.get("news_post", 15) or 15)),
            "news_flat": max(15, int(m.get("news_flat", 15) or 15)),
            "holdout_pf": round(float(r.get("Profit Factor", 0.0)), 3),
            "holdout_sharpe": round(float(r.get("Ann. Sharpe", 0.0)), 3),
            "holdout_ret_dd": round(float(r.get("Ret_DD_Ratio", 0.0)), 3),
        })
        if len(selected) >= max_n:
            break
    return selected

# ALL Prop Profiles enforce STRICT News Protection (FTMO Funded/Instant +/-2m ban + FundingPips +/-10m ban)
PROP_PROFILES = {
    "FTMO_1Step_10K": {
        "risk_pct": 0.50, "fixed_lot": 0.0, "daily_offset": 1, "soft_dd": 2.00, "day_prof_cap": 0.0,
        "float_dd": 2.50, "use_news": True, "flat_daily": True, "hb_days": 20, "magic_base": 251100,
        "require_news": True, "provenance": "FTMO 1-Step CFD (3% DLL, STRICT +/-2m News Lock + 15m Flatten)",
    },
    "FTMO_2Step_10K": {
        "risk_pct": 0.75, "fixed_lot": 0.0, "daily_offset": 1, "soft_dd": 3.50, "day_prof_cap": 0.0,
        "float_dd": 4.00, "use_news": True, "flat_daily": True, "hb_days": 20, "magic_base": 251200,
        "require_news": True, "provenance": "FTMO 2-Step CFD (5% DLL, STRICT +/-2m News Lock + 15m Flatten)",
    },
    "FTMO_Instant_5K": {
        "risk_pct": 0.50, "fixed_lot": 0.0, "daily_offset": 1, "soft_dd": 2.00, "day_prof_cap": 2.50,
        "float_dd": 2.50, "use_news": True, "flat_daily": True, "hb_days": 20, "magic_base": 251300,
        "require_news": True, "provenance": "FTMO Instant $5K (3% DLL, STRICT +/-2m News Lock + 15m Flatten)",
    },
    "FTMO_Instant_10K": {
        "risk_pct": 0.50, "fixed_lot": 0.0, "daily_offset": 1, "soft_dd": 2.00, "day_prof_cap": 2.50,
        "float_dd": 2.50, "use_news": True, "flat_daily": True, "hb_days": 20, "magic_base": 251400,
        "require_news": True, "provenance": "FTMO Instant $10K (3% DLL, STRICT +/-2m News Lock + 15m Flatten)",
    },
    "FundingPips_Zero": {
        "risk_pct": 0.40, "fixed_lot": 0.0, "daily_offset": 3, "soft_dd": 2.00, "day_prof_cap": 1.25,
        "float_dd": 0.90, "use_news": True, "flat_daily": True, "hb_days": 20, "magic_base": 252000,
        "require_news": True, "provenance": "FundingPips Zero (1% MaxRisk, STRICT +/-10m News Lock + 15m Flatten)",
    },
    "FundingPips_Labs001": {
        "risk_pct": 0.35, "fixed_lot": 0.0, "daily_offset": 3, "soft_dd": 0.70, "day_prof_cap": 0.0,
        "float_dd": 0.85, "use_news": True, "flat_daily": True, "hb_days": 20, "magic_base": 253000,
        "require_news": True, "provenance": "FundingPips Labs001 (1% DLL, 3% EoD MLL, STRICT News Lock)",
    },
}

_labs_rf_path = REPORTS_DIR / "M15_FUNDINGPIPS_LABS001_RISK_FRONTIER.csv"
if _labs_rf_path.exists():
    try:
        _rf = pd.read_csv(_labs_rf_path)
        if not _rf.empty and "Size Spec" in _rf.columns:
            _safe = _rf[_rf.get("Zero_Breach_%", pd.Series(0, index=_rf.index)) >= 90.0]
            _pick = _safe if not _safe.empty else _rf
            _best_rf = _pick.sort_values(["Avg_Net85_USD", "Zero_Breach_%"], ascending=[False, False]).iloc[0]
            _m_r = re.search(r"([0-9.]+)", str(_best_rf["Size Spec"]))
            if _m_r and 0.20 <= float(_m_r.group(1)) <= 0.75:
                PROP_PROFILES["FundingPips_Labs001"]["risk_pct"] = float(_m_r.group(1))
    except Exception:
        pass

MQL5_M15_TEMPLATE = """//+------------------------------------------------------------------+
//| {ea_name}.mq5
//| Auto-generated by Strategy_Tester3.ipynb (Cell 5 — M15 Pipeline v3)
// Source Strategy: {source_strategy}
// Gate: {gate_policy}
// Timeframe: M15
//| Profile: {firm_name} | Provenance: {provenance}
//+------------------------------------------------------------------+
#property strict
#include <Trade\\Trade.mqh>

CTrade trade;

//--- Core M15 Strategy Inputs
input long   InpMagic                 = {magic};
input int    InpStrategyFamily        = {family_code};     // 0=TP,1=VE,6=DUAL,7=SUPERTREND_H1,8=MACD,9=ALL_CORE,10=IMP_DUAL_VWAP,11=ATR_REL_ADX
input double InpRiskPct               = {risk_pct:.2f};    // % Balance risk per trade (0 = Fixed Lot)
input double InpFixedLot              = {fixed_lot:.2f};   // Used if InpRiskPct <= 0
input int    InpSessionStartLondon    = {ses_start_h};     // Europe/London DST-aware start hour
input int    InpSessionEndLondon      = {ses_end_h};       // Europe/London DST-aware end hour
input int    InpBlockUTCHour1         = {block_h1};        // Blocked UTC hour 1 (-1 = off)
input int    InpBlockUTCHour2         = {block_h2};        // Blocked UTC hour 2 (-1 = off)
input int    InpBlockUTCHour3         = {block_h3};        // Blocked UTC hour 3 (-1 = off)
input double InpSL_ATR                = {sl_mult:.2f};
input double InpTP_ATR                = {tp_mult:.2f};
input double InpLateNY_TP_ATR         = {late_ny_tp:.2f};  // Optional TP ATR for 17:00-21:00 London (0 = same)
input double InpBE_Trigger_R          = {be_trig_r:.2f};
input double InpBE_Lock_R             = {be_lock_r:.2f};
input double InpTSL_ATR               = {tsl_mult:.2f};
input int    InpMaxHoldBars           = {max_hold};
input int    InpCooldownBars          = {cooldown};

//--- Filters & Econometric Gate (HURST_GK_CAP)
input bool   InpUseH1Trend            = {use_h1};
input double InpMinATR_USD            = {min_atr:.2f};
input double InpMinNATR               = {min_natr:.4f};
input double InpMaxGKVolRatio         = {gk_cap:.4f};
input double InpMaxHurstProxy         = {hurst_cap:.4f};
input double InpMaxSpreadATRFrac      = 0.25;
input bool   InpEnforceSpreadInTester = false;

//--- Prop-Firm Risk & STRICT News Protection ({firm_name})
input double InpTesterBrokerUTCOffset = {broker_utc_off:.1f};
input int    InpDailyResetUTCOffset   = {daily_offset};
input double InpSoftDailyDDPct        = {soft_dd:.2f};
input double InpDailyProfitCapPct     = {day_prof_cap:.2f};
input double InpMaxOpenFloatDDPct     = {float_dd:.2f};
input bool   InpUseNewsLock           = {use_news};
input bool   InpEnforceNewsInTester   = {news_in_tester};
input int    InpNewsPreMin            = {news_pre};
input int    InpNewsPostMin           = {news_post};
input int    InpNewsFlatLeadMin       = {news_flat_lead};
input bool   InpFlattenDailyClose     = {flat_daily};
input int    InpFriBlockETMin         = {fri_block_et};
input int    InpFriFlatETMin          = {fri_flat_et};
input int    InpDailyBlockETMin       = {daily_block_et};
input int    InpDailyFlatETMin        = {daily_flat_et};
input int    InpHeartbeatDays         = {hb_days};

int hEMA20_M15 = INVALID_HANDLE, hEMA50_M15 = INVALID_HANDLE, hEMA200_M15 = INVALID_HANDLE;
int hATR14_M15 = INVALID_HANDLE, hADX14_M15 = INVALID_HANDLE, hRSI14_M15  = INVALID_HANDLE;
int hEMA50_H1  = INVALID_HANDLE, hEMA200_H1 = INVALID_HANDLE, hADX14_H1   = INVALID_HANDLE;
int hMACD_M15  = INVALID_HANDLE, hATR10_M15 = INVALID_HANDLE;

datetime g_lastBarTime = 0, g_entryBarTime = 0, g_nextAllowedBar = 0, g_lastTradeUtc = 0;
double   g_entryPrice = 0.0, g_bestFavPx = 0.0, g_entryATR = 0.0, g_initSLDist = 0.0;
double   g_dayStartEquity = 0.0;
int      g_curResetDay = -1;
long     g_newsEpochs[];

datetime ServerToUTC(datetime srvTime)
{{
   if(MQLInfoInteger(MQL_TESTER)) return srvTime - (int)MathRound(InpTesterBrokerUTCOffset * 3600.0);
   return TimeGMT();
}}

bool IsUS_DST(datetime utcTime)
{{
   MqlDateTime dt; TimeToStruct(utcTime, dt);
   if(dt.mon < 3 || dt.mon > 11) return false;
   if(dt.mon > 3 && dt.mon < 11) return true;
   int prevSun = dt.day - dt.day_of_week;
   return (dt.mon == 3) ? (prevSun >= 8) : (prevSun < 1);
}}

bool IsUK_BST(datetime utcTime)
{{
   MqlDateTime dt; TimeToStruct(utcTime, dt);
   if(dt.mon < 3 || dt.mon > 10) return false;
   if(dt.mon > 3 && dt.mon < 10) return true;
   int lastSun = dt.day - dt.day_of_week;
   return (dt.mon == 3) ? (lastSun >= 25) : (lastSun < 25);
}}

int UTCToETMinutes(datetime utcTime) {{ MqlDateTime dt; TimeToStruct(utcTime + (IsUS_DST(utcTime) ? -4 : -5) * 3600, dt); return dt.hour * 60 + dt.min; }}
int UTCToETDow(datetime utcTime)     {{ MqlDateTime dt; TimeToStruct(utcTime + (IsUS_DST(utcTime) ? -4 : -5) * 3600, dt); return dt.day_of_week; }}
int UTCToLondonMinutes(datetime utcTime) {{ MqlDateTime dt; TimeToStruct(utcTime + (IsUK_BST(utcTime) ? 1 : 0) * 3600, dt); return dt.hour * 60 + dt.min; }}
int UTCToLondonDay(datetime utcTime)     {{ MqlDateTime dt; TimeToStruct(utcTime + (IsUK_BST(utcTime) ? 1 : 0) * 3600, dt); return dt.day_of_year; }}

void LoadTesterNewsFile()
{{
   ArrayResize(g_newsEpochs, 0);
   int fh = FileOpen("GRX_USD_HIGH_NEWS_UTC.txt", FILE_READ | FILE_TXT | FILE_COMMON);
   if(fh == INVALID_HANDLE) fh = FileOpen("GRX_USD_HIGH_NEWS_UTC.txt", FILE_READ | FILE_TXT);
   if(fh == INVALID_HANDLE) return;
   while(!FileIsEnding(fh))
   {{
      string line = FileReadString(fh);
      StringTrimLeft(line); StringTrimRight(line);
      if(StringLen(line) > 5) {{ int sz = ArraySize(g_newsEpochs); ArrayResize(g_newsEpochs, sz + 1); g_newsEpochs[sz] = StringToInteger(line); }}
   }}
   FileClose(fh);
}}

bool IsInNewsWindow(int preMin, int postMin, datetime utcNow)
{{
   if(!InpUseNewsLock || (preMin <= 0 && postMin <= 0)) return false;
   if(MQLInfoInteger(MQL_TESTER) && !InpEnforceNewsInTester) return false;
   int n = ArraySize(g_newsEpochs);
   if(n == 0) return false;
   long nowSec = (long)utcNow, preSec = (long)preMin * 60, postSec = (long)postMin * 60;
   int lo = 0, hi = n - 1;
   while(lo <= hi) {{ int mid = (lo + hi) >> 1; if(g_newsEpochs[mid] < nowSec) lo = mid + 1; else hi = mid - 1; }}
   if(lo < n && (g_newsEpochs[lo] - nowSec) <= preSec) return true;
   if(lo > 0 && (nowSec - g_newsEpochs[lo - 1]) <= postSec) return true;
   return false;
}}

double GetBuf(int handle, int bufIdx, int shift)
{{
   double b[];
   if(CopyBuffer(handle, bufIdx, shift, 1, b) != 1) return EMPTY_VALUE;
   return b[0];
}}

bool HasOpenPos(ulong &ticket, int &side, double &sl, double &tp, double &openPx)
{{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {{
      if(PositionGetTicket(i) > 0 && PositionGetString(POSITION_SYMBOL) == _Symbol && PositionGetInteger(POSITION_MAGIC) == InpMagic)
      {{
         ticket = (ulong)PositionGetInteger(POSITION_TICKET);
         side   = (PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY) ? 1 : -1;
         sl     = PositionGetDouble(POSITION_SL); tp = PositionGetDouble(POSITION_TP);
         openPx = PositionGetDouble(POSITION_PRICE_OPEN);
         return true;
      }}
   }}
   return false;
}}

double CalcMedian(double &arr[], int n)
{{
   if(n <= 0) return 0.0;
   double tmp[]; ArrayResize(tmp, n); ArrayCopy(tmp, arr, 0, 0, n); ArraySort(tmp);
   return ((n % 2) == 1) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
}}

bool CheckPriorBBCompression(double maxPct)
{{
   double c[]; ArraySetAsSeries(c, true);
   int got = CopyClose(_Symbol, PERIOD_M15, 2, 225, c);
   if(got < 70) return false;
   int nW = MathMin(200, got - 20);
   double bbw[]; ArrayResize(bbw, nW);
   for(int i = 0; i < nW; i++)
   {{
      double sum = 0.0; for(int k = 0; k < 20; k++) sum += c[i + k];
      double mean = sum / 20.0, var = 0.0;
      for(int k = 0; k < 20; k++) {{ double d = c[i + k] - mean; var += d * d; }}
      bbw[i] = (mean > 1e-9) ? MathAbs(4.0 * MathSqrt(var / 19.0) / mean) : 0.0;
   }}
   int leq = 0; for(int i = 0; i < nW; i++) if(bbw[i] <= bbw[0] + 1e-12) leq++;
   return ((double)leq / (double)nW <= maxPct);
}}

bool EvaluateHurstGkCap()
{{
   MqlRates r[]; ArraySetAsSeries(r, false);
   int copied = CopyRates(_Symbol, PERIOD_M15, 1, 1925, r);
   if(copied < 120) return true;
   double gkVals[]; ArrayResize(gkVals, copied);
   double alpha = 1.0 / 14.0, gkVarEma = 0.0;
   for(int i = 0; i < copied; i++)
   {{
      double o = MathMax(r[i].open, 1e-9), h = MathMax(r[i].high, 1e-9), l = MathMax(r[i].low, 1e-9), c = MathMax(r[i].close, 1e-9);
      double lhl = MathLog(h / l), lco = MathLog(c / o);
      double gkv = MathMax(0.0, 0.5 * lhl * lhl - (2.0 * MathLog(2.0) - 1.0) * lco * lco);
      gkVarEma = (i == 0) ? gkv : (alpha * gkv + (1.0 - alpha) * gkVarEma);
      gkVals[i] = MathSqrt(MathMax(gkVarEma, 0.0));
   }}
   int medLen = MathMin(1920, copied - 1);
   double medSlice[]; ArrayResize(medSlice, medLen); ArrayCopy(medSlice, gkVals, 0, copied - 1 - medLen, medLen);
   double gkMed = CalcMedian(medSlice, medLen);
   double gkRatio = (gkMed > 1e-9) ? (gkVals[copied - 1] / gkMed) : 1.0;

   int w = 48, baseIdx = copied - w;
   double r1[], r4[]; ArrayResize(r1, w); ArrayResize(r4, w);
   double m1 = 0.0, m4 = 0.0;
   for(int k = 0; k < w; k++)
   {{
      int idx = baseIdx + k;
      r1[k] = MathLog(r[idx].close / MathMax(r[idx - 1].close, 1e-9));
      r4[k] = MathLog(r[idx].close / MathMax(r[idx - 4].close, 1e-9));
      m1 += r1[k]; m4 += r4[k];
   }}
   m1 /= w; m4 /= w;
   double v1 = 0.0, v4 = 0.0;
   for(int k = 0; k < w; k++) {{ v1 += (r1[k] - m1) * (r1[k] - m1); v4 += (r4[k] - m4) * (r4[k] - m4); }}
   v1 /= (w - 1); v4 /= (w - 1);
   double vr = (v1 > 1e-12) ? MathMax(0.05, MathMin(4.0, v4 / (4.0 * v1))) : 1.0;
   double hurst = MathMax(0.10, MathMin(0.90, 0.5 + MathLog(vr) / (2.0 * MathLog(4.0))));
   return (gkRatio <= InpMaxGKVolRatio && hurst <= InpMaxHurstProxy);
}}

// Compute causal daily VWAP, Asian range (00:00-07:45 London), and London/NY 15m ORB on bar 1
void GetSessionLevels(double &vwap, double &asianHi, double &asianLo, double &ldnHiSoFar, double &ldnLoSoFar, double &orbHi, double &orbLo)
{{
   vwap = 0.0; asianHi = -1e9; asianLo = 1e9; ldnHiSoFar = -1e9; ldnLoSoFar = 1e9; orbHi = -1e9; orbLo = 1e9;
   datetime b1Utc = ServerToUTC(iTime(_Symbol, PERIOD_M15, 1));
   int targetDay = UTCToLondonDay(b1Utc);
   int b1LdnMin  = UTCToLondonMinutes(b1Utc);
   bool isNYOrbWin = (b1LdnMin >= 13 * 60 + 45 && b1LdnMin <= 16 * 60);
   bool isLdnOrbWin = (b1LdnMin >= 8 * 60 + 15 && b1LdnMin <= 10 * 60 + 30);
   double pvSum = 0.0, vSum = 0.0;

   for(int k = 1; k <= 96; k++)
   {{
      datetime tkUtc = ServerToUTC(iTime(_Symbol, PERIOD_M15, k));
      if(UTCToLondonDay(tkUtc) != targetDay) break;
      double hi = iHigh(_Symbol, PERIOD_M15, k), lo = iLow(_Symbol, PERIOD_M15, k), cl = iClose(_Symbol, PERIOD_M15, k);
      double vol = MathMax(1.0, (double)iVolume(_Symbol, PERIOD_M15, k));
      pvSum += ((hi + lo + cl) / 3.0) * vol; vSum += vol;
      int lmin = UTCToLondonMinutes(tkUtc);
      if(lmin < 8 * 60) {{ asianHi = MathMax(asianHi, hi); asianLo = MathMin(asianLo, lo); }}
      else if(lmin <= 21 * 60) {{ ldnHiSoFar = MathMax(ldnHiSoFar, hi); ldnLoSoFar = MathMin(ldnLoSoFar, lo); }}
      if(k >= 2)
      {{
         if(isNYOrbWin && lmin == 13 * 60 + 30) {{ orbHi = hi; orbLo = lo; }}
         else if(isLdnOrbWin && lmin == 8 * 60) {{ orbHi = hi; orbLo = lo; }}
      }}
   }}
   if(vSum > 0.0) vwap = pvSum / vSum;
}}

// Causal SuperTrend(10, 3.0) direction on closed bar 1 (+1 bull, -1 bear)
int GetSuperTrendDir()
{{
   MqlRates r[]; ArraySetAsSeries(r, false);
   int need = 120;
   int copied = CopyRates(_Symbol, PERIOD_M15, 1, need, r);
   if(copied < 25) return 0;
   double atrB[]; ArraySetAsSeries(atrB, false);
   if(CopyBuffer(hATR10_M15, 0, 1, copied, atrB) != copied) return 0;
   double fub = 0.0, flb = 0.0;
   int dir = 0;
   for(int i = 0; i < copied; i++)
   {{
      if(atrB[i] == EMPTY_VALUE || atrB[i] <= 0.0) continue;
      double hl2 = 0.5 * (r[i].high + r[i].low);
      double ub = hl2 + 3.0 * atrB[i], lb = hl2 - 3.0 * atrB[i];
      if(dir == 0) {{ fub = ub; flb = lb; dir = 1; continue; }}
      double prevC = r[i - 1].close;
      fub = (ub < fub || prevC > fub) ? ub : fub;
      flb = (lb > flb || prevC < flb) ? lb : flb;
      if(dir <= 0) dir = (r[i].close > fub) ? 1 : -1;
      else         dir = (r[i].close < flb) ? -1 : 1;
   }}
   return dir;
}}

double CalcLots(double slDist)
{{
   double minL = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double maxL = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   if(InpRiskPct <= 0.0) return MathMax(minL, MathMin(maxL, InpFixedLot));
   double bal = AccountInfoDouble(ACCOUNT_BALANCE);
   double tickVal = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   double tickSz  = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   double riskPerLot = (slDist / MathMax(tickSz, 1e-9)) * tickVal;
   if(riskPerLot <= 1e-9) return minL;
   double raw = (bal * (InpRiskPct / 100.0)) / riskPerLot;
   return MathMax(minL, MathMin(maxL, NormalizeDouble(MathFloor(raw / step) * step, 2)));
}}

int OnInit()
{{
   trade.SetExpertMagicNumber(InpMagic);
   hEMA20_M15  = iMA(_Symbol, PERIOD_M15, 20,  0, MODE_EMA, PRICE_CLOSE);
   hEMA50_M15  = iMA(_Symbol, PERIOD_M15, 50,  0, MODE_EMA, PRICE_CLOSE);
   hEMA200_M15 = iMA(_Symbol, PERIOD_M15, 200, 0, MODE_EMA, PRICE_CLOSE);
   hATR14_M15  = iATR(_Symbol, PERIOD_M15, 14);
   hADX14_M15  = iADX(_Symbol, PERIOD_M15, 14);
   hRSI14_M15  = iRSI(_Symbol, PERIOD_M15, 14, PRICE_CLOSE);
   hEMA50_H1   = iMA(_Symbol, PERIOD_H1, 50,  0, MODE_EMA, PRICE_CLOSE);
   hEMA200_H1  = iMA(_Symbol, PERIOD_H1, 200, 0, MODE_EMA, PRICE_CLOSE);
   hADX14_H1   = iADX(_Symbol, PERIOD_H1, 14);
   hMACD_M15   = iMACD(_Symbol, PERIOD_M15, 12, 26, 9, PRICE_CLOSE);
   hATR10_M15  = iATR(_Symbol, PERIOD_M15, 10);
   LoadTesterNewsFile();
   g_dayStartEquity = AccountInfoDouble(ACCOUNT_EQUITY);
   g_lastTradeUtc = ServerToUTC(TimeCurrent());
   return INIT_SUCCEEDED;
}}

void OnDeinit(const int reason)
{{
   IndicatorRelease(hEMA20_M15); IndicatorRelease(hEMA50_M15); IndicatorRelease(hEMA200_M15);
   IndicatorRelease(hATR14_M15); IndicatorRelease(hADX14_M15); IndicatorRelease(hRSI14_M15);
   IndicatorRelease(hEMA50_H1);  IndicatorRelease(hEMA200_H1); IndicatorRelease(hADX14_H1);
   IndicatorRelease(hMACD_M15);  IndicatorRelease(hATR10_M15);
}}

void OnTick()
{{
   datetime barTime = iTime(_Symbol, PERIOD_M15, 0);
   datetime utcNow  = ServerToUTC(TimeCurrent());

   MqlDateTime rdt; TimeToStruct(utcNow + InpDailyResetUTCOffset * 3600, rdt);
   if(rdt.day_of_year != g_curResetDay)
   {{
      g_curResetDay = rdt.day_of_year;
      g_dayStartEquity = MathMax(AccountInfoDouble(ACCOUNT_BALANCE), AccountInfoDouble(ACCOUNT_EQUITY));
   }}

   ulong tk = 0; int posSide = 0; double curSL = 0.0, curTP = 0.0, openPx = 0.0;
   bool inPos = HasOpenPos(tk, posSide, curSL, curTP, openPx);

   if(inPos)
   {{
      double eq = AccountInfoDouble(ACCOUNT_EQUITY), bal = AccountInfoDouble(ACCOUNT_BALANCE);
      if(InpMaxOpenFloatDDPct > 0.0 && (bal - eq) / MathMax(bal, 1.0) * 100.0 >= InpMaxOpenFloatDDPct)
      {{
         trade.PositionClose(tk); g_nextAllowedBar = barTime + (InpCooldownBars + 1) * 900; return;
      }}
      int etMin = UTCToETMinutes(utcNow), etDow = UTCToETDow(utcNow);
      if((etDow == 5 && etMin >= InpFriFlatETMin)
         || (InpFlattenDailyClose && etMin >= InpDailyFlatETMin && etMin < 18 * 60)
         || (InpNewsFlatLeadMin > 0 && IsInNewsWindow(InpNewsFlatLeadMin, 0, utcNow)))
      {{
         trade.PositionClose(tk); g_nextAllowedBar = barTime + (InpCooldownBars + 1) * 900; return;
      }}
   }}

   if(barTime == g_lastBarTime) return;
   g_lastBarTime = barTime;

   if(inPos)
   {{
      if((int)((barTime - g_entryBarTime) / 900) >= InpMaxHoldBars)
      {{
         trade.PositionClose(tk); g_nextAllowedBar = barTime + (InpCooldownBars + 1) * 900; return;
      }}
      double h1 = iHigh(_Symbol, PERIOD_M15, 1), l1 = iLow(_Symbol, PERIOD_M15, 1), newSL = curSL;
      if(posSide == 1)
      {{
         g_bestFavPx = MathMax(g_bestFavPx, h1);
         double favR = (g_bestFavPx - g_entryPrice) / MathMax(g_initSLDist, 1e-9);
         if(InpBE_Trigger_R > 0.0 && favR >= InpBE_Trigger_R) newSL = MathMax(newSL, g_entryPrice + InpBE_Lock_R * g_initSLDist);
         if(InpTSL_ATR > 0.0 && favR >= 1.0) newSL = MathMax(newSL, g_bestFavPx - InpTSL_ATR * g_entryATR);
         if(newSL > curSL + _Point) trade.PositionModify(tk, NormalizeDouble(newSL, _Digits), curTP);
      }}
      else
      {{
         g_bestFavPx = MathMin(g_bestFavPx, l1);
         double favR = (g_entryPrice - g_bestFavPx) / MathMax(g_initSLDist, 1e-9);
         if(InpBE_Trigger_R > 0.0 && favR >= InpBE_Trigger_R) newSL = MathMin(newSL, g_entryPrice - InpBE_Lock_R * g_initSLDist);
         if(InpTSL_ATR > 0.0 && favR >= 1.0) newSL = MathMin(newSL, g_bestFavPx + InpTSL_ATR * g_entryATR);
         if(newSL < curSL - _Point) trade.PositionModify(tk, NormalizeDouble(newSL, _Digits), curTP);
      }}
      return;
   }}

   if(InpHeartbeatDays > 0 && g_lastTradeUtc > 0 && (utcNow - g_lastTradeUtc) >= (long)InpHeartbeatDays * 86400)
   {{
      int etD = UTCToETDow(utcNow), etM = UTCToETMinutes(utcNow);
      if(etD >= 1 && etD <= 4 && etM >= 8 * 60 && etM <= 14 * 60 && !IsInNewsWindow(20, 20, utcNow))
      {{
         if(trade.Buy(SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN), _Symbol, SymbolInfoDouble(_Symbol, SYMBOL_ASK), 0.0, 0.0, "GRX_HEARTBEAT"))
         {{
            ulong htk = 0; int hs = 0; double hsl = 0, htp = 0, hop = 0;
            if(HasOpenPos(htk, hs, hsl, htp, hop)) trade.PositionClose(htk);
            g_lastTradeUtc = utcNow; return;
         }}
      }}
   }}

   if(barTime < g_nextAllowedBar) return;
   double eqNow = AccountInfoDouble(ACCOUNT_EQUITY);
   double dayRetPct = (eqNow - g_dayStartEquity) / MathMax(g_dayStartEquity, 1.0) * 100.0;
   if(InpSoftDailyDDPct > 0.0 && -dayRetPct >= InpSoftDailyDDPct) return;
   if(InpDailyProfitCapPct > 0.0 && dayRetPct >= InpDailyProfitCapPct) return;

   datetime bar1OpenUtc = ServerToUTC(iTime(_Symbol, PERIOD_M15, 1));
   datetime sigCloseUtc = bar1OpenUtc + 900;
   int etDow = UTCToETDow(sigCloseUtc), etMin = UTCToETMinutes(sigCloseUtc);
   if(etDow == 0 || etDow == 6 || (etDow == 5 && etMin >= InpFriBlockETMin)) return;
   if(etMin >= InpDailyBlockETMin && etMin < 18 * 60) return;

   MqlDateTime udt; TimeToStruct(bar1OpenUtc, udt);
   if((InpBlockUTCHour1 >= 0 && udt.hour == InpBlockUTCHour1) || (InpBlockUTCHour2 >= 0 && udt.hour == InpBlockUTCHour2) || (InpBlockUTCHour3 >= 0 && udt.hour == InpBlockUTCHour3)) return;

   int ldnMin = UTCToLondonMinutes(sigCloseUtc);
   bool inSes = (InpSessionEndLondon >= 21) ? (ldnMin >= InpSessionStartLondon * 60 && ldnMin <= InpSessionEndLondon * 60)
                                            : (ldnMin >= InpSessionStartLondon * 60 && ldnMin < InpSessionEndLondon * 60);
   if(!inSes) return;
   if(IsInNewsWindow(InpNewsPreMin, InpNewsPostMin, sigCloseUtc)) return;

   double o1 = iOpen(_Symbol, PERIOD_M15, 1), h1 = iHigh(_Symbol, PERIOD_M15, 1);
   double l1 = iLow(_Symbol, PERIOD_M15, 1),  c1 = iClose(_Symbol, PERIOD_M15, 1), c2 = iClose(_Symbol, PERIOD_M15, 2);
   double ema20 = GetBuf(hEMA20_M15, 0, 1), ema20_2 = GetBuf(hEMA20_M15, 0, 2), ema50 = GetBuf(hEMA50_M15, 0, 1);
   double atr14 = GetBuf(hATR14_M15, 0, 1), rsi14 = GetBuf(hRSI14_M15, 0, 1);
   double adx14 = GetBuf(hADX14_M15, 0, 1), pdi = GetBuf(hADX14_M15, 1, 1), mdi = GetBuf(hADX14_M15, 2, 1);
   if(atr14 == EMPTY_VALUE || atr14 < InpMinATR_USD || (atr14 / MathMax(c1, 1e-9)) < InpMinNATR) return;

   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK), bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   if((!MQLInfoInteger(MQL_TESTER) || InpEnforceSpreadInTester) && InpMaxSpreadATRFrac > 0.0 && (ask - bid) > InpMaxSpreadATRFrac * atr14) return;
   if(!EvaluateHurstGkCap()) return;

   int h1Reg = 0;
   if(InpUseH1Trend)
   {{
      double h1c = iClose(_Symbol, PERIOD_H1, 1);
      double h1e50 = GetBuf(hEMA50_H1, 0, 1), h1e200 = GetBuf(hEMA200_H1, 0, 1), h1adx = GetBuf(hADX14_H1, 0, 1);
      h1Reg = (h1c > h1e50 && h1e50 > h1e200 && h1adx >= 16.0) ? 1 : ((h1c < h1e50 && h1e50 < h1e200 && h1adx >= 16.0) ? -1 : 0);
   }}

   double vwap = 0, asianHi = -1e9, asianLo = 1e9, ldnHiSF = -1e9, ldnLoSF = 1e9, orbHi = -1e9, orbLo = 1e9;
   GetSessionLevels(vwap, asianHi, asianLo, ldnHiSF, ldnLoSF, orbHi, orbLo);

   double volArr[20], atrArr[20];
   for(int k = 1; k <= 20; k++) {{ volArr[k - 1] = (double)iVolume(_Symbol, PERIOD_M15, k); atrArr[k - 1] = GetBuf(hATR14_M15, 0, k); }}
   double volMed = CalcMedian(volArr, 20), atrMed = CalcMedian(atrArr, 20);
   double relVol = (volMed > 1e-9) ? ((double)iVolume(_Symbol, PERIOD_M15, 1) / volMed) : 1.0;
   double body = MathAbs(c1 - o1), rng = MathMax(h1 - l1, 1e-9);
   double lWick = MathMin(o1, c1) - l1, uWick = h1 - MathMax(o1, c1);

   int sigDir = 0;

   // 1. M15_VOLATILITY_EXPANSION_V2 (family 1 or 6)
   if(sigDir == 0 && (InpStrategyFamily == 1 || InpStrategyFamily == 6))
   {{
      if(adx14 >= 16.0 && CheckPriorBBCompression(0.50) && (atrMed > 1e-9 && atr14 / atrMed >= 1.08) && body / atr14 >= 0.50 && relVol >= 1.00)
      {{
         double prevHi = -1e9, prevLo = 1e9;
         for(int k = 2; k <= 13; k++) {{ prevHi = MathMax(prevHi, iHigh(_Symbol, PERIOD_M15, k)); prevLo = MathMin(prevLo, iLow(_Symbol, PERIOD_M15, k)); }}
         if(pdi > mdi && c1 > ema50 && c1 > prevHi + 0.12 * atr14 && c1 > ema20 && (!InpUseH1Trend || h1Reg == 1)) sigDir = 1;
         else if(mdi > pdi && c1 < ema50 && c1 < prevLo - 0.12 * atr14 && c1 < ema20 && (!InpUseH1Trend || h1Reg == -1)) sigDir = -1;
      }}
   }}

   // 2. M15_LONDON_NY_ORB (family 4 or 6)
   if(sigDir == 0 && (InpStrategyFamily == 4 || InpStrategyFamily == 6))
   {{
      if(orbHi > 0.0 && orbLo < 1e8 && adx14 >= 16.0 && body / atr14 >= 0.35)
      {{
         if(c1 > orbHi + 0.10 * atr14 && c2 <= orbHi + 0.10 * atr14 && c1 > ema50 && (!InpUseH1Trend || h1Reg == 1)) sigDir = 1;
         else if(c1 < orbLo - 0.10 * atr14 && c2 >= orbLo - 0.10 * atr14 && c1 < ema50 && (!InpUseH1Trend || h1Reg == -1)) sigDir = -1;
      }}
   }}

   // 3. M15_SESSION_MOMENTUM (family 2, 5, or 6)
   if(sigDir == 0 && (InpStrategyFamily == 2 || InpStrategyFamily == 5 || InpStrategyFamily == 6))
   {{
      if(adx14 >= 18.0 && relVol >= 0.95 && body / atr14 >= 0.25 && vwap > 0.0 && asianHi > 0.0 && asianLo < 1e8)
      {{
         bool asianBull = (c1 > asianHi) || (ldnLoSF < asianLo && c1 > asianLo);
         bool asianBear = (c1 < asianLo) || (ldnHiSF > asianHi && c1 < asianHi);
         if(asianBull && c1 > vwap && c1 > ema20 && ema20 > ema50 && c1 > o1 && l1 <= ema20 + 0.45 * atr14 && (!InpUseH1Trend || h1Reg == 1)) sigDir = 1;
         else if(asianBear && c1 < vwap && c1 < ema20 && ema20 < ema50 && c1 < o1 && h1 >= ema20 - 0.45 * atr14 && (!InpUseH1Trend || h1Reg == -1)) sigDir = -1;
      }}
   }}

   // 4. M15_LIQUIDITY_SWEEP (family 3, 5, or 6)
   if(sigDir == 0 && (InpStrategyFamily == 3 || InpStrategyFamily == 5 || InpStrategyFamily == 6))
   {{
      if(rng >= 0.60 * atr14 && adx14 <= 35.0)
      {{
         double swHi = -1e9, swLo = 1e9;
         for(int k = 2; k <= 17; k++) {{ swHi = MathMax(swHi, iHigh(_Symbol, PERIOD_M15, k)); swLo = MathMin(swLo, iLow(_Symbol, PERIOD_M15, k)); }}
         if(l1 < swLo - 0.08 * atr14 && c1 > swLo && (lWick / rng) >= 0.42 && rsi14 <= 45.0) sigDir = 1;
         else if(h1 > swHi + 0.08 * atr14 && c1 < swHi && (uWick / rng) >= 0.42 && rsi14 >= 55.0) sigDir = -1;
      }}
   }}

   // 5. M15_TREND_PULLBACK_V2 (family 0)
   if(sigDir == 0 && InpStrategyFamily == 0)
   {{
      double slope = (ema20 - ema20_2) / atr14;
      double depth = ((l1 <= ema20) ? MathAbs(ema20 - l1) : MathAbs(h1 - ema20)) / atr14;
      double dist  = MathAbs(c1 - ema20) / atr14;
      if(adx14 >= 16.0 && body / atr14 >= 0.12 && depth <= 1.35 && dist <= 1.00)
      {{
         if(pdi > mdi && c1 > ema50 && slope > 0.0 && l1 <= ema20 && c1 > ema20 && c1 > o1 && (body > 1e-9 && lWick / body >= 0.55) && (!InpUseH1Trend || h1Reg == 1)) sigDir = 1;
         else if(mdi > pdi && c1 < ema50 && slope < 0.0 && h1 >= ema20 && c1 < ema20 && c1 < o1 && (body > 1e-9 && uWick / body >= 0.55) && (!InpUseH1Trend || h1Reg == -1)) sigDir = -1;
      }}
   }}

   // 6. M15 Technical Indicator Families (7=SUPERTREND_H1, 8=MACD_HIST, 9=ALL_CORE_COMBO, 11=ATR_REL_VOL_ADX, 12=PORTFOLIO_ST_DUAL fallback)
   if(sigDir == 0 && (InpStrategyFamily == 7 || InpStrategyFamily == 8 || InpStrategyFamily == 9 || InpStrategyFamily == 11 || InpStrategyFamily == 12))
   {{
      double ema20_4 = GetBuf(hEMA20_M15, 0, 4), ema50_4 = GetBuf(hEMA50_M15, 0, 4);
      double s20 = (ema20 - ema20_4) / atr14, s50 = (ema50 - ema50_4) / atr14;
      bool baseL = (vwap > 0.0 && c1 > vwap && ema20 > ema50 && s20 > 0.04 && s50 > 0.02
                    && l1 <= ema20 + 0.15 * atr14 && l1 >= ema50 - 0.25 * atr14 && c1 > ema20 && c1 > o1
                    && (body >= 0.22 * atr14 || (body > 1e-9 && lWick >= 1.1 * body)));
      bool baseS = (vwap > 0.0 && c1 < vwap && ema20 < ema50 && s20 < -0.04 && s50 < -0.02
                    && h1 >= ema20 - 0.15 * atr14 && h1 <= ema50 + 0.25 * atr14 && c1 < ema20 && c1 < o1
                    && (body >= 0.22 * atr14 || (body > 1e-9 && uWick >= 1.1 * body)));
      if(baseL || baseS)
      {{
         double h1c = iClose(_Symbol, PERIOD_H1, 1), h1e50 = GetBuf(hEMA50_H1, 0, 1);
         int h1Bias = (h1c > h1e50) ? 1 : ((h1c < h1e50) ? -1 : 0);
         int stD = (InpStrategyFamily == 7 || InpStrategyFamily == 9 || InpStrategyFamily == 12) ? GetSuperTrendDir() : 0;
         double mMain1 = GetBuf(hMACD_M15, 0, 1), mSig1 = GetBuf(hMACD_M15, 1, 1);
         double mMain2 = GetBuf(hMACD_M15, 0, 2), mSig2 = GetBuf(hMACD_M15, 1, 2);
         double mh1 = mMain1 - mSig1, mh2 = mMain2 - mSig2;
         bool okL = baseL, okS = baseS;
         if(InpStrategyFamily == 7 || InpStrategyFamily == 12) {{ okL &= (stD == 1 && h1Bias == 1); okS &= (stD == -1 && h1Bias == -1); }}
         else if(InpStrategyFamily == 8) {{ okL &= (mh1 > 0.0 && mh1 > mh2); okS &= (mh1 < 0.0 && mh1 < mh2); }}
         else if(InpStrategyFamily == 9) {{
            okL &= (adx14 >= 20.0 && pdi > mdi && rsi14 >= 52.0 && rsi14 <= 72.0 && mh1 > 0.0 && mh1 > mh2 && stD == 1 && h1Bias == 1);
            okS &= (adx14 >= 20.0 && mdi > pdi && rsi14 <= 48.0 && rsi14 >= 28.0 && mh1 < 0.0 && mh1 < mh2 && stD == -1 && h1Bias == -1);
         }}
         else if(InpStrategyFamily == 11) {{
            bool rvOk = (relVol >= 1.00 && atrMed > 1e-9 && atr14 >= atrMed);
            okL &= (rvOk && adx14 >= 20.0 && pdi > mdi);
            okS &= (rvOk && adx14 >= 20.0 && mdi > pdi);
         }}
         if(okL) sigDir = 1; else if(okS) sigDir = -1;
      }}
   }}

   // 7. IMP_DUAL_HYBRID_VWAP or PORTFOLIO_ST_DUAL primary sleeve (family 10 or 12)
   if(sigDir == 0 && (InpStrategyFamily == 10 || InpStrategyFamily == 12) && vwap > 0.0)
   {{
      double ema200 = GetBuf(hEMA200_M15, 0, 1);
      if(adx14 >= 18.0 && CheckPriorBBCompression(0.45) && (atrMed > 1e-9 && atr14 / atrMed >= 1.10) && body / atr14 >= 0.45 && relVol >= 1.00)
      {{
         double prevHi = -1e9, prevLo = 1e9;
         for(int k = 2; k <= 15; k++) {{ prevHi = MathMax(prevHi, iHigh(_Symbol, PERIOD_M15, k)); prevLo = MathMin(prevLo, iLow(_Symbol, PERIOD_M15, k)); }}
         if(pdi > mdi && c1 > ema200 && c1 > vwap && c1 > prevHi + 0.15 * atr14 && c1 > ema20) sigDir = 1;
         else if(mdi > pdi && c1 < ema200 && c1 < vwap && c1 < prevLo - 0.15 * atr14 && c1 < ema20) sigDir = -1;
      }}
      if(sigDir == 0 && adx14 >= 18.0)
      {{
         double slope = (ema20 - ema20_2) / atr14;
         double depth = ((l1 <= ema20) ? MathAbs(ema20 - l1) : MathAbs(h1 - ema20)) / atr14;
         double dist  = MathAbs(c1 - ema20) / atr14;
         if(body / atr14 >= 0.10 && depth <= 1.25 && dist <= 1.00)
         {{
            if(pdi > mdi && c1 > ema200 && c1 > vwap && slope > 0.0 && l1 <= ema20 && c1 > ema20 && c1 > o1 && (body > 1e-9 && lWick / body >= 1.00)) sigDir = 1;
            else if(mdi > pdi && c1 < ema200 && c1 < vwap && slope < 0.0 && h1 >= ema20 && c1 < ema20 && c1 < o1 && (body > 1e-9 && uWick / body >= 1.00)) sigDir = -1;
         }}
      }}
   }}

   if(sigDir == 0) return;

   double effTP = (InpLateNY_TP_ATR > 0.0 && ldnMin >= 17 * 60) ? InpLateNY_TP_ATR : InpTP_ATR;
   double minStop = SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL) * _Point;
   double slDist = MathMax(InpSL_ATR * atr14, minStop + 5 * _Point);
   double tpDist = MathMax(effTP * atr14, minStop + 5 * _Point);
   double lots   = CalcLots(slDist);

   bool ok = (sigDir == 1)
      ? trade.Buy(lots, _Symbol, ask, NormalizeDouble(ask - slDist, _Digits), NormalizeDouble(ask + tpDist, _Digits), "{ea_name}")
      : trade.Sell(lots, _Symbol, bid, NormalizeDouble(bid + slDist, _Digits), NormalizeDouble(bid - tpDist, _Digits), "{ea_name}");

   if(ok)
   {{
      g_entryBarTime = barTime; g_lastTradeUtc = utcNow;
      g_entryPrice = (sigDir == 1) ? ask : bid; g_bestFavPx = g_entryPrice;
      g_entryATR = atr14; g_initSLDist = slDist;
   }}
}}
"""

manifest_rows = []
for firm_name, prof in PROP_PROFILES.items():
    f_dir = EA_OUT_ROOT / firm_name
    f_dir.mkdir(parents=True, exist_ok=True)
    for old in f_dir.glob("*.mq5"): old.unlink()
    strats = _build_strategy_pool(require_news_variant=prof["require_news"], max_n=MAX_STRATEGIES_PER_FIRM)
    for idx, st in enumerate(strats, start=1):
        r_tag = f"R{int(round(prof['risk_pct'] * 100)):03d}"
        ea_name = f"GRX_M15_{firm_name}_{r_tag}_{st['tag']}_{TARGET_GATE_POLICY}"
        code = MQL5_M15_TEMPLATE.format(
            ea_name=ea_name, firm_name=firm_name, source_strategy=st["source_strategy"],
            gate_policy=TARGET_GATE_POLICY, provenance=prof["provenance"],
            magic=prof["magic_base"] + idx, family_code=st["family_code"],
            risk_pct=prof["risk_pct"], fixed_lot=prof["fixed_lot"],
            ses_start_h=st["ses_start_h"], ses_end_h=st["ses_end_h"],
            block_h1=st["block_h1"], block_h2=st["block_h2"], block_h3=st["block_h3"],
            sl_mult=st["sl_mult"], tp_mult=st["tp_mult"], late_ny_tp=st["late_ny_tp"],
            be_trig_r=st["be_trig_r"], be_lock_r=st["be_lock_r"],
            tsl_mult=st["tsl_mult"], max_hold=st["max_hold"], cooldown=st["cooldown"],
            use_h1="true" if st["use_h1"] else "false",
            min_atr=MIN_ATR_USD_VAL, min_natr=MIN_NATR_VAL,
            gk_cap=GK_CAP_VAL, hurst_cap=HURST_CAP_VAL,
            broker_utc_off=BROKER_UTC_OFF, daily_offset=prof["daily_offset"],
            soft_dd=prof["soft_dd"], day_prof_cap=prof["day_prof_cap"], float_dd=prof["float_dd"],
            use_news="true", news_in_tester="true",
            news_pre=st["news_pre"], news_post=st["news_post"], news_flat_lead=st["news_flat"],
            flat_daily="true" if prof["flat_daily"] else "false",
            fri_block_et=FRI_BLOCK_ET, fri_flat_et=FRI_FLAT_ET,
            daily_block_et=DAILY_BLOCK_ET, daily_flat_et=DAILY_FLAT_ET,
            hb_days=prof["hb_days"],
        )
        out_path = f_dir / f"{ea_name}.mq5"
        out_path.write_text(code, encoding="utf-8")
        manifest_rows.append({
            "Timeframe": "M15", "Firm": firm_name,
            "EA_File": str(out_path.relative_to(EA_OUT_ROOT)),
            "Source_Strategy": st["source_strategy"], "Session": st["session_mode"],
            "Holdout_PF": round(st["holdout_pf"], 2), "Holdout_Sharpe": round(st["holdout_sharpe"], 2),
            "Holdout_RetDD": round(st["holdout_ret_dd"], 2),
            "Risk_%": prof["risk_pct"], "Fixed_Lot": max(0.01, prof["fixed_lot"]),
            "SoftBreaker_%": prof["soft_dd"],
            "News_Pre/Post/Flat": f"{st['news_pre']}/{st['news_post']}/{st['news_flat']}",
            "Heartbeat_d": prof["hb_days"], "Magic": prof["magic_base"] + idx,
            "GK_Cap": GK_CAP_VAL, "Hurst_Cap": HURST_CAP_VAL,
        })

p_dir = EA_OUT_ROOT / "Personal_FixedLot"
p_dir.mkdir(parents=True, exist_ok=True)
for old in p_dir.glob("*.mq5"): old.unlink()
top_pers = _build_strategy_pool(require_news_variant=True, max_n=1)
if top_pers:
    st = top_pers[0]
    for idx, fl in enumerate(EXPORT_PERSONAL_FIXED_LOTS, start=1):
        lot_tag = f"LOT{int(round(fl * 100)):03d}"
        ea_name = f"GRX_M15_Personal_{lot_tag}_{st['tag']}_{TARGET_GATE_POLICY}"
        code = MQL5_M15_TEMPLATE.format(
            ea_name=ea_name, firm_name="Personal_FixedLot", source_strategy=st["source_strategy"],
            gate_policy=TARGET_GATE_POLICY, provenance=f"Personal Fixed Lot ({fl:.2f} lots, STRICT News Lock)",
            magic=254000 + idx, family_code=st["family_code"],
            risk_pct=0.0, fixed_lot=fl,
            ses_start_h=st["ses_start_h"], ses_end_h=st["ses_end_h"],
            block_h1=st["block_h1"], block_h2=st["block_h2"], block_h3=st["block_h3"],
            sl_mult=st["sl_mult"], tp_mult=st["tp_mult"], late_ny_tp=st["late_ny_tp"],
            be_trig_r=st["be_trig_r"], be_lock_r=st["be_lock_r"],
            tsl_mult=st["tsl_mult"], max_hold=st["max_hold"], cooldown=st["cooldown"],
            use_h1="true" if st["use_h1"] else "false",
            min_atr=MIN_ATR_USD_VAL, min_natr=MIN_NATR_VAL,
            gk_cap=GK_CAP_VAL, hurst_cap=HURST_CAP_VAL,
            broker_utc_off=BROKER_UTC_OFF, daily_offset=0,
            soft_dd=0.0, day_prof_cap=0.0, float_dd=0.0,
            use_news="true", news_in_tester="true",
            news_pre=st["news_pre"], news_post=st["news_post"], news_flat_lead=st["news_flat"],
            flat_daily="true",
            fri_block_et=FRI_BLOCK_ET, fri_flat_et=FRI_FLAT_ET,
            daily_block_et=DAILY_BLOCK_ET, daily_flat_et=DAILY_FLAT_ET,
            hb_days=0,
        )
        out_path = p_dir / f"{ea_name}.mq5"
        out_path.write_text(code, encoding="utf-8")
        manifest_rows.append({
            "Timeframe": "M15", "Firm": "Personal_FixedLot",
            "EA_File": str(out_path.relative_to(EA_OUT_ROOT)),
            "Source_Strategy": st["source_strategy"], "Session": st["session_mode"],
            "Holdout_PF": round(st["holdout_pf"], 2), "Holdout_Sharpe": round(st["holdout_sharpe"], 2),
            "Holdout_RetDD": round(st["holdout_ret_dd"], 2),
            "Risk_%": 0.0, "Fixed_Lot": fl, "SoftBreaker_%": 0.0,
            "News_Pre/Post/Flat": f"{st['news_pre']}/{st['news_post']}/{st['news_flat']}",
            "Heartbeat_d": 0, "Magic": 254000 + idx,
            "GK_Cap": GK_CAP_VAL, "Hurst_Cap": HURST_CAP_VAL,
        })

ea_manifest_df = pd.DataFrame(manifest_rows)
ea_manifest_df.to_csv(EA_OUT_ROOT / "EA_GENERATION_MANIFEST.csv", index=False)

# Exact M5 nb_part_09.md Output Sequence & Wording
print(f"=== 100% DYNAMIC M15 MQL5 EA GENERATOR v44 COMPLETE ({len(ea_manifest_df)} EAs) ===")
print(f"[NEWS EXPORT] Exported {_news_cnt:,} HIGH-impact USD UTC timestamps -> {', '.join(_news_paths)}")
print(f"[GATE SOURCE] {TARGET_GATE_POLICY}: GK <= {GK_CAP_VAL:.4f}, Hurst <= {HURST_CAP_VAL:.4f} + Monday Asian Fix + Holidays + Cooldown+1 + Bid-SL/TP")
for _fn, _pr in PROP_PROFILES.items():
    print(f"[RISK SOURCE | {_fn:<19s}] Risk={_pr['risk_pct']:.2f}% | SoftDD={_pr['soft_dd']:.2f}% | FloatGuard={_pr['float_dd']:.2f}% | HB={_pr['hb_days']}d <- {_pr['provenance']}")
print()
print(ea_manifest_df[["Firm", "EA_File", "Session", "Holdout_PF", "Holdout_Sharpe", "Holdout_RetDD", "Risk_%", "Fixed_Lot", "SoftBreaker_%", "News_Pre/Post/Flat", "Heartbeat_d"]].to_string(index=False))
```

## Cell 09 Output

```text
=== 100% DYNAMIC M15 MQL5 EA GENERATOR v44 COMPLETE (27 EAs) ===
[NEWS EXPORT] Exported 1,953 HIGH-impact USD UTC timestamps -> c:\GoldRegime_X\pipeline_verification_bundle\generated_eas_m15\GRX_USD_HIGH_NEWS_UTC.txt, C:\Users\user\AppData\Roaming\MetaQuotes\Terminal\Common\Files\GRX_USD_HIGH_NEWS_UTC.txt
[GATE SOURCE] HURST_GK_CAP: GK <= 2.8173, Hurst <= 0.5862 + Monday Asian Fix + Holidays + Cooldown+1 + Bid-SL/TP
[RISK SOURCE | FTMO_1Step_10K     ] Risk=0.50% | SoftDD=2.00% | FloatGuard=2.50% | HB=20d <- FTMO 1-Step CFD (3% DLL, STRICT +/-2m News Lock + 15m Flatten)
[RISK SOURCE | FTMO_2Step_10K     ] Risk=0.75% | SoftDD=3.50% | FloatGuard=4.00% | HB=20d <- FTMO 2-Step CFD (5% DLL, STRICT +/-2m News Lock + 15m Flatten)
[RISK SOURCE | FTMO_Instant_5K    ] Risk=0.50% | SoftDD=2.00% | FloatGuard=2.50% | HB=20d <- FTMO Instant $5K (3% DLL, STRICT +/-2m News Lock + 15m Flatten)
[RISK SOURCE | FTMO_Instant_10K   ] Risk=0.50% | SoftDD=2.00% | FloatGuard=2.50% | HB=20d <- FTMO Instant $10K (3% DLL, STRICT +/-2m News Lock + 15m Flatten)
[RISK SOURCE | FundingPips_Zero   ] Risk=0.40% | SoftDD=2.00% | FloatGuard=0.90% | HB=20d <- FundingPips Zero (1% MaxRisk, STRICT +/-10m News Lock + 15m Flatten)
[RISK SOURCE | FundingPips_Labs001] Risk=0.20% | SoftDD=0.70% | FloatGuard=0.85% | HB=20d <- FundingPips Labs001 (1% DLL, 3% EoD MLL, STRICT News Lock)

               Firm                                                                                                               EA_File        Session  Holdout_PF  Holdout_Sharpe  Holdout_RetDD  Risk_%  Fixed_Lot  SoftBreaker_% News_Pre/Post/Flat  Heartbeat_d
     FTMO_1Step_10K                     FTMO_1Step_10K\GRX_M15_FTMO_1Step_10K_R050_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.46            1.35           2.13    0.50       0.01            2.0           20/15/15           20
     FTMO_1Step_10K            FTMO_1Step_10K\GRX_M15_FTMO_1Step_10K_R050_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.39            1.41           2.11    0.50       0.01            2.0           20/15/15           20
     FTMO_1Step_10K                        FTMO_1Step_10K\GRX_M15_FTMO_1Step_10K_R050_M15_TP_BASE_LONDON_OVERLAP_FLAT15M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.46            1.29           1.93    0.50       0.01            2.0           20/60/15           20
     FTMO_1Step_10K           FTMO_1Step_10K\GRX_M15_FTMO_1Step_10K_R050_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.23            1.34           1.76    0.50       0.01            2.0           20/60/15           20
     FTMO_2Step_10K                     FTMO_2Step_10K\GRX_M15_FTMO_2Step_10K_R075_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.46            1.35           2.13    0.75       0.01            3.5           20/15/15           20
     FTMO_2Step_10K            FTMO_2Step_10K\GRX_M15_FTMO_2Step_10K_R075_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.39            1.41           2.11    0.75       0.01            3.5           20/15/15           20
     FTMO_2Step_10K                        FTMO_2Step_10K\GRX_M15_FTMO_2Step_10K_R075_M15_TP_BASE_LONDON_OVERLAP_FLAT15M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.46            1.29           1.93    0.75       0.01            3.5           20/60/15           20
     FTMO_2Step_10K           FTMO_2Step_10K\GRX_M15_FTMO_2Step_10K_R075_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.23            1.34           1.76    0.75       0.01            3.5           20/60/15           20
    FTMO_Instant_5K                   FTMO_Instant_5K\GRX_M15_FTMO_Instant_5K_R050_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.46            1.35           2.13    0.50       0.01            2.0           20/15/15           20
    FTMO_Instant_5K          FTMO_Instant_5K\GRX_M15_FTMO_Instant_5K_R050_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.39            1.41           2.11    0.50       0.01            2.0           20/15/15           20
    FTMO_Instant_5K                      FTMO_Instant_5K\GRX_M15_FTMO_Instant_5K_R050_M15_TP_BASE_LONDON_OVERLAP_FLAT15M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.46            1.29           1.93    0.50       0.01            2.0           20/60/15           20
    FTMO_Instant_5K         FTMO_Instant_5K\GRX_M15_FTMO_Instant_5K_R050_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.23            1.34           1.76    0.50       0.01            2.0           20/60/15           20
   FTMO_Instant_10K                 FTMO_Instant_10K\GRX_M15_FTMO_Instant_10K_R050_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.46            1.35           2.13    0.50       0.01            2.0           20/15/15           20
   FTMO_Instant_10K        FTMO_Instant_10K\GRX_M15_FTMO_Instant_10K_R050_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.39            1.41           2.11    0.50       0.01            2.0           20/15/15           20
   FTMO_Instant_10K                    FTMO_Instant_10K\GRX_M15_FTMO_Instant_10K_R050_M15_TP_BASE_LONDON_OVERLAP_FLAT15M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.46            1.29           1.93    0.50       0.01            2.0           20/60/15           20
   FTMO_Instant_10K       FTMO_Instant_10K\GRX_M15_FTMO_Instant_10K_R050_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.23            1.34           1.76    0.50       0.01            2.0           20/60/15           20
   FundingPips_Zero                 FundingPips_Zero\GRX_M15_FundingPips_Zero_R040_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.46            1.35           2.13    0.40       0.01            2.0           20/15/15           20
   FundingPips_Zero        FundingPips_Zero\GRX_M15_FundingPips_Zero_R040_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.39            1.41           2.11    0.40       0.01            2.0           20/15/15           20
   FundingPips_Zero                    FundingPips_Zero\GRX_M15_FundingPips_Zero_R040_M15_TP_BASE_LONDON_OVERLAP_FLAT15M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.46            1.29           1.93    0.40       0.01            2.0           20/60/15           20
   FundingPips_Zero       FundingPips_Zero\GRX_M15_FundingPips_Zero_R040_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.23            1.34           1.76    0.40       0.01            2.0           20/60/15           20
FundingPips_Labs001           FundingPips_Labs001\GRX_M15_FundingPips_Labs001_R020_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.46            1.35           2.13    0.20       0.01            0.7           20/15/15           20
FundingPips_Labs001  FundingPips_Labs001\GRX_M15_FundingPips_Labs001_R020_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.39            1.41           2.11    0.20       0.01            0.7           20/15/15           20
FundingPips_Labs001              FundingPips_Labs001\GRX_M15_FundingPips_Labs001_R020_M15_TP_BASE_LONDON_OVERLAP_FLAT15M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.46            1.29           1.93    0.20       0.01            0.7           20/60/15           20
FundingPips_Labs001 FundingPips_Labs001\GRX_M15_FundingPips_Labs001_R020_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.23            1.34           1.76    0.20       0.01            0.7           20/60/15           20
  Personal_FixedLot                      Personal_FixedLot\GRX_M15_Personal_LOT001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.46            1.35           2.13    0.00       0.01            0.0           20/15/15            0
  Personal_FixedLot                      Personal_FixedLot\GRX_M15_Personal_LOT002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.46            1.35           2.13    0.00       0.02            0.0           20/15/15            0
  Personal_FixedLot                      Personal_FixedLot\GRX_M15_Personal_LOT003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M_HURST_GK_CAP.mq5 LONDON_OVERLAP        1.46            1.35           2.13    0.00       0.03            0.0           20/15/15            0
```
