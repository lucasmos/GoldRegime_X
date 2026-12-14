# Strategy_Tester2.ipynb — Audit Export (Part 9/10)

## Cell 9 [Code | exec=11]

```python
# ==============================================================================
# CELL 5: 100% DYNAMIC CSV-DRIVEN MQL5 EA GENERATOR (v44 — 4 SEPARATED FTMO PLANS + PER-STRATEGY RISK)
#         Root-Cause Fixes Verified from v41 MT5 Batch Parity Diffs:
#           1. MONDAY ASIAN RANGE FIX (50-57% of all PyOnly misses!):
#              Matches Python's `is_weekday_open` mask inside ComputeDailyVWAPAndAsian()
#              so Sunday-evening ET bars (Mon 00:00-03:55/04:55 UTC) and post-holiday
#              ET bars are excluded from Asian High/Low, matching Python 1:1.
#           2. NEWS CALENDAR AUTO-EXPORT + MANIFEST WINDOWS (fixes 101 MT5Only on FP Zero):
#              Exports GRX_USD_HIGH_NEWS_UTC.txt directly to MT5 Common\Files and
#              generated_eas/, and syncs InpNewsPreMin / InpNewsPostMin / InpNewsFlatLeadMin
#              from M5_ML_SELECTED_STRATEGIES_MANIFEST.csv (20/15/15 & 20/60/15).
#           3. EXACT US HOLIDAY LOCK + 16:00 ET DAILY ENTRY BLOCK:
#              Implements Python's MAJOR_MARKET_HOLIDAYS_ET (13 holidays/yr) and
#              unconditional 16:00-17:59 ET entry block (fixes Jan 2, Black Friday,
#              and 16:00-16:45 ET MT5Only trades).
#           4. EXACT signal_dt (bar1 close) + COOLDOWN (+1 bar) + RUNNING best_fav_px:
#              Aligns session/TP switch to signal_dt = bar1Open + 5m, enforces
#              entry_idx >= exit_idx + cooldown_bars + 1, tracks persistent g_bestFavPx,
#              caps BE trigger at 0.80*tpDist, and places LONG SL/TP/BE on Bid-reference
#              to eliminate premature +$0.30 LONG stop-outs.
# ==============================================================================
import os
from pathlib import Path
import re
import numpy as np
import pandas as pd

REPORTS_DIR = Path(globals().get("REPORT_DIR", Path.cwd() / "reports"))
EA_OUT_ROOT = Path.cwd() / "generated_eas"
EA_OUT_ROOT.mkdir(parents=True, exist_ok=True)
MAX_STRATEGIES_PER_FIRM = 4
TARGET_GATE_POLICY = "HURST_GK_CAP"
EXPORT_PERSONAL_FIXED_LOTS = (0.01, 0.02, 0.03)  # Set to () to disable Personal_FixedLot folder

def _req_csv(filename: str) -> pd.DataFrame:
    p = REPORTS_DIR / filename
    if not p.exists():
        raise FileNotFoundError(f"Required upstream CSV missing: {p}. Run Cells 1-3B first.")
    return pd.read_csv(p, low_memory=False)

def _canon_name(s: str) -> str:
    s = re.sub(r"__.*$", "", str(s))
    s = re.sub(r"^HOLDOUT_\d+M_", "", s)
    s = re.sub(r"^FIXED_\d{3}_", "", s)
    s = re.sub(r"^DYN_[\d.]+PCT_DD\d+_", "", s)
    return s

def _opt_float(val, default=0.0) -> float:
    return float(default) if (val is None or pd.isna(val)) else float(val)

def _opt_int(val, default=0) -> int:
    return int(default) if (val is None or pd.isna(val)) else int(round(float(val)))

def _opt_bool(val, default=False) -> bool:
    if val is None or pd.isna(val):
        return bool(default)
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes"}
    return bool(val)

# ------------------------------------------------------------------------------
# 0. AUTO-EXPORT DETERMINISTIC TESTER NEWS CALENDAR TO MT5 Common\Files
# ------------------------------------------------------------------------------
def _export_tester_news_calendar() -> tuple[int, list[str]]:
    cal_csv = REPORTS_DIR / "M5_SCHEDULED_EVENT_CALENDAR_UTC.csv"
    if not cal_csv.exists():
        return 0, []
    cdf = pd.read_csv(cal_csv, low_memory=False)
    ev_col = "event_utc" if "event_utc" in cdf.columns else cdf.columns[0]
    ts_utc = pd.to_datetime(cdf[ev_col], utc=True, errors="coerce").dropna().sort_values().unique()
    epoch_lines = [str(int(pd.Timestamp(t).timestamp())) for t in ts_utc]
    payload = "\n".join(epoch_lines) + "\n"

    targets = [EA_OUT_ROOT / "GRX_USD_HIGH_NEWS_UTC.txt"]
    appdata = os.environ.get("APPDATA", "")
    if appdata:
        common_files = Path(appdata) / "MetaQuotes" / "Terminal" / "Common" / "Files"
        if common_files.parent.exists():
            common_files.mkdir(parents=True, exist_ok=True)
            targets.append(common_files / "GRX_USD_HIGH_NEWS_UTC.txt")

    written = []
    for tpath in targets:
        try:
            tpath.write_text(payload, encoding="ascii")
            written.append(str(tpath))
        except Exception as exc:
            print(f"[WARN] Could not write {tpath}: {exc}")
    return len(epoch_lines), written

_news_cnt, _news_paths = _export_tester_news_calendar()

# ------------------------------------------------------------------------------
# 1. DYNAMICALLY LOAD CALIBRATED GATE THRESHOLDS (Cell 3B CSV)
# ------------------------------------------------------------------------------
_cal_df = _req_csv("M5_ECON_VOL_CALIBRATION_DEV.csv")
_gate_row = _cal_df[_cal_df["Policy"].astype(str) == TARGET_GATE_POLICY]
if _gate_row.empty:
    raise ValueError(f"Policy {TARGET_GATE_POLICY!r} not found in M5_ECON_VOL_CALIBRATION_DEV.csv")
_gate_txt = str(_gate_row["Calibrated_Threshold"].iloc[0])
_m_gk = re.search(r"GK<=([0-9.]+)", _gate_txt)
_m_h  = re.search(r"H<=([0-9.]+)", _gate_txt)
if not (_m_gk and _m_h):
    raise ValueError(f"Could not parse GK/Hurst thresholds from {_gate_txt!r}")
GK_CAP_VAL = float(_m_gk.group(1))
HURST_CAP_VAL = float(_m_h.group(1))

# ------------------------------------------------------------------------------
# 2. DYNAMICALLY READ CORE M5 FILTERS & MARKET LOCKS FROM NOTEBOOK GLOBALS
# ------------------------------------------------------------------------------
MIN_ATR_USD_VAL = float(globals().get("MIN_ATR_FILTER", 2.10))
MIN_NATR_VAL    = float(globals().get("MIN_NATR_FILTER", 0.0010))
BROKER_UTC_OFF  = int(round(float(globals().get("CALENDAR_SOURCE_UTC_OFFSET_HOURS", 2.0))))
FRI_BLOCK_ET    = int(globals().get("WEEKEND_BLOCK_ENTRY_ET_MIN", 15 * 60 + 30))
FRI_FLAT_ET     = int(globals().get("WEEKEND_FLATTEN_ET_MIN", 16 * 60 + 30))
DAILY_BLOCK_ET  = int(globals().get("DAILY_CLOSE_BLOCK_ET_MIN", 16 * 60))
DAILY_FLAT_ET   = int(globals().get("DAILY_CLOSE_FLATTEN_ET_MIN", 16 * 60 + 45))

# ------------------------------------------------------------------------------
# 3. DYNAMICALLY DISCOVER & RANK TOP CANONICAL STRATEGIES FROM CELL 3A/3B CSVs
# ------------------------------------------------------------------------------
_manifest_df = _req_csv("M5_ML_SELECTED_STRATEGIES_MANIFEST.csv")
_holdout_df  = _req_csv("M5_ECON_VOL_HOLDOUT_SUMMARY.csv")

_h_gated = _holdout_df[(_holdout_df["Policy"].astype(str) == TARGET_GATE_POLICY) & (_holdout_df["Net PnL (USD)"] > 0)].copy()
if _h_gated.empty:
    raise ValueError(f"No positive {TARGET_GATE_POLICY} rows in M5_ECON_VOL_HOLDOUT_SUMMARY.csv")
if "Ret_DD_Ratio" not in _h_gated.columns:
    _h_gated["Ret_DD_Ratio"] = _h_gated["Net PnL (USD)"] / _h_gated["Max DD (USD)"].clip(lower=1.0)
_h_gated["base_strategy"] = _h_gated["Strategy"].astype(str).str.replace(f"__{TARGET_GATE_POLICY}$", "", regex=True)
_h_gated["canon"] = _h_gated["Strategy"].map(_canon_name)

_manifest_idx = _manifest_df.set_index("Strategy")

def _select_top_strategies(require_news_variant: bool = False, max_n: int = MAX_STRATEGIES_PER_FIRM) -> list[dict]:
    pool = _h_gated.copy()
    if require_news_variant:
        _nm = pool["base_strategy"].str.contains("FP_NEWS|FLAT", regex=True)
        if _nm.any():
            pool = pool[_nm].copy()
    else:
        _non_news = ~pool["base_strategy"].str.contains("FP_NEWS|FLAT|NEWS", regex=True)
        if _non_news.any():
            pool = pool[_non_news].copy()

    ranked = (
        pool.sort_values(["Ret_DD_Ratio", "Profit Factor", "Net PnL (USD)"], ascending=[False, False, False])
            .drop_duplicates(subset=["canon"], keep="first")
            .head(max_n)
    )
    presets = []
    for _, hr in ranked.iterrows():
        bname = str(hr["base_strategy"])
        if bname not in _manifest_idx.index:
            continue
        mr = _manifest_idx.loc[bname]
        if isinstance(mr, pd.DataFrame):
            mr = mr.iloc[0]
        ses = str(mr["session_mode"])
        ses_start_h = 8
        ses_end_h = 17 if ses == "LONDON_PLUS_OVERLAP" else 21
        tp_ov = _opt_float(mr.get("tp_atr_mult"), 4.0)
        tp_lny = _opt_float(mr.get("late_ny_tp_atr_mult"), tp_ov)
        tag = re.sub(r"[^A-Za-z0-9_]+", "_", str(hr["canon"])).strip("_")
        ev_pre = _opt_int(mr.get("event_pre_pause_minutes"), 0)
        ev_post = _opt_int(mr.get("event_post_pause_minutes"), 0)
        ev_flat = _opt_bool(mr.get("flatten_before_events"), False)
        ev_lead = _opt_int(mr.get("event_flatten_lead_minutes"), 5)
        presets.append({
            "tag": tag,
            "source_strategy": bname,
            "session_mode": ses,
            "ses_start_h": ses_start_h,
            "ses_end_h": ses_end_h,
            "use_m15": _opt_bool(mr.get("use_m15_filter"), True),
            "use_h1": _opt_bool(mr.get("use_h1_filter"), False),
            "use_orb": _opt_bool(mr.get("use_orb_complement"), False),
            "use_asian": _opt_bool(mr.get("use_asian_filter"), True),
            "sl_mult": _opt_float(mr.get("sl_atr_mult"), 2.0),
            "tp_overlap": tp_ov,
            "tp_late_ny": tp_lny,
            "adap_tp": _opt_float(mr.get("adaptive_low_atr_tp_mult"), 0.0),
            "adap_atr_thr": _opt_float(mr.get("adaptive_atr_threshold"), 3.50),
            "be_trig_r": _opt_float(mr.get("be_trigger_r"), 1.00),
            "be_lock_r": _opt_float(mr.get("be_lock_r"), 0.15),
            "tsl_mult": _opt_float(mr.get("trail_atr_mult"), 0.0),
            "max_hold": _opt_int(mr.get("max_hold_bars"), 12),
            "cooldown": _opt_int(mr.get("cooldown_bars"), 3),
            "ev_pre": ev_pre,
            "ev_post": ev_post,
            "ev_flat": ev_flat,
            "ev_lead": ev_lead,
            "holdout_pf": round(float(hr["Profit Factor"]), 2),
            "holdout_ret_dd": round(float(hr["Ret_DD_Ratio"]), 2),
            "holdout_trades": int(hr["Trades"]),
        })
    return presets

# ------------------------------------------------------------------------------
# 4. DYNAMICALLY DERIVE PROP-FIRM PROFILES FROM CELL 3 OUTPUT CSVs & GLOBALS
#    v44 UPGRADE: Separates FTMO into 4 dedicated plan folders (4 qualifying EAs each):
#      - FTMO_1Step_10K   ($10K | 3% DLL | 10% EoD Trailing | Best Day <=50%)
#      - FTMO_2Step_10K   ($10K | 5% DLL | 10% Static Floor | 4 Min Days/Phase)
#      - FTMO_Instant_5K  ($5K  | 3% DLL | 10% RT Closed-Bal Trailing, No Reset | <=30%)
#      - FTMO_Instant_10K ($10K | 3% DLL | 10% RT Closed-Bal Trailing, No Reset | <=30%)
#    Each FTMO plan selects its top 4 qualifying (Strategy, Risk_%) pairs directly
#    from Cell 3's M5_FTMO_CFD_OBJECTIVES_AUDIT_SUMMARY.csv +
#    M5_PROP_200PLUS_TRADES_EXCLUSIVE_SUMMARY.csv with plan-specific DD & risk caps.
# ------------------------------------------------------------------------------
def _load_cell3_ftmo_pool() -> pd.DataFrame:
    frames = []
    for fn in ("M5_FTMO_CFD_OBJECTIVES_AUDIT_SUMMARY.csv", "M5_PROP_200PLUS_TRADES_EXCLUSIVE_SUMMARY.csv"):
        p = REPORTS_DIR / fn
        if not p.exists():
            continue
        df = pd.read_csv(p, low_memory=False)
        if "Firm" in df.columns:
            df = df[df["Firm"].astype(str) == "FTMO_CFD"].copy()
        if not df.empty:
            df["_src_csv"] = fn
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    comb = pd.concat(frames, ignore_index=True, sort=False)
    comb = comb.drop_duplicates(subset=["Plan", "Dataset", "Strategy Log", "Size Spec"], keep="first").copy()
    comb["canon"] = comb["Strategy Log"].map(_canon_name)
    comb["risk_pct"] = pd.to_numeric(
        comb["Size Spec"].astype(str).str.extract(r"RISK_([0-9.]+)PCT")[0], errors="coerce"
    )
    comb["dd_used"] = pd.to_numeric(comb.get("DD Used (%)"), errors="coerce").fillna(999.0)
    comb["sharpe"] = pd.to_numeric(comb.get("Ann. Sharpe"), errors="coerce").fillna(0.0)
    comb["net_pnl"] = pd.to_numeric(comb.get("Net PnL ($)"), errors="coerce").fillna(0.0)
    comb["is_target_gate"] = (
        comb["Strategy Log"].astype(str).str.contains(TARGET_GATE_POLICY, na=False)
        | comb["Dataset"].astype(str).str.contains(TARGET_GATE_POLICY, na=False)
    )
    comb["is_non_news"] = ~comb["Strategy Log"].astype(str).str.contains("FP_NEWS|FLAT|NEWS", regex=True, na=False)
    return comb

_FTMO_CELL3_POOL = _load_cell3_ftmo_pool()

# Build canonical -> strategy preset lookup from all positive holdout non-news strategies
_ALL_NON_NEWS_PRESETS = _select_top_strategies(require_news_variant=False, max_n=50)
_PRESET_BY_CANON = {_canon_name(st["source_strategy"]): st for st in _ALL_NON_NEWS_PRESETS}

FTMO_PLAN_RULES = {
    "FTMO_1Step_10K": {
        "cell3_plan": "FTMO_1STEP_10K",
        "pass_prefixes": ("PASSED_1STEP",),
        "max_risk_pct": 1.00,       # Allow 1.00% only when Cell 3 DD <= dd_cap_strict (e.g. H1_TREND); else <= 0.75%
        "dd_cap": 50.0,
        "dd_cap_for_1pct": 40.0,
        "fallback_risk_pct": 0.75,
        "soft_daily_dd_pct": 2.40,  # 80% of 3% DLL
        "magic_base": 51100,
    },
    "FTMO_2Step_10K": {
        "cell3_plan": "FTMO_2STEP_10K",
        "pass_prefixes": ("PASSED_2STEP_FULL",),
        "max_risk_pct": 1.00,       # Static 10% MLL supports 0.75%-1.00% on low-DD strategies
        "dd_cap": 60.0,
        "dd_cap_for_1pct": 55.0,
        "fallback_risk_pct": 0.75,
        "soft_daily_dd_pct": 4.00,  # 80% of 5% DLL
        "magic_base": 51200,
    },
    "FTMO_Instant_5K": {
        "cell3_plan": "FTMO_INSTANT_5K",
        "pass_prefixes": ("PAYOUT_ELIGIBLE",),
        "max_risk_pct": 0.75,       # Hard cap <= 0.75% (1.00% breaches non-resetting RT trailing MLL post-payout)
        "dd_cap": 55.0,             # Keeps post-payout 5% buffer safe (steps high-DD strats down to 0.50%)
        "dd_cap_for_1pct": 0.0,
        "fallback_risk_pct": 0.50,
        "soft_daily_dd_pct": 2.40,  # 80% of 3% DLL
        "magic_base": 51300,
    },
    "FTMO_Instant_10K": {
        "cell3_plan": "FTMO_INSTANT_10K",
        "pass_prefixes": ("PAYOUT_ELIGIBLE",),
        "max_risk_pct": 0.75,       # Hard cap <= 0.75% (1.00% breaches non-resetting RT trailing MLL post-payout)
        "dd_cap": 55.0,             # Keeps post-payout 5% buffer safe (steps high-DD strats down to 0.50%)
        "dd_cap_for_1pct": 0.0,
        "fallback_risk_pct": 0.50,
        "soft_daily_dd_pct": 2.40,  # 80% of 3% DLL
        "magic_base": 51400,
    },
}

def _select_ftmo_plan_candidates(plan_key: str, max_n: int = MAX_STRATEGIES_PER_FIRM) -> list[dict]:
    """Select up to `max_n` qualifying (Strategy, Risk_%) configs for a specific FTMO plan from Cell 3 CSVs."""
    cfg = FTMO_PLAN_RULES[plan_key]
    selected: list[dict] = []
    used_canons: set[str] = set()

    if not _FTMO_CELL3_POOL.empty:
        sub = _FTMO_CELL3_POOL[
            (_FTMO_CELL3_POOL["Plan"].astype(str) == cfg["cell3_plan"])
            & _FTMO_CELL3_POOL["is_non_news"]
            & _FTMO_CELL3_POOL["canon"].isin(_PRESET_BY_CANON.keys())
            & _FTMO_CELL3_POOL["risk_pct"].notna()
            & (_FTMO_CELL3_POOL["risk_pct"] <= cfg["max_risk_pct"] + 1e-9)
        ].copy()

        if not sub.empty:
            sub["is_pass"] = sub["Status"].astype(str).str.startswith(cfg["pass_prefixes"])
            sub["is_breach"] = sub["Status"].astype(str).str.contains("BREACH", na=False)
            breached_pairs = set(zip(sub.loc[sub["is_breach"], "canon"], sub.loc[sub["is_breach"], "risk_pct"]))

            qual = sub[sub["is_pass"]].copy()
            if not qual.empty:
                qual["zero_breach"] = [((c, r) not in breached_pairs) for c, r in zip(qual["canon"], qual["risk_pct"])]
                # Enforce stricter DD cap for 1.00% risk so only ultra-low-DD champions (e.g. H1_TREND) can run 1.00%
                qual["safe_dd"] = np.where(
                    qual["risk_pct"] >= 0.99,
                    qual["dd_used"] <= cfg["dd_cap_for_1pct"],
                    qual["dd_used"] <= cfg["dd_cap"],
                )
                ranked = (
                    qual.sort_values(
                        ["zero_breach", "safe_dd", "is_target_gate", "sharpe", "net_pnl", "dd_used"],
                        ascending=[False, False, False, False, False, True],
                    )
                    .drop_duplicates(subset=["canon"], keep="first")
                    .head(max_n)
                )
                for _, row in ranked.iterrows():
                    cn = str(row["canon"])
                    st = dict(_PRESET_BY_CANON[cn])
                    rk = round(float(row["risk_pct"]), 2)
                    # Final safety clamp if even the best qualifying row exceeded dd_cap at >0.50% risk
                    if not bool(row["safe_dd"]) and rk > cfg["fallback_risk_pct"]:
                        rk = cfg["fallback_risk_pct"]
                    st["risk_pct_override"] = rk
                    st["plan_provenance"] = (
                        f"{row['_src_csv']} ({cfg['cell3_plan']} | {row['Size Spec']} -> "
                        f"Sharpe={row['sharpe']:.2f}, DD={row['dd_used']:.1f}%, {row['Status']})"
                    )
                    selected.append(st)
                    used_canons.add(cn)

    # Fill any remaining slots (up to max_n) from top holdout non-news strategies using safe fallback risk
    if len(selected) < max_n:
        for st_base in _ALL_NON_NEWS_PRESETS:
            cn = _canon_name(st_base["source_strategy"])
            if cn in used_canons:
                continue
            st = dict(st_base)
            st["risk_pct_override"] = cfg["fallback_risk_pct"]
            st["plan_provenance"] = (
                f"Holdout fallback ({cfg['cell3_plan']} safe default Risk={cfg['fallback_risk_pct']:.2f}%, "
                f"PF={st['holdout_pf']}, RetDD={st['holdout_ret_dd']})"
            )
            selected.append(st)
            used_canons.add(cn)
            if len(selected) >= max_n:
                break

    return selected[:max_n]

_fpz_df = _req_csv("M5_FUNDINGPIPS_ZERO_SIMULATION_SUMMARY.csv")
_fpz_elig = _fpz_df[_fpz_df["Status"].astype(str).str.startswith("PAYOUT_ELIGIBLE") & _fpz_df["Size Spec"].astype(str).str.startswith("AUTO_FLOAT_")].copy()
if not _fpz_elig.empty:
    _fpz_best_spec = str(_fpz_elig.groupby("Size Spec")["Net PnL ($)"].count().sort_values(ascending=False).index[0])
    _m_fpz = re.search(r"AUTO_FLOAT_(\d{3})", _fpz_best_spec)
    FPZ_OPT_RISK_PCT = round(int(_m_fpz.group(1)) / 100.0, 2) if _m_fpz else 0.40
    FPZ_PROVENANCE = f"M5_FUNDINGPIPS_ZERO_SIMULATION_SUMMARY.csv (Most payout-eligible spec: {_fpz_best_spec})"
else:
    FPZ_OPT_RISK_PCT = 0.40
    FPZ_PROVENANCE = "M5_FUNDINGPIPS_ZERO_SIMULATION_SUMMARY.csv (fallback AUTO_FLOAT_040)"

FP_DAILY_LIM   = float(globals().get("FP_DAILY_LOSS_PCT", 3.0))
FP_OPEN_LIM    = float(globals().get("FP_MAX_OPEN_RISK_PCT", 1.0))
FP_UTC_OFF     = int(globals().get("FP_PLATFORM_UTC_OFFSET_H", 3))
FP_NEWS_WIN    = int(round(float(globals().get("FP_NEWS_PROHIBITED_WINDOW_MIN", 10.0))))
HB_DAYS_VAL    = int(globals().get("LABS_HEARTBEAT_DAYS", 25))

_sb_path = REPORTS_DIR / "M5_FUNDINGPIPS_LABS001_SOFT_BREAKER_FRONTIER.csv"
if _sb_path.exists():
    _sb_df = pd.read_csv(_sb_path)
    _sb_on = _sb_df[_sb_df["Soft Breaker"].astype(str) != "OFF"].copy()
    _sb_cand = _sb_on[(_sb_on["Eval_Pass_%"] >= 85.0) & (_sb_on["Avg_Net85_USD"] > 0.0) & (_sb_on["Zero_Breach_%"] >= 40.0)].copy()
    if _sb_cand.empty:
        _sb_cand = _sb_on[(_sb_on["Eval_Pass_%"] >= 85.0) & (_sb_on["Avg_Net85_USD"] > 0.0)].copy()
    if _sb_cand.empty:
        _sb_cand = _sb_on.copy()
    _sb_best = _sb_cand.sort_values(["Avg_Net85_USD", "Avg_Ann_Sharpe", "Eval_Pass_%"], ascending=[False, False, False]).iloc[0]
    _m_rk = re.search(r"RISK_([0-9.]+)PCT", str(_sb_best["Size Spec"]))
    LABS_OPT_RISK_PCT = float(_m_rk.group(1)) if _m_rk else 0.35
    LABS_OPT_SB_PCT   = float(str(_sb_best["Soft Breaker"]).replace("%", ""))
    LABS_PROVENANCE   = (
        f"M5_FUNDINGPIPS_LABS001_SOFT_BREAKER_FRONTIER.csv "
        f"({_sb_best['Size Spec']} + SB={_sb_best['Soft Breaker']} -> EvalPass={_sb_best['Eval_Pass_%']}%, ZeroBreach={_sb_best['Zero_Breach_%']}%, AvgNet85=${_sb_best['Avg_Net85_USD']:.0f})"
    )
else:
    _rf_df = _req_csv("M5_FUNDINGPIPS_LABS001_RISK_FRONTIER.csv")
    _rf_best = _rf_df.sort_values(["Avg_Net85_USD", "Eval_Pass_%"], ascending=[False, False]).iloc[0]
    _m_rk = re.search(r"RISK_([0-9.]+)PCT", str(_rf_best["Size Spec"]))
    LABS_OPT_RISK_PCT = float(_m_rk.group(1)) if _m_rk else 0.35
    LABS_OPT_SB_PCT   = round(float(globals().get("LABS_DAILY_LOSS_PCT", 1.0)) * 0.50, 2)
    LABS_PROVENANCE   = f"M5_FUNDINGPIPS_LABS001_RISK_FRONTIER.csv ({_rf_best['Size Spec']})"

LABS_NEWS_WIN = int(round(float(globals().get("LABS_NEWS_DEDUCT_MINUTES", 5))))

PROP_PROFILES = {}
for _ftmo_key, _ftmo_cfg in FTMO_PLAN_RULES.items():
    PROP_PROFILES[_ftmo_key] = {
        "folder": _ftmo_key,
        "ftmo_plan_key": _ftmo_key,
        "require_news_strat": False,
        "risk_pct": _ftmo_cfg["fallback_risk_pct"],  # Overridden per-strategy by Cell 3 selection
        "fixed_lot": 0.01,
        "soft_daily_dd_pct": _ftmo_cfg["soft_daily_dd_pct"],
        "daily_profit_cap_pct": 0.00,
        "max_open_float_dd_pct": 0.00,
        "daily_reset_utc_offset": 1,
        "use_news_lock": False,
        "news_pre_min": 0,
        "news_post_min": 0,
        "news_flat_lead_min": 0,
        "flatten_daily_close": True,
        "heartbeat_days": 0,
        "magic_base": _ftmo_cfg["magic_base"],
        "provenance": f"Per-strategy Cell 3 selection ({_ftmo_cfg['cell3_plan']}, DD<={_ftmo_cfg['dd_cap']:.0f}%, MaxRisk<={_ftmo_cfg['max_risk_pct']:.2f}%)",
    }

PROP_PROFILES["FundingPips_Zero"] = {
    "folder": "FundingPips_Zero",
    "ftmo_plan_key": None,
    "require_news_strat": True,
    "risk_pct": FPZ_OPT_RISK_PCT,
    "fixed_lot": 0.01,
    "soft_daily_dd_pct": round(FP_DAILY_LIM * 0.67, 2),
    "daily_profit_cap_pct": 0.50,
    "max_open_float_dd_pct": round(FP_OPEN_LIM * 0.85, 2),
    "daily_reset_utc_offset": FP_UTC_OFF,
    "use_news_lock": True,
    "news_pre_min": FP_NEWS_WIN + 10,
    "news_post_min": FP_NEWS_WIN + 5,
    "news_flat_lead_min": FP_NEWS_WIN + 5,
    "flatten_daily_close": True,
    "heartbeat_days": HB_DAYS_VAL,
    "magic_base": 52000,
    "provenance": FPZ_PROVENANCE,
}

PROP_PROFILES["FundingPips_Labs001"] = {
    "folder": "FundingPips_Labs001",
    "ftmo_plan_key": None,
    "require_news_strat": False,
    "risk_pct": LABS_OPT_RISK_PCT,
    "fixed_lot": 0.01,
    "soft_daily_dd_pct": LABS_OPT_SB_PCT,
    "daily_profit_cap_pct": 0.00,
    "max_open_float_dd_pct": round(FP_OPEN_LIM * 0.85, 2),
    "daily_reset_utc_offset": FP_UTC_OFF,
    "use_news_lock": True,
    "news_pre_min": LABS_NEWS_WIN,
    "news_post_min": LABS_NEWS_WIN,
    "news_flat_lead_min": LABS_NEWS_WIN,
    "flatten_daily_close": True,
    "heartbeat_days": HB_DAYS_VAL,
    "magic_base": 53000,
    "provenance": LABS_PROVENANCE,
}

MQL5_TEMPLATE = """//+------------------------------------------------------------------+
//| {ea_name}.mq5
//| Auto-generated by GoldRegime_X Notebook (Cell 5 v44 — 4 Separated FTMO Plans + Per-Strategy Risk)
//| Profile: {firm_name} | Source Strategy: {source_strategy}
//| Gate: {gate_policy} (GK<={gk_cap:.4f}, H<={hurst_cap:.4f}) + 20d ATR_REL_VOL
//| Risk Provenance: {provenance}
//+------------------------------------------------------------------+
#property strict
#include <Trade\\Trade.mqh>

CTrade trade;

//--- Core Strategy Inputs (Auto-Synced from M5_ML_SELECTED_STRATEGIES_MANIFEST.csv)
input long   InpMagic                 = {magic};
input double InpRiskPct               = {risk_pct:.2f};    // % Balance risk per trade (0 = Fixed Lot)
input double InpFixedLot              = {fixed_lot:.2f};   // Used if InpRiskPct <= 0
input int    InpSessionStartUTC       = {ses_start_h};     // Session start hour UTC (evaluated on signal_dt = bar1 close)
input int    InpSessionEndUTC         = {ses_end_h};       // Session end hour UTC (21 = <=21:00; <21 = <end:00)
input double InpSL_ATR                = {sl_mult:.2f};
input double InpTP_Overlap_ATR        = {tp_overlap:.2f};  // 08:00-17:00 UTC (signal_dt)
input double InpTP_LateNY_ATR         = {tp_late_ny:.2f};  // 17:00-21:00 UTC (signal_dt)
input double InpAdaptiveLowATR_TP     = {adap_tp:.2f};     // >0 caps TP when ATR < InpAdaptiveATRThreshold
input double InpAdaptiveATRThreshold  = {adap_atr_thr:.2f};
input double InpBE_Trigger_R          = {be_trig_r:.2f};
input double InpBE_Lock_R             = {be_lock_r:.2f};
input double InpTSL_ATR               = {tsl_mult:.2f};
input int    InpMaxHoldBars           = {max_hold};
input int    InpCooldownBars          = {cooldown};

//--- Filters & Econometric Gate (Auto-Synced from Cell 1 & Cell 3B CSVs)
input bool   InpUseVWAPFilter         = true;              // Daily Anchored UTC VWAP alignment
input bool   InpUseAsianFilter        = {use_asian};       // Asian Range (weekday_open 00:00-07:55 signal_dt UTC)
input bool   InpUseATRRelVolFilter    = true;              // NATR(14) > 20-day rolling median (ATR_REL_VOL)
input bool   InpUseM15Trend           = {use_m15};
input bool   InpUseH1Trend            = {use_h1};
input bool   InpUseORBComplement      = {use_orb};
input double InpMinATR_USD            = {min_atr:.2f};
input double InpMinNATR               = {min_natr:.4f};
input double InpMaxGKVolRatio         = {gk_cap:.4f};
input double InpMaxHurstProxy         = {hurst_cap:.4f};
input double InpMaxSpreadATRFrac      = 0.25;              // Live spread cap (skip entry if spread > 25% of ATR14)
input bool   InpEnforceSpreadInTester = false;             // Disable in Strategy Tester for Python backtest parity

//--- Prop-Firm Risk & Compliance Guards ({firm_name})
input int    InpTesterBrokerUTCOffset = {broker_utc_off};  // Used ONLY in Strategy Tester (Live uses TimeGMT())
input int    InpDailyResetUTCOffset   = {daily_offset};    // UTC+3 for FundingPips, UTC+1 for FTMO
input double InpSoftDailyDDPct        = {soft_dd:.2f};     // Pause new entries on daily loss >= % (0=OFF)
input double InpDailyProfitCapPct     = {day_prof_cap:.2f}; // Pause new entries on daily profit >= % to protect Consistency (0=OFF)
input double InpMaxOpenFloatDDPct     = {float_dd:.2f};    // Emergency floating PnL flatten (0=OFF)
input bool   InpUseNewsLock           = {use_news};        // Pause/flatten around High-Impact USD events
input bool   InpEnforceNewsInTester   = {news_in_tester};  // Match Python Cell 3B log (true for FP_NEWS/FLAT strategies)
input int    InpNewsPreMin            = {news_pre};
input int    InpNewsPostMin           = {news_post};
input int    InpNewsFlatLeadMin       = {news_flat_lead};  // Flatten open trade N minutes before HIGH-impact USD event
input bool   InpFlattenDailyClose     = {flat_daily};      // Auto-close before NY daily close (no overnight)
input bool   InpEnforceHolidaysET     = true;              // Match Python MAJOR_MARKET_HOLIDAYS_ET lock/flatten
input int    InpFriBlockETMin         = {fri_block_et};    // Friday entry block (minutes from 00:00 ET, 15:30=930)
input int    InpFriFlatETMin          = {fri_flat_et};     // Friday forced flatten (minutes from 00:00 ET, 16:30=990)
input int    InpDailyBlockETMin       = {daily_block_et};  // Daily entry block (minutes from 00:00 ET, 16:00=960)
input int    InpDailyFlatETMin        = {daily_flat_et};   // Daily forced flatten (minutes from 00:00 ET, 16:45=1005)
input int    InpHeartbeatDays         = {hb_days};         // Micro-trade if N days pass w/o closed trade (0=OFF)

//--- Indicator Handles (EMAs match pandas ewm(span=N, adjust=False))
int hEMA20_M5 = INVALID_HANDLE, hEMA50_M5 = INVALID_HANDLE;
int hEMA20_M15 = INVALID_HANDLE, hEMA50_M15 = INVALID_HANDLE;
int hEMA20_H1 = INVALID_HANDLE, hEMA50_H1 = INVALID_HANDLE;

//--- State Variables
datetime g_lastBarTime = 0;
datetime g_nextAllowedEntryTime = 0;
datetime g_entryBarTime = 0;
double   g_entryPrice = 0.0, g_entryRefBid = 0.0, g_bestFavPx = 0.0;
double   g_entryATR = 0.0, g_initialSLDist = 0.0, g_initialTPDist = 0.0;
bool     g_beActive = false, g_tslActive = false;
bool     g_wasInPos = false;
int      g_curResetDay = -1;
double   g_dayStartEquity = 0.0;
bool     g_dailyPaused = false;
int      g_orbLdnTakenDay = -1, g_orbNyTakenDay = -1;
int      g_srvToUtcSec = 0;

//--- Tester News Calendar Cache (loaded from Common\\Files\\GRX_USD_HIGH_NEWS_UTC.txt)
long     g_testerNewsUtc[];
int      g_testerNewsCount = 0;

int ComputeBrokerToUTCSec()
{{
   if(MQLInfoInteger(MQL_TESTER))
      return InpTesterBrokerUTCOffset * 3600;
   int diff = (int)(TimeCurrent() - TimeGMT());
   return (int)MathRound((double)diff / 900.0) * 900;
}}

datetime ServerToUTC(datetime srvTime) {{ return srvTime - g_srvToUtcSec; }}
datetime NowUTC()
{{
   if(MQLInfoInteger(MQL_TESTER))
      return TimeCurrent() - InpTesterBrokerUTCOffset * 3600;
   return TimeGMT();
}}

//--- Exact US Daylight Saving Time (2nd Sunday in March -> 1st Sunday in November)
bool IsUSDaylightSaving(datetime utcTime)
{{
   MqlDateTime dt; TimeToStruct(utcTime, dt);
   if(dt.mon < 3 || dt.mon > 11) return false;
   if(dt.mon > 3 && dt.mon < 11) return true;
   int prevSun = dt.day - dt.day_of_week;
   if(dt.mon == 3) return (prevSun >= 8);
   return (prevSun <= 0);
}}

datetime UTCToETTime(datetime utcTime)
{{
   int offsetH = IsUSDaylightSaving(utcTime) ? 4 : 5;
   return utcTime - offsetH * 3600;
}}

int UTCToETMinutes(datetime utcTime)
{{
   MqlDateTime edt; TimeToStruct(UTCToETTime(utcTime), edt);
   return edt.hour * 60 + edt.min;
}}

int UTCToETDayOfWeek(datetime utcTime)
{{
   MqlDateTime edt; TimeToStruct(UTCToETTime(utcTime), edt);
   return edt.day_of_week;
}}

//--- Exact Python Cell 2 Parity: _build_major_market_holidays (ET calendar date)
bool IsMajorMarketHolidayET(datetime utcTime)
{{
   if(!InpEnforceHolidaysET) return false;
   MqlDateTime dt; TimeToStruct(UTCToETTime(utcTime), dt);
   int y = dt.year, m = dt.mon, d = dt.day, dow = dt.day_of_week;

   if(m == 1  && (d == 1 || d == 2)) return true;
   if(m == 12 && (d == 24 || d == 25 || d == 26 || d == 31)) return true;
   if(m == 7  && d == 4) return true;
   if(m == 7  && d == 3 && dow == 5) return true; // Jul 4 on Sat -> observed Fri Jul 3
   if(m == 7  && d == 5 && dow == 1) return true; // Jul 4 on Sun -> observed Mon Jul 5
   if(m == 5  && dow == 1 && d >= 25) return true; // Memorial Day (last Mon of May)
   if(m == 9  && dow == 1 && d <= 7)  return true; // Labor Day (1st Mon of Sep)
   if(m == 11 && dow == 4 && d >= 22 && d <= 28) return true; // Thanksgiving (4th Thu of Nov)
   if(m == 11 && dow == 5 && d >= 23 && d <= 29) return true; // Day after Thanksgiving

   // Good Friday = Easter Sunday - 2 days (Meeus/Jones/Butcher Gregorian algorithm)
   if(m == 3 || m == 4)
   {{
      int a = y % 19, b = y / 100, c = y % 100;
      int dd = b / 4, ee = b % 4, f = (b + 8) / 25, g = (b - f + 1) / 3;
      int h = (19 * a + b - dd - g + 15) % 30;
      int i = c / 4, k = c % 4;
      int l = (32 + 2 * ee + 2 * i - h - k) % 7;
      int mm = (a + 11 * h + 22 * l) / 451;
      int eMon = (h + l - 7 * mm + 114) / 31;
      int eDay = ((h + l - 7 * mm + 114) % 31) + 1;
      MqlDateTime edt; ZeroMemory(edt);
      edt.year = y; edt.mon = eMon; edt.day = eDay;
      datetime gf = StructToTime(edt) - 2 * 86400;
      MqlDateTime gdt; TimeToStruct(gf, gdt);
      if(m == gdt.mon && d == gdt.day) return true;
   }}
   return false;
}}

bool IsMarketLockedET(datetime utcTime)
{{
   if(IsMajorMarketHolidayET(utcTime)) return true;
   int dow = UTCToETDayOfWeek(utcTime);
   int mins = UTCToETMinutes(utcTime);
   if(dow == 0 || dow == 6) return true;
   if(dow == 5 && mins >= InpFriBlockETMin) return true;
   return false;
}}

double GetBuf(int handle, int buf, int shift)
{{
   double v[1];
   if(CopyBuffer(handle, buf, shift, 1, v) <= 0) return EMPTY_VALUE;
   return v[0];
}}

int VolumeDigits(double step)
{{
   if(step <= 0) return 2;
   int d = 0;
   while(step < 1.0 && d < 6) {{ step *= 10.0; d++; }}
   return d;
}}

void LoadTesterNewsCalendar()
{{
   g_testerNewsCount = 0;
   ArrayResize(g_testerNewsUtc, 0);
   if(!InpUseNewsLock || !InpEnforceNewsInTester || !MQLInfoInteger(MQL_TESTER)) return;

   int fh = FileOpen("GRX_USD_HIGH_NEWS_UTC.txt", FILE_READ | FILE_TXT | FILE_ANSI | FILE_COMMON);
   if(fh == INVALID_HANDLE)
      fh = FileOpen("GRX_USD_HIGH_NEWS_UTC.txt", FILE_READ | FILE_TXT | FILE_ANSI);
   if(fh == INVALID_HANDLE)
   {{
      Print("[WARN] GRX_USD_HIGH_NEWS_UTC.txt not found in Common\\Files! News lock disabled in Tester.");
      return;
   }}

   int cap = 4096;
   ArrayResize(g_testerNewsUtc, cap);
   while(!FileIsEnding(fh))
   {{
      string line = FileReadString(fh);
      StringTrimLeft(line); StringTrimRight(line);
      if(StringLen(line) == 0) continue;
      long ts = StringToInteger(line);
      if(ts <= 0) continue;
      if(g_testerNewsCount >= cap) {{ cap *= 2; ArrayResize(g_testerNewsUtc, cap); }}
      g_testerNewsUtc[g_testerNewsCount++] = ts;
   }}
   FileClose(fh);
   ArrayResize(g_testerNewsUtc, g_testerNewsCount);
   ArraySort(g_testerNewsUtc);
}}

//--- Exact Python Cell 2 Parity: 14-bar SMA ATR(14) & 14-bar SMA ADX/+DI/-DI
bool ComputeSmaAtrAdx(double &atr14Out, double &adx14Out, double &pdiOut, double &mdiOut)
{{
   MqlRates r[];
   ArraySetAsSeries(r, true);
   int copied = CopyRates(_Symbol, PERIOD_M5, 1, 32, r);
   if(copied < 30) return false;

   double tr[30], pdm[30], mdm[30];
   for(int i = 0; i < 29; i++)
   {{
      double hl = r[i].high - r[i].low;
      double hc = MathAbs(r[i].high - r[i+1].close);
      double lc = MathAbs(r[i].low  - r[i+1].close);
      tr[i] = MathMax(hl, MathMax(hc, lc));

      double up = r[i].high - r[i+1].high;
      double dn = r[i+1].low - r[i].low;
      pdm[i] = (up > dn && up > 0.0) ? up : 0.0;
      mdm[i] = (dn > up && dn > 0.0) ? dn : 0.0;
   }}

   double dxSum = 0.0;
   for(int k = 0; k < 14; k++)
   {{
      double sTR = 0.0, sP = 0.0, sM = 0.0;
      for(int j = 0; j < 14; j++)
      {{
         sTR += tr[k + j];
         sP  += pdm[k + j];
         sM  += mdm[k + j];
      }}
      double atr_k = sTR / 14.0;
      double pdi_k = (atr_k > 1e-9) ? (100.0 * (sP / 14.0) / atr_k) : 0.0;
      double mdi_k = (atr_k > 1e-9) ? (100.0 * (sM / 14.0) / atr_k) : 0.0;
      double diSum = pdi_k + mdi_k;
      double dx_k  = (diSum > 1e-9) ? (100.0 * MathAbs(pdi_k - mdi_k) / diSum) : 0.0;
      dxSum += dx_k;
      if(k == 0) {{ atr14Out = atr_k; pdiOut = pdi_k; mdiOut = mdi_k; }}
   }}
   adx14Out = dxSum / 14.0;
   return (atr14Out > 0.0);
}}

void RecoverOpenPositionState()
{{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {{
      ulong ticket = PositionGetTicket(i);
      if(PositionSelectByTicket(ticket))
      {{
         if(PositionGetString(POSITION_SYMBOL) == _Symbol && PositionGetInteger(POSITION_MAGIC) == InpMagic)
         {{
            g_entryPrice    = PositionGetDouble(POSITION_PRICE_OPEN);
            g_entryRefBid   = g_entryPrice;
            g_bestFavPx     = g_entryPrice;
            datetime pt     = (datetime)PositionGetInteger(POSITION_TIME);
            g_entryBarTime  = pt - (pt % 300);
            double sl       = PositionGetDouble(POSITION_SL);
            double tp       = PositionGetDouble(POSITION_TP);
            double atr = 0.0, adx = 0.0, pdi = 0.0, mdi = 0.0;
            bool okAtr      = ComputeSmaAtrAdx(atr, adx, pdi, mdi);
            g_entryATR      = (okAtr && atr > 0) ? atr : MathMax(InpMinATR_USD, 2.5);
            g_initialSLDist = (sl > 0) ? MathAbs(g_entryPrice - sl) : (InpSL_ATR * g_entryATR);
            g_initialTPDist = (tp > 0) ? MathAbs(tp - g_entryPrice) : (InpTP_Overlap_ATR * g_entryATR);
            long ptype      = PositionGetInteger(POSITION_TYPE);
            g_beActive      = (ptype == POSITION_TYPE_BUY && sl >= g_entryPrice) || (ptype == POSITION_TYPE_SELL && sl > 0 && sl <= g_entryPrice);
            g_tslActive     = g_beActive;
            g_wasInPos      = true;
            return;
         }}
      }}
   }}
}}

//--- Enforce Exact Python Cooldown: next_free_idx = exit_idx + cooldown -> entry_idx >= exit_idx + cooldown + 1
void SyncClosedPositionCooldown()
{{
   datetime nowSrv = TimeCurrent();
   datetime closeBar = iTime(_Symbol, PERIOD_M5, 0);
   if(HistorySelect(nowSrv - 7200, nowSrv + 60))
   {{
      for(int i = HistoryDealsTotal() - 1; i >= 0; i--)
      {{
         ulong tk = HistoryDealGetTicket(i);
         if(HistoryDealGetString(tk, DEAL_SYMBOL) == _Symbol
            && HistoryDealGetInteger(tk, DEAL_MAGIC) == InpMagic
            && HistoryDealGetInteger(tk, DEAL_ENTRY) == DEAL_ENTRY_OUT)
         {{
            datetime dtOut = (datetime)HistoryDealGetInteger(tk, DEAL_TIME);
            closeBar = dtOut - (dtOut % 300);
            break;
         }}
      }}
   }}
   datetime candNext = closeBar + (InpCooldownBars + 1) * 300;
   if(candNext > g_nextAllowedEntryTime) g_nextAllowedEntryTime = candNext;
   g_entryBarTime = 0; g_bestFavPx = 0.0; g_initialTPDist = 0.0;
   g_beActive = false; g_tslActive = false; g_wasInPos = false;
}}

int OnInit()
{{
   trade.SetExpertMagicNumber(InpMagic);
   trade.SetTypeFillingBySymbol(_Symbol);
   trade.SetDeviationInPoints(30);

   hEMA20_M5  = iMA(_Symbol, PERIOD_M5,  20, 0, MODE_EMA, PRICE_CLOSE);
   hEMA50_M5  = iMA(_Symbol, PERIOD_M5,  50, 0, MODE_EMA, PRICE_CLOSE);
   hEMA20_M15 = iMA(_Symbol, PERIOD_M15, 20, 0, MODE_EMA, PRICE_CLOSE);
   hEMA50_M15 = iMA(_Symbol, PERIOD_M15, 50, 0, MODE_EMA, PRICE_CLOSE);
   hEMA20_H1  = iMA(_Symbol, PERIOD_H1,  20, 0, MODE_EMA, PRICE_CLOSE);
   hEMA50_H1  = iMA(_Symbol, PERIOD_H1,  50, 0, MODE_EMA, PRICE_CLOSE);
   if(hEMA20_M5==INVALID_HANDLE || hEMA50_M5==INVALID_HANDLE
      || hEMA20_M15==INVALID_HANDLE || hEMA50_M15==INVALID_HANDLE || hEMA20_H1==INVALID_HANDLE || hEMA50_H1==INVALID_HANDLE)
      return(INIT_FAILED);

   g_srvToUtcSec = ComputeBrokerToUTCSec();
   g_dayStartEquity = AccountInfoDouble(ACCOUNT_EQUITY);
   LoadTesterNewsCalendar();
   RecoverOpenPositionState();

   if(InpUseNewsLock && !MQLInfoInteger(MQL_TESTER))
   {{
      MqlCalendarValue testVals[];
      int cnt = CalendarValueHistory(testVals, TimeCurrent() - 7*86400, TimeCurrent() + 7*86400, "US");
      Print("[INIT] Broker=", AccountInfoString(ACCOUNT_COMPANY), " | Symbol=", _Symbol,
            " | ServerOffset=", g_srvToUtcSec/3600.0, "h | US Calendar Events (+/-7d)=", cnt);
   }}
   return(INIT_SUCCEEDED);
}}

void OnDeinit(const int reason)
{{
   IndicatorRelease(hEMA20_M5); IndicatorRelease(hEMA50_M5);
   IndicatorRelease(hEMA20_M15); IndicatorRelease(hEMA50_M15);
   IndicatorRelease(hEMA20_H1); IndicatorRelease(hEMA50_H1);
}}

void CloseAllMyPositions(string reason)
{{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {{
      ulong ticket = PositionGetTicket(i);
      if(PositionSelectByTicket(ticket))
      {{
         if(PositionGetString(POSITION_SYMBOL) == _Symbol && PositionGetInteger(POSITION_MAGIC) == InpMagic)
         {{
            Print("[FLATTEN] ", reason, " | Ticket=", ticket);
            trade.PositionClose(ticket);
            datetime candNext = iTime(_Symbol, PERIOD_M5, 0) + (InpCooldownBars + 1) * 300;
            if(candNext > g_nextAllowedEntryTime) g_nextAllowedEntryTime = candNext;
            g_entryBarTime = 0; g_bestFavPx = 0.0; g_initialTPDist = 0.0;
            g_beActive = false; g_tslActive = false; g_wasInPos = false;
         }}
      }}
   }}
}}

bool HasOpenPosition(ulong &ticketOut, long &dirOut, double &myFloatPnL)
{{
   myFloatPnL = 0.0;
   bool found = false;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {{
      ulong ticket = PositionGetTicket(i);
      if(PositionSelectByTicket(ticket))
      {{
         if(PositionGetString(POSITION_SYMBOL) == _Symbol && PositionGetInteger(POSITION_MAGIC) == InpMagic)
         {{
            ticketOut = ticket;
            dirOut = (PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY) ? 1 : -1;
            myFloatPnL += PositionGetDouble(POSITION_PROFIT) + PositionGetDouble(POSITION_SWAP);
            found = true;
         }}
      }}
   }}
   return found;
}}

bool IsInHighImpactUSDNewsWindow(int preMin, int postMin, datetime refUtc = 0)
{{
   if(!InpUseNewsLock) return false;
   if(preMin <= 0 && postMin <= 0) return false;

   if(MQLInfoInteger(MQL_TESTER))
   {{
      if(!InpEnforceNewsInTester || g_testerNewsCount <= 0) return false;
      long nowU = (long)((refUtc > 0) ? refUtc : NowUTC());
      long winLo = nowU - (long)postMin * 60;
      long winHi = nowU + (long)preMin * 60;
      int lo = 0, hi = g_testerNewsCount - 1;
      while(lo <= hi)
      {{
         int mid = (lo + hi) / 2;
         long evT = g_testerNewsUtc[mid];
         if(evT >= winLo && evT <= winHi) return true;
         if(evT < winLo) lo = mid + 1;
         else hi = mid - 1;
      }}
      return false;
   }}

   datetime nowSrv = TimeCurrent();
   MqlCalendarValue values[];
   if(CalendarValueHistory(values, nowSrv - postMin * 60, nowSrv + preMin * 60, "US") > 0)
   {{
      for(int i = 0; i < ArraySize(values); i++)
      {{
         MqlCalendarEvent ev;
         if(CalendarEventById(values[i].event_id, ev) && ev.importance == CALENDAR_IMPORTANCE_HIGH)
            return true;
      }}
   }}
   return false;
}}

//--- Daily Anchored UTC VWAP (bar open date) + Asian Range (weekday_open signal_dt = bar close)
//    CRITICAL PARITY FIX: Excludes Sunday-evening ET (Mon 00:00-03:55/04:55 UTC) & post-holiday ET
//    bars from Asian High/Low, matching Python's `is_asian = is_weekday_open & (0 <= sig < 8)`.
bool ComputeDailyVWAPAndAsian(double &vwapOut, bool &asianBullOk, bool &asianBearOk)
{{
   MqlRates r[];
   ArraySetAsSeries(r, true);
   int copied = CopyRates(_Symbol, PERIOD_M5, 1, 300, r);
   if(copied < 20) return false;

   datetime bar1OpenUtc = ServerToUTC(r[0].time);
   datetime bar1SigUtc  = bar1OpenUtc + 300;
   MqlDateTime dOpen0, dSig0;
   TimeToStruct(bar1OpenUtc, dOpen0);
   TimeToStruct(bar1SigUtc,  dSig0);
   int curOpenDay = dOpen0.day_of_year;
   int curSigDay  = dSig0.day_of_year;

   double sumPV = 0.0, sumV = 0.0;
   double asianHi = -1e9, asianLo = 1e9;
   double ldnNyHi = -1e9, ldnNyLo = 1e9;
   bool hasAsian = false;

   for(int i = copied - 1; i >= 0; i--)
   {{
      datetime tOpen = ServerToUTC(r[i].time);
      datetime tSig  = tOpen + 300;
      MqlDateTime dOpen, dSig;
      TimeToStruct(tOpen, dOpen);
      TimeToStruct(tSig,  dSig);

      if(dOpen.day_of_year == curOpenDay)
      {{
         double tp = (r[i].high + r[i].low + r[i].close) / 3.0;
         double vol = (double)MathMax(r[i].tick_volume, (long)1);
         sumPV += tp * vol;
         sumV  += vol;
      }}

      if(dSig.day_of_year == curSigDay && !IsMarketLockedET(tOpen) && !IsMarketLockedET(tSig))
      {{
         int scMin = dSig.hour * 60 + dSig.min;
         if(scMin < 8 * 60)
         {{
            asianHi = MathMax(asianHi, r[i].high);
            asianLo = MathMin(asianLo, r[i].low);
            hasAsian = true;
         }}
         else if(scMin >= 8 * 60 && scMin <= 21 * 60)
         {{
            ldnNyHi = MathMax(ldnNyHi, r[i].high);
            ldnNyLo = MathMin(ldnNyLo, r[i].low);
         }}
      }}
   }}

   vwapOut = (sumV > 0.0) ? (sumPV / sumV) : r[0].close;
   if(!hasAsian) {{ asianBullOk = false; asianBearOk = false; return true; }}

   double c1 = r[0].close;
   bool sweptLow  = (ldnNyLo < asianLo);
   bool sweptHigh = (ldnNyHi > asianHi);
   asianBullOk = (c1 > asianHi) || (sweptLow && c1 > asianLo);
   asianBearOk = (c1 < asianLo) || (sweptHigh && c1 < asianHi);
   return true;
}}

//--- Single-Pass Volatility Gate: Hurst Proxy + 20d GK Cap + 20d ATR_REL_VOL Expansion
bool EvaluateVolGates(bool &atrRelVolOkOut)
{{
   atrRelVolOkOut = !InpUseATRRelVolFilter;
   MqlRates r[];
   ArraySetAsSeries(r, true);
   int need = 5800;
   int copied = CopyRates(_Symbol, PERIOD_M5, 1, need, r);
   if(copied < 320) return true;

   double r1[48], r4[48], m1 = 0, m4 = 0;
   for(int i = 0; i < 48; i++)
   {{
      r1[i] = MathLog(MathMax(r[i].close / MathMax(r[i+1].close, 1e-9), 1e-9));
      r4[i] = MathLog(MathMax(r[i].close / MathMax(r[i+4].close, 1e-9), 1e-9));
      m1 += r1[i]; m4 += r4[i];
   }}
   m1 /= 48.0; m4 /= 48.0;
   double v1 = 0, v4 = 0;
   for(int i = 0; i < 48; i++) {{ v1 += MathPow(r1[i] - m1, 2); v4 += MathPow(r4[i] - m4, 2); }}
   v1 /= 47.0; v4 /= 47.0;
   if(v1 > 1e-12)
   {{
      double vr = MathMax(0.05, MathMin(4.0, v4 / (4.0 * v1)));
      double hurst = MathMax(0.10, MathMin(0.90, 0.5 + MathLog(vr) / (2.0 * MathLog(4.0))));
      if(hurst > InpMaxHurstProxy) return false;
   }}

   double c_gk = 2.0 * MathLog(2.0) - 1.0;
   double alpha = 1.0 / 14.0;
   int n = copied;
   double gkVol[];
   ArrayResize(gkVol, n);

   double ema = 0.0;
   for(int idx = n - 1; idx >= 0; idx--)
   {{
      double lhl = MathLog(MathMax(r[idx].high / MathMax(r[idx].low, 1e-9), 1e-9));
      double lco = MathLog(MathMax(r[idx].close / MathMax(r[idx].open, 1e-9), 1e-9));
      double gkv = MathMax(0.0, 0.5 * lhl * lhl - c_gk * lco * lco);
      ema = (idx == n - 1) ? gkv : (alpha * gkv + (1.0 - alpha) * ema);
      gkVol[idx] = MathSqrt(MathMax(ema, 0.0));
   }}

   int winGK = MathMin(5760, n - 1);
   if(winGK >= 288)
   {{
      double histGK[];
      ArrayResize(histGK, winGK);
      for(int j = 0; j < winGK; j++) histGK[j] = gkVol[j + 1];
      ArraySort(histGK);
      double medGK = (winGK % 2 == 1) ? histGK[winGK / 2] : 0.5 * (histGK[winGK / 2 - 1] + histGK[winGK / 2]);
      if(medGK > 1e-12 && (gkVol[0] / medGK) > InpMaxGKVolRatio) return false;
   }}

   if(InpUseATRRelVolFilter)
   {{
      int nTr = copied - 1;
      int nNatr = nTr - 13;
      if(nNatr < 721) {{ atrRelVolOkOut = false; return true; }}

      double tr[];
      ArrayResize(tr, nTr);
      for(int i = 0; i < nTr; i++)
      {{
         double hl = r[i].high - r[i].low;
         double hc = MathAbs(r[i].high - r[i+1].close);
         double lc = MathAbs(r[i].low  - r[i+1].close);
         tr[i] = MathMax(hl, MathMax(hc, lc));
      }}

      double natr[];
      ArrayResize(natr, nNatr);
      double sum14 = 0.0;
      for(int j = 0; j < 14; j++) sum14 += tr[j];
      natr[0] = (sum14 / 14.0) / MathMax(r[0].close, 1e-9);
      for(int i = 1; i < nNatr; i++)
      {{
         sum14 += tr[i + 13] - tr[i - 1];
         natr[i] = (sum14 / 14.0) / MathMax(r[i].close, 1e-9);
      }}

      int winN = MathMin(5760, nNatr - 1);
      double histN[];
      ArrayResize(histN, winN);
      for(int j = 0; j < winN; j++) histN[j] = natr[j + 1];
      ArraySort(histN);
      double medNatr = (winN % 2 == 1) ? histN[winN / 2] : 0.5 * (histN[winN / 2 - 1] + histN[winN / 2]);
      atrRelVolOkOut = (medNatr > 1e-12 && natr[0] > medNatr);
   }}
   return true;
}}

void CheckInactivityHeartbeat(datetime utcNow)
{{
   if(InpHeartbeatDays <= 0) return;
   MqlDateTime dt; TimeToStruct(utcNow, dt);
   if(dt.day_of_week == 0 || dt.day_of_week == 6 || dt.hour < 13 || dt.hour >= 16) return;
   if(IsInHighImpactUSDNewsWindow(30, 30, utcNow)) return;

   datetime nowSrv = TimeCurrent();
   datetime lastDeal = 0;
   if(HistorySelect(nowSrv - 35 * 86400, nowSrv))
   {{
      for(int i = HistoryDealsTotal() - 1; i >= 0; i--)
      {{
         ulong tk = HistoryDealGetTicket(i);
         if(HistoryDealGetInteger(tk, DEAL_ENTRY) == DEAL_ENTRY_OUT)
         {{
            datetime t = (datetime)HistoryDealGetInteger(tk, DEAL_TIME);
            if(t > lastDeal) lastDeal = t;
         }}
      }}
   }}
   if(lastDeal > 0 && (nowSrv - lastDeal) >= InpHeartbeatDays * 86400)
   {{
      double minLot = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
      Print("[HEARTBEAT] ", InpHeartbeatDays, " days inactive. Executing min-lot micro-trade.");
      if(trade.Buy(minLot, _Symbol, 0, 0, 0, "FP_HEARTBEAT"))
      {{
         Sleep(1500);
         CloseAllMyPositions("HEARTBEAT_COMPLETE");
      }}
   }}
}}

double CalcLots(double slDistPrice)
{{
   double minLot  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double maxLot  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double lotStep = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   int    vDigits = VolumeDigits(lotStep);
   if(InpRiskPct <= 0.0) return NormalizeDouble(MathMax(minLot, MathMin(maxLot, InpFixedLot)), vDigits);

   double tickSize = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   double tickVal  = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   if(tickSize <= 0 || tickVal <= 0 || slDistPrice <= 0) return minLot;

   double riskUSD = AccountInfoDouble(ACCOUNT_BALANCE) * (InpRiskPct / 100.0);
   double riskPerLot = (slDistPrice / tickSize) * tickVal;
   double rawLots = riskUSD / MathMax(riskPerLot, 1e-9);
   double stepped = MathFloor(rawLots / lotStep) * lotStep;
   return NormalizeDouble(MathMax(minLot, MathMin(maxLot, stepped)), vDigits);
}}

void OnTick()
{{
   g_srvToUtcSec = ComputeBrokerToUTCSec();
   datetime utcNow = NowUTC();

   datetime resetTime = utcNow + InpDailyResetUTCOffset * 3600;
   MqlDateTime rdt; TimeToStruct(resetTime, rdt);

   if(rdt.day_of_year != g_curResetDay)
   {{
      g_curResetDay = rdt.day_of_year;
      g_dayStartEquity = AccountInfoDouble(ACCOUNT_EQUITY);
      g_dailyPaused = false;
   }}

   double curEq = AccountInfoDouble(ACCOUNT_EQUITY);
   double curBal = AccountInfoDouble(ACCOUNT_BALANCE);
   if(InpSoftDailyDDPct > 0.0 && g_dayStartEquity > 0.0)
   {{
      double dayLossPct = 100.0 * (g_dayStartEquity - curEq) / g_dayStartEquity;
      if(dayLossPct >= InpSoftDailyDDPct && !g_dailyPaused)
      {{
         g_dailyPaused = true;
         Print("[SOFT BREAKER] Daily loss ", DoubleToString(dayLossPct, 2), "% >= ", InpSoftDailyDDPct, "%. Pausing entries until reset.");
      }}
   }}
   if(InpDailyProfitCapPct > 0.0 && g_dayStartEquity > 0.0)
   {{
      double dayGainPct = 100.0 * (curBal - g_dayStartEquity) / g_dayStartEquity;
      if(dayGainPct >= InpDailyProfitCapPct && !g_dailyPaused)
      {{
         g_dailyPaused = true;
         Print("[PROFIT CAP] Realized daily gain ", DoubleToString(dayGainPct, 2), "% >= ", InpDailyProfitCapPct, "%. Locking day for Consistency.");
      }}
   }}

   ulong posTicket = 0; long posDir = 0; double myFloatPnL = 0.0;
   bool hasPos = HasOpenPosition(posTicket, posDir, myFloatPnL);

   //--- Detect broker-side SL / TP / BE / TSL close and immediately enforce Cooldown
   if(!hasPos && g_wasInPos)
      SyncClosedPositionCooldown();

   if(hasPos && InpMaxOpenFloatDDPct > 0.0)
   {{
      double bal = AccountInfoDouble(ACCOUNT_BALANCE);
      if(bal > 0 && (-myFloatPnL / bal * 100.0) >= InpMaxOpenFloatDDPct)
      {{
         CloseAllMyPositions("MAX_OPEN_FLOAT_GUARD");
         return;
      }}
   }}

   int etMinNow = UTCToETMinutes(utcNow);
   int etDowNow = UTCToETDayOfWeek(utcNow);
   bool holFlatten   = IsMajorMarketHolidayET(utcNow);
   bool friFlatten   = (etDowNow == 0 || etDowNow == 6 || (etDowNow == 5 && etMinNow >= InpFriFlatETMin));
   bool dailyFlatten = (InpFlattenDailyClose && etMinNow >= InpDailyFlatETMin && etMinNow < 18 * 60);
   bool newsFlatten  = (InpNewsFlatLeadMin > 0 && IsInHighImpactUSDNewsWindow(InpNewsFlatLeadMin, 0, utcNow));
   if(hasPos && (holFlatten || friFlatten || dailyFlatten || newsFlatten))
   {{
      CloseAllMyPositions("SESSION_HOLIDAY_OR_NEWS_FLATTEN");
      return;
   }}

   datetime barTime = iTime(_Symbol, PERIOD_M5, 0);
   if(barTime == g_lastBarTime) return;
   g_lastBarTime = barTime;

   if(hasPos && PositionSelectByTicket(posTicket))
   {{
      if(g_entryBarTime == 0) RecoverOpenPositionState();
      int barsHeld = (int)((barTime - g_entryBarTime) / 300);
      if(barsHeld >= InpMaxHoldBars) {{ CloseAllMyPositions("MAX_HOLD_TIME_STOP"); return; }}

      double h1 = iHigh(_Symbol, PERIOD_M5, 1), l1 = iLow(_Symbol, PERIOD_M5, 1);
      double curSL = PositionGetDouble(POSITION_SL), curTP = PositionGetDouble(POSITION_TP);
      double refPx = (g_entryRefBid > 0.0) ? g_entryRefBid : g_entryPrice;

      //--- Exact Python Cell 2 Parity: persistent running best_fav_px across all held bars
      if(g_bestFavPx <= 0.0) g_bestFavPx = refPx;
      if(posDir == 1) g_bestFavPx = MathMax(g_bestFavPx, h1);
      else            g_bestFavPx = MathMin(g_bestFavPx, l1);
      double fav = (posDir == 1) ? (g_bestFavPx - refPx) : (refPx - g_bestFavPx);

      double beTrigDist = InpBE_Trigger_R * g_initialSLDist;
      if(g_initialTPDist > 0.0) beTrigDist = MathMin(beTrigDist, 0.80 * g_initialTPDist);

      if(!g_beActive && InpBE_Trigger_R > 0.0 && fav >= beTrigDist)
      {{
         double bePx = (posDir == 1) ? (refPx + InpBE_Lock_R * g_initialSLDist) : (refPx - InpBE_Lock_R * g_initialSLDist);
         if((posDir == 1 && bePx > curSL) || (posDir == -1 && (curSL == 0 || bePx < curSL)))
         {{ trade.PositionModify(posTicket, NormalizeDouble(bePx, _Digits), curTP); curSL = bePx; }}
         g_beActive = true;
      }}
      if(g_beActive && InpTSL_ATR > 0.0 && fav >= g_initialSLDist)
      {{
         double tslDist = InpTSL_ATR * g_entryATR;
         double candSL = (posDir == 1) ? (g_bestFavPx - tslDist) : (g_bestFavPx + tslDist);
         if((posDir == 1 && candSL > curSL) || (posDir == -1 && (curSL == 0 || candSL < curSL)))
         {{ trade.PositionModify(posTicket, NormalizeDouble(candSL, _Digits), curTP); g_tslActive = true; }}
      }}
      return;
   }}

   CheckInactivityHeartbeat(utcNow);
   if(g_dailyPaused || barTime < g_nextAllowedEntryTime) return;

   //--- Exact Python Cell 2 Parity:
   //    bar1OpenUtc  = dt[idx]        (used for ORB & VWAP date)
   //    sigCloseUtc  = signal_dt[idx] (used for Session, News, TP switch)
   //    entryOpenUtc = dt[entry_idx]  (checked for Market Lock & Daily Close Block)
   datetime bar1OpenUtc  = ServerToUTC(iTime(_Symbol, PERIOD_M5, 1));
   datetime sigCloseUtc  = bar1OpenUtc + 300;
   datetime entryOpenUtc = ServerToUTC(barTime);

   MqlDateTime obdt, scdt;
   TimeToStruct(bar1OpenUtc, obdt);
   TimeToStruct(sigCloseUtc, scdt);
   int bar1OpenMin = obdt.hour * 60 + obdt.min;
   int sigCloseMin = scdt.hour * 60 + scdt.min;

   //--- Market Hard Locks (Weekend, Fri >= 15:30 ET, Major US Holidays) on signal & entry bars
   if(IsMarketLockedET(bar1OpenUtc) || IsMarketLockedET(sigCloseUtc) || IsMarketLockedET(entryOpenUtc)) return;

   //--- Daily Close Entry Block (16:00-17:59 ET) on signal & entry bars (matches Python Cell 2)
   int bar1EtMin  = UTCToETMinutes(bar1OpenUtc);
   int entryEtMin = UTCToETMinutes(entryOpenUtc);
   if((bar1EtMin  >= InpDailyBlockETMin && bar1EtMin  < 18 * 60) ||
      (entryEtMin >= InpDailyBlockETMin && entryEtMin < 18 * 60)) return;

   //--- Session Window evaluated on signal_dt (bar1 close UTC)
   bool inSession = (InpSessionEndUTC >= 21)
      ? (sigCloseMin >= InpSessionStartUTC * 60 && sigCloseMin <= 21 * 60)
      : (sigCloseMin >= InpSessionStartUTC * 60 && sigCloseMin < InpSessionEndUTC * 60);
   if(!inSession) return;

   if(IsInHighImpactUSDNewsWindow(InpNewsPreMin, InpNewsPostMin, sigCloseUtc)) return;

   double o1 = iOpen(_Symbol, PERIOD_M5, 1), h1 = iHigh(_Symbol, PERIOD_M5, 1);
   double l1 = iLow(_Symbol, PERIOD_M5, 1),  c1 = iClose(_Symbol, PERIOD_M5, 1);
   double ema20 = GetBuf(hEMA20_M5, 0, 1), ema20_4 = GetBuf(hEMA20_M5, 0, 4);
   double ema50 = GetBuf(hEMA50_M5, 0, 1), ema50_4 = GetBuf(hEMA50_M5, 0, 4);

   double atr14 = 0.0, adx14 = 0.0, pdi = 0.0, mdi = 0.0;
   if(!ComputeSmaAtrAdx(atr14, adx14, pdi, mdi)) return;
   if(atr14 < InpMinATR_USD || (atr14 / MathMax(c1, 1e-9)) < InpMinNATR) return;

   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK), bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   bool checkSpread = (!MQLInfoInteger(MQL_TESTER) || InpEnforceSpreadInTester);
   if(checkSpread && InpMaxSpreadATRFrac > 0.0 && (ask - bid) > InpMaxSpreadATRFrac * atr14) return;

   bool atrRelVolOk = true;
   if(!EvaluateVolGates(atrRelVolOk)) return;

   double vwap = c1; bool asianBullOk = true, asianBearOk = true;
   ComputeDailyVWAPAndAsian(vwap, asianBullOk, asianBearOk);

   int m15Reg = 0;
   if(InpUseM15Trend)
   {{
      double m15c = iClose(_Symbol, PERIOD_M15, 1);
      double m15e20 = GetBuf(hEMA20_M15, 0, 1), m15e50 = GetBuf(hEMA50_M15, 0, 1), m15e50_4 = GetBuf(hEMA50_M15, 0, 4);
      m15Reg = (m15c > m15e50 && m15e20 > m15e50 && m15e50 > m15e50_4) ? 1 :
               ((m15c < m15e50 && m15e20 < m15e50 && m15e50 < m15e50_4) ? -1 : 0);
   }}

   int h1Reg = 0;
   if(InpUseH1Trend)
   {{
      double h1c = iClose(_Symbol, PERIOD_H1, 1);
      double h1e20 = GetBuf(hEMA20_H1, 0, 1), h1e50 = GetBuf(hEMA50_H1, 0, 1), h1e50_4 = GetBuf(hEMA50_H1, 0, 4);
      h1Reg = (h1c > h1e50 && h1e20 > h1e50 && h1e50 > h1e50_4) ? 1 :
              ((h1c < h1e50 && h1e20 < h1e50 && h1e50 < h1e50_4) ? -1 : 0);
   }}

   double body = MathAbs(c1 - o1);
   double lWick = MathMin(o1, c1) - l1, uWick = h1 - MathMax(o1, c1);
   double s20 = (ema20 - ema20_4) / atr14, s50 = (ema50 - ema50_4) / atr14;

   bool longM5  = ((!InpUseATRRelVolFilter || atrRelVolOk) && (!InpUseVWAPFilter || c1 > vwap) && (!InpUseAsianFilter || asianBullOk)
                   && ema20 > ema50 && s20 > 0.05 && s50 > 0.03 && l1 <= ema20 + 0.12*atr14 && l1 >= ema50 - 0.25*atr14
                   && c1 > ema20 && c1 > o1 && (body >= 0.25*atr14 || lWick >= 1.2*body)
                   && adx14 >= 20.0 && pdi > mdi && (!InpUseM15Trend || m15Reg == 1) && (!InpUseH1Trend || h1Reg == 1));
   bool shortM5 = ((!InpUseATRRelVolFilter || atrRelVolOk) && (!InpUseVWAPFilter || c1 < vwap) && (!InpUseAsianFilter || asianBearOk)
                   && ema20 < ema50 && s20 < -0.05 && s50 < -0.03 && h1 >= ema20 - 0.12*atr14 && h1 <= ema50 + 0.25*atr14
                   && c1 < ema20 && c1 < o1 && (body >= 0.25*atr14 || uWick >= 1.2*body)
                   && adx14 >= 20.0 && mdi > pdi && (!InpUseM15Trend || m15Reg == -1) && (!InpUseH1Trend || h1Reg == -1));
   int sigDir = longM5 ? 1 : (shortM5 ? -1 : 0);

   //--- Timestamp-Matched Opening Range Breakout (evaluated on bar1OpenUtc = Python bt["dt"])
   if(sigDir == 0 && InpUseORBComplement)
   {{
      bool inLdnOrb = (bar1OpenMin >= 8*60+15 && bar1OpenMin <= 10*60+30 && g_orbLdnTakenDay != obdt.day_of_year);
      bool inNyOrb  = (bar1OpenMin >= 13*60+45 && bar1OpenMin <= 16*60   && g_orbNyTakenDay  != obdt.day_of_year);
      if(inLdnOrb || inNyOrb)
      {{
         int orStartMin = inLdnOrb ? (8*60) : (13*60+30);
         int orEndMin   = orStartMin + 15;
         double orHi = -1e9, orLo = 1e9;
         int orCount = 0;
         for(int k = 1; k <= 50; k++)
         {{
            datetime tkUtc = ServerToUTC(iTime(_Symbol, PERIOD_M5, k));
            MqlDateTime dtk; TimeToStruct(tkUtc, dtk);
            if(dtk.day_of_year != obdt.day_of_year) break;
            int m = dtk.hour * 60 + dtk.min;
            if(m >= orStartMin && m < orEndMin)
            {{
               orHi = MathMax(orHi, iHigh(_Symbol, PERIOD_M5, k));
               orLo = MathMin(orLo, iLow(_Symbol, PERIOD_M5, k));
               orCount++;
            }}
         }}
         if(orCount >= 2)
         {{
            double c2 = iClose(_Symbol, PERIOD_M5, 2);
            if(c1 > orHi && c2 <= orHi && c1 > o1 && (!InpUseVWAPFilter || c1 > vwap) && (!InpUseM15Trend || m15Reg == 1) && (!InpUseH1Trend || h1Reg == 1))
            {{ sigDir = 1; if(inLdnOrb) g_orbLdnTakenDay = obdt.day_of_year; else g_orbNyTakenDay = obdt.day_of_year; }}
            else if(c1 < orLo && c2 >= orLo && c1 < o1 && (!InpUseVWAPFilter || c1 < vwap) && (!InpUseM15Trend || m15Reg == -1) && (!InpUseH1Trend || h1Reg == -1))
            {{ sigDir = -1; if(inLdnOrb) g_orbLdnTakenDay = obdt.day_of_year; else g_orbNyTakenDay = obdt.day_of_year; }}
         }}
      }}
   }}

   if(sigDir == 0) return;

   double tpMult = (sigCloseMin >= 17 * 60) ? InpTP_LateNY_ATR : InpTP_Overlap_ATR;
   if(InpAdaptiveLowATR_TP > 0.0 && atr14 < InpAdaptiveATRThreshold) tpMult = MathMin(tpMult, InpAdaptiveLowATR_TP);
   double minStop = SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL) * _Point;
   double slDist = MathMax(InpSL_ATR * atr14, minStop + 5 * _Point);
   double tpDist = MathMax(tpMult * atr14, minStop + 5 * _Point);
   double lots   = CalcLots(slDist);

   //--- Bid-reference SL/TP for LONGs matches Python's Bid-bar SL/TP checks 1:1 (spread still paid at Ask entry)
   bool ok = (sigDir == 1)
      ? trade.Buy(lots, _Symbol, ask, NormalizeDouble(bid - slDist, _Digits), NormalizeDouble(bid + tpDist, _Digits), "{ea_name}")
      : trade.Sell(lots, _Symbol, bid, NormalizeDouble(bid + slDist, _Digits), NormalizeDouble(bid - tpDist, _Digits), "{ea_name}");

   if(ok)
   {{
      g_entryBarTime  = barTime;
      g_entryPrice    = (sigDir == 1) ? ask : bid;
      g_entryRefBid   = bid;
      g_bestFavPx     = bid;
      g_entryATR      = atr14;
      g_initialSLDist = slDist;
      g_initialTPDist = tpDist;
      g_beActive      = false;
      g_tslActive     = false;
      g_wasInPos      = true;
   }}
}}
//+------------------------------------------------------------------+
"""

manifest_rows = []
for firm_name, prof in PROP_PROFILES.items():
    firm_dir = EA_OUT_ROOT / prof["folder"]
    firm_dir.mkdir(parents=True, exist_ok=True)
    for old_ea in firm_dir.glob("*.mq5"):
        old_ea.unlink()

    if prof.get("ftmo_plan_key"):
        strats = _select_ftmo_plan_candidates(prof["ftmo_plan_key"], max_n=MAX_STRATEGIES_PER_FIRM)
    else:
        strats = _select_top_strategies(require_news_variant=prof["require_news_strat"], max_n=MAX_STRATEGIES_PER_FIRM)
    for idx, st in enumerate(strats, start=1):
        eff_risk_pct = float(st.get("risk_pct_override", prof["risk_pct"]))
        eff_prov     = str(st.get("plan_provenance", prof["provenance"]))
        risk_tag     = f"_R{int(round(eff_risk_pct * 100)):03d}" if prof.get("ftmo_plan_key") else ""
        ea_name = f"GRX_{prof['folder']}{risk_tag}_{st['tag']}_{TARGET_GATE_POLICY}"
        # Use exact manifest news windows for news-filtered strategies (FP_NEWS10M: 20/15/15, FLAT15M: 20/60/15)
        use_strat_news = (st["ev_post"] > 0 or st["ev_flat"])
        eff_news_pre   = st["ev_pre"]  if use_strat_news else prof["news_pre_min"]
        eff_news_post  = st["ev_post"] if use_strat_news else prof["news_post_min"]
        eff_news_lead  = st["ev_lead"] if use_strat_news else prof["news_flat_lead_min"]
        news_in_tester = "true" if (prof["use_news_lock"] and use_strat_news) else "false"
        code = MQL5_TEMPLATE.format(
            ea_name=ea_name, firm_name=firm_name, source_strategy=st["source_strategy"],
            gate_policy=TARGET_GATE_POLICY, provenance=eff_prov,
            magic=prof["magic_base"] + idx, risk_pct=eff_risk_pct, fixed_lot=prof["fixed_lot"],
            ses_start_h=st["ses_start_h"], ses_end_h=st["ses_end_h"],
            sl_mult=st["sl_mult"], tp_overlap=st["tp_overlap"], tp_late_ny=st["tp_late_ny"],
            adap_tp=st["adap_tp"], adap_atr_thr=st["adap_atr_thr"],
            be_trig_r=st["be_trig_r"], be_lock_r=st["be_lock_r"],
            tsl_mult=st["tsl_mult"], max_hold=st["max_hold"], cooldown=st["cooldown"],
            use_asian="true" if st["use_asian"] else "false",
            use_m15="true" if st["use_m15"] else "false",
            use_h1="true" if st["use_h1"] else "false",
            use_orb="true" if st["use_orb"] else "false",
            min_atr=MIN_ATR_USD_VAL, min_natr=MIN_NATR_VAL,
            gk_cap=GK_CAP_VAL, hurst_cap=HURST_CAP_VAL,
            broker_utc_off=BROKER_UTC_OFF, daily_offset=prof["daily_reset_utc_offset"],
            soft_dd=prof["soft_daily_dd_pct"], day_prof_cap=prof["daily_profit_cap_pct"], float_dd=prof["max_open_float_dd_pct"],
            use_news="true" if prof["use_news_lock"] else "false",
            news_in_tester=news_in_tester,
            news_pre=eff_news_pre, news_post=eff_news_post, news_flat_lead=eff_news_lead,
            flat_daily="true" if prof["flatten_daily_close"] else "false",
            fri_block_et=FRI_BLOCK_ET, fri_flat_et=FRI_FLAT_ET,
            daily_block_et=DAILY_BLOCK_ET, daily_flat_et=DAILY_FLAT_ET,
            hb_days=prof["heartbeat_days"],
        )
        out_path = firm_dir / f"{ea_name}.mq5"
        out_path.write_text(code, encoding="utf-8")
        manifest_rows.append({
            "Firm": firm_name,
            "EA_File": str(out_path.relative_to(EA_OUT_ROOT)),
            "Source_Strategy": st["source_strategy"],
            "Session": st["session_mode"],
            "Holdout_PF": st["holdout_pf"],
            "Holdout_RetDD": st["holdout_ret_dd"],
            "Risk_%": eff_risk_pct,
            "Fixed_Lot": prof["fixed_lot"],
            "SoftBreaker_%": prof["soft_daily_dd_pct"],
            "DayProfCap_%": prof["daily_profit_cap_pct"],
            "FloatGuard_%": prof["max_open_float_dd_pct"],
            "News_Pre/Post/Flat": f"{eff_news_pre}/{eff_news_post}/{eff_news_lead}" if prof["use_news_lock"] else "OFF",
            "Heartbeat_d": prof["heartbeat_days"],
            "GK_Cap": GK_CAP_VAL,
            "Hurst_Cap": HURST_CAP_VAL,
            "Risk_Provenance": eff_prov,
        })

# Optional Personal Fixed-Lot EAs (0.01 / 0.02 / 0.03 lots for #1 champion)
if EXPORT_PERSONAL_FIXED_LOTS:
    top_personal = _select_top_strategies(require_news_variant=False, max_n=1)
    if top_personal:
        st = top_personal[0]
        p_dir = EA_OUT_ROOT / "Personal_FixedLot"
        p_dir.mkdir(parents=True, exist_ok=True)
        for old_ea in p_dir.glob("*.mq5"):
            old_ea.unlink()
        for idx, fl in enumerate(EXPORT_PERSONAL_FIXED_LOTS, start=1):
            lot_tag = f"LOT{int(round(fl * 100)):03d}"
            ea_name = f"GRX_Personal_{lot_tag}_{st['tag']}_{TARGET_GATE_POLICY}"
            code = MQL5_TEMPLATE.format(
                ea_name=ea_name, firm_name="Personal_FixedLot", source_strategy=st["source_strategy"],
                gate_policy=TARGET_GATE_POLICY, provenance=f"Personal Fixed Lot ({fl:.2f} lots, InpRiskPct=0.0)",
                magic=54000 + idx, risk_pct=0.0, fixed_lot=fl,
                ses_start_h=st["ses_start_h"], ses_end_h=st["ses_end_h"],
                sl_mult=st["sl_mult"], tp_overlap=st["tp_overlap"], tp_late_ny=st["tp_late_ny"],
                adap_tp=st["adap_tp"], adap_atr_thr=st["adap_atr_thr"],
                be_trig_r=st["be_trig_r"], be_lock_r=st["be_lock_r"],
                tsl_mult=st["tsl_mult"], max_hold=st["max_hold"], cooldown=st["cooldown"],
                use_asian="true" if st["use_asian"] else "false",
                use_m15="true" if st["use_m15"] else "false",
                use_h1="true" if st["use_h1"] else "false",
                use_orb="true" if st["use_orb"] else "false",
                min_atr=MIN_ATR_USD_VAL, min_natr=MIN_NATR_VAL,
                gk_cap=GK_CAP_VAL, hurst_cap=HURST_CAP_VAL,
                broker_utc_off=BROKER_UTC_OFF, daily_offset=0,
                soft_dd=0.0, day_prof_cap=0.0, float_dd=0.0,
                use_news="false", news_in_tester="false",
                news_pre=0, news_post=0, news_flat_lead=0,
                flat_daily="true",
                fri_block_et=FRI_BLOCK_ET, fri_flat_et=FRI_FLAT_ET,
                daily_block_et=DAILY_BLOCK_ET, daily_flat_et=DAILY_FLAT_ET,
                hb_days=0,
            )
            out_path = p_dir / f"{ea_name}.mq5"
            out_path.write_text(code, encoding="utf-8")
            manifest_rows.append({
                "Firm": "Personal_FixedLot",
                "EA_File": str(out_path.relative_to(EA_OUT_ROOT)),
                "Source_Strategy": st["source_strategy"],
                "Session": st["session_mode"],
                "Holdout_PF": st["holdout_pf"],
                "Holdout_RetDD": st["holdout_ret_dd"],
                "Risk_%": 0.0,
                "Fixed_Lot": fl,
                "SoftBreaker_%": 0.0,
                "DayProfCap_%": 0.0,
                "FloatGuard_%": 0.0,
                "News_Pre/Post/Flat": "OFF",
                "Heartbeat_d": 0,
                "GK_Cap": GK_CAP_VAL,
                "Hurst_Cap": HURST_CAP_VAL,
                "Risk_Provenance": f"Personal Fixed Lot ({fl:.2f} lots)",
            })

ea_manifest_df = pd.DataFrame(manifest_rows)
_ea_man_path = EA_OUT_ROOT / "EA_GENERATION_MANIFEST.csv"
ea_manifest_df.to_csv(_ea_man_path, index=False)

print(f"=== 100% DYNAMIC MQL5 EA GENERATOR v44 COMPLETE ({len(ea_manifest_df)} EAs) ===")
print(f"[NEWS EXPORT] Exported {_news_cnt:,} HIGH-impact USD UTC timestamps -> {', '.join(_news_paths) if _news_paths else 'NONE'}")
print(f"[GATE SOURCE] {TARGET_GATE_POLICY}: GK <= {GK_CAP_VAL:.4f}, Hurst <= {HURST_CAP_VAL:.4f} + Monday Asian Fix + Holidays + Cooldown+1 + Bid-SL/TP")
for fn, pr in PROP_PROFILES.items():
    print(f"[RISK SOURCE | {fn:19s}] Risk={pr['risk_pct']:.2f}% | SoftDD={pr['soft_daily_dd_pct']:.2f}% | FloatGuard={pr['max_open_float_dd_pct']:.2f}% | HB={pr['heartbeat_days']}d <- {pr['provenance']}")
print("\n" + ea_manifest_df[["Firm", "EA_File", "Session", "Holdout_PF", "Holdout_RetDD", "Risk_%", "Fixed_Lot", "SoftBreaker_%", "News_Pre/Post/Flat", "Heartbeat_d"]].to_string(index=False))
```

### Cell 9 Output

```text
=== 100% DYNAMIC MQL5 EA GENERATOR v44 COMPLETE (27 EAs) ===
[NEWS EXPORT] Exported 1,953 HIGH-impact USD UTC timestamps -> c:\GoldRegime_X\pipeline_verification_bundle\generated_eas\GRX_USD_HIGH_NEWS_UTC.txt, C:\Users\user\AppData\Roaming\MetaQuotes\Terminal\Common\Files\GRX_USD_HIGH_NEWS_UTC.txt
[GATE SOURCE] HURST_GK_CAP: GK <= 3.7064, Hurst <= 0.6074 + Monday Asian Fix + Holidays + Cooldown+1 + Bid-SL/TP
[RISK SOURCE | FTMO_1Step_10K     ] Risk=0.75% | SoftDD=2.40% | FloatGuard=0.00% | HB=0d <- Per-strategy Cell 3 selection (FTMO_1STEP_10K, DD<=50%, MaxRisk<=1.00%)
[RISK SOURCE | FTMO_2Step_10K     ] Risk=0.75% | SoftDD=4.00% | FloatGuard=0.00% | HB=0d <- Per-strategy Cell 3 selection (FTMO_2STEP_10K, DD<=60%, MaxRisk<=1.00%)
[RISK SOURCE | FTMO_Instant_5K    ] Risk=0.50% | SoftDD=2.40% | FloatGuard=0.00% | HB=0d <- Per-strategy Cell 3 selection (FTMO_INSTANT_5K, DD<=55%, MaxRisk<=0.75%)
[RISK SOURCE | FTMO_Instant_10K   ] Risk=0.50% | SoftDD=2.40% | FloatGuard=0.00% | HB=0d <- Per-strategy Cell 3 selection (FTMO_INSTANT_10K, DD<=55%, MaxRisk<=0.75%)
[RISK SOURCE | FundingPips_Zero   ] Risk=0.40% | SoftDD=2.01% | FloatGuard=0.85% | HB=25d <- M5_FUNDINGPIPS_ZERO_SIMULATION_SUMMARY.csv (Most payout-eligible spec: AUTO_FLOAT_040_EA_STOP85)
[RISK SOURCE | FundingPips_Labs001] Risk=0.30% | SoftDD=0.50% | FloatGuard=0.85% | HB=25d <- M5_FUNDINGPIPS_LABS001_SOFT_BREAKER_FRONTIER.csv (RISK_0.30PCT + SB=0.50% -> EvalPass=91.3%, ZeroBreach=43.5%, AvgNet85=$111)

               Firm                                                                                                EA_File             Session  Holdout_PF  Holdout_RetDD  Risk_%  Fixed_Lot  SoftBreaker_% News_Pre/Post/Flat  Heartbeat_d
     FTMO_1Step_10K                      FTMO_1Step_10K\GRX_FTMO_1Step_10K_R050_SL2_0_TP2_5_LDN_NY_TSL150_HURST_GK_CAP.mq5           LONDON_NY        1.51           4.07    0.50       0.01           2.40                OFF            0
     FTMO_1Step_10K                             FTMO_1Step_10K\GRX_FTMO_1Step_10K_R050_SL2_0_TP2_5_LDN_NY_HURST_GK_CAP.mq5           LONDON_NY        1.51           4.01    0.50       0.01           2.40                OFF            0
     FTMO_1Step_10K                    FTMO_1Step_10K\GRX_FTMO_1Step_10K_R050_DUAL_HYBRID_H1_TREND_TSL150_HURST_GK_CAP.mq5 DUAL_SESSION_HYBRID        1.84           6.86    0.50       0.01           2.40                OFF            0
     FTMO_1Step_10K                       FTMO_1Step_10K\GRX_FTMO_1Step_10K_R050_DUAL_HYBRID_40_25_TSL150_HURST_GK_CAP.mq5 DUAL_SESSION_HYBRID        1.64           4.90    0.50       0.01           2.40                OFF            0
     FTMO_2Step_10K                      FTMO_2Step_10K\GRX_FTMO_2Step_10K_R075_SL2_0_TP2_5_LDN_NY_TSL150_HURST_GK_CAP.mq5           LONDON_NY        1.51           4.07    0.75       0.01           4.00                OFF            0
     FTMO_2Step_10K                             FTMO_2Step_10K\GRX_FTMO_2Step_10K_R075_SL2_0_TP2_5_LDN_NY_HURST_GK_CAP.mq5           LONDON_NY        1.51           4.01    0.75       0.01           4.00                OFF            0
     FTMO_2Step_10K                    FTMO_2Step_10K\GRX_FTMO_2Step_10K_R075_DUAL_HYBRID_H1_TREND_TSL150_HURST_GK_CAP.mq5 DUAL_SESSION_HYBRID        1.84           6.86    0.75       0.01           4.00                OFF            0
     FTMO_2Step_10K                       FTMO_2Step_10K\GRX_FTMO_2Step_10K_R075_DUAL_HYBRID_40_25_TSL150_HURST_GK_CAP.mq5 DUAL_SESSION_HYBRID        1.64           4.90    0.75       0.01           4.00                OFF            0
    FTMO_Instant_5K                  FTMO_Instant_5K\GRX_FTMO_Instant_5K_R050_DUAL_HYBRID_H1_TREND_TSL150_HURST_GK_CAP.mq5 DUAL_SESSION_HYBRID        1.84           6.86    0.50       0.01           2.40                OFF            0
    FTMO_Instant_5K                           FTMO_Instant_5K\GRX_FTMO_Instant_5K_R050_SL2_0_TP2_5_LDN_NY_HURST_GK_CAP.mq5           LONDON_NY        1.51           4.01    0.50       0.01           2.40                OFF            0
    FTMO_Instant_5K                    FTMO_Instant_5K\GRX_FTMO_Instant_5K_R050_SL2_0_TP2_5_LDN_NY_TSL150_HURST_GK_CAP.mq5           LONDON_NY        1.51           4.07    0.50       0.01           2.40                OFF            0
    FTMO_Instant_5K                     FTMO_Instant_5K\GRX_FTMO_Instant_5K_R050_DUAL_HYBRID_40_25_TSL150_HURST_GK_CAP.mq5 DUAL_SESSION_HYBRID        1.64           4.90    0.50       0.01           2.40                OFF            0
   FTMO_Instant_10K                FTMO_Instant_10K\GRX_FTMO_Instant_10K_R075_DUAL_HYBRID_H1_TREND_TSL150_HURST_GK_CAP.mq5 DUAL_SESSION_HYBRID        1.84           6.86    0.75       0.01           2.40                OFF            0
   FTMO_Instant_10K                  FTMO_Instant_10K\GRX_FTMO_Instant_10K_R050_SL2_0_TP2_5_LDN_NY_TSL150_HURST_GK_CAP.mq5           LONDON_NY        1.51           4.07    0.50       0.01           2.40                OFF            0
   FTMO_Instant_10K                         FTMO_Instant_10K\GRX_FTMO_Instant_10K_R050_SL2_0_TP2_5_LDN_NY_HURST_GK_CAP.mq5           LONDON_NY        1.51           4.01    0.50       0.01           2.40                OFF            0
   FTMO_Instant_10K                   FTMO_Instant_10K\GRX_FTMO_Instant_10K_R050_DUAL_HYBRID_40_25_TSL150_HURST_GK_CAP.mq5 DUAL_SESSION_HYBRID        1.64           4.90    0.50       0.01           2.40                OFF            0
   FundingPips_Zero          FundingPips_Zero\GRX_FundingPips_Zero_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M_HURST_GK_CAP.mq5 DUAL_SESSION_HYBRID        1.64           5.55    0.40       0.01           2.01           20/15/15           25
   FundingPips_Zero             FundingPips_Zero\GRX_FundingPips_Zero_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M_HURST_GK_CAP.mq5 DUAL_SESSION_HYBRID        1.52           3.98    0.40       0.01           2.01           20/15/15           25
   FundingPips_Zero FundingPips_Zero\GRX_FundingPips_Zero_DUAL_HYBRID_ADAP_TP2_5_HOLD18_TSL150_FP_NEWS10M_HURST_GK_CAP.mq5 DUAL_SESSION_HYBRID        1.52           3.16    0.40       0.01           2.01           20/15/15           25
   FundingPips_Zero               FundingPips_Zero\GRX_FundingPips_Zero_SL2_0_TP2_5_LDN_NY_TSL150_FLAT15M_HURST_GK_CAP.mq5           LONDON_NY        1.41           3.03    0.40       0.01           2.01           20/60/15           25
FundingPips_Labs001               FundingPips_Labs001\GRX_FundingPips_Labs001_DUAL_HYBRID_H1_TREND_TSL150_HURST_GK_CAP.mq5 DUAL_SESSION_HYBRID        1.84           6.86    0.30       0.01           0.50              5/5/5           25
FundingPips_Labs001                  FundingPips_Labs001\GRX_FundingPips_Labs001_DUAL_HYBRID_40_25_TSL150_HURST_GK_CAP.mq5 DUAL_SESSION_HYBRID        1.64           4.90    0.30       0.01           0.50              5/5/5           25
FundingPips_Labs001      FundingPips_Labs001\GRX_FundingPips_Labs001_DUAL_HYBRID_ADAP_TP2_5_HOLD18_TSL150_HURST_GK_CAP.mq5 DUAL_SESSION_HYBRID        1.68           4.55    0.30       0.01           0.50              5/5/5           25
FundingPips_Labs001                 FundingPips_Labs001\GRX_FundingPips_Labs001_SL2_0_TP2_5_LDN_NY_TSL150_HURST_GK_CAP.mq5           LONDON_NY        1.51           4.07    0.30       0.01           0.50              5/5/5           25
  Personal_FixedLot                     Personal_FixedLot\GRX_Personal_LOT001_DUAL_HYBRID_H1_TREND_TSL150_HURST_GK_CAP.mq5 DUAL_SESSION_HYBRID        1.84           6.86    0.00       0.01           0.00                OFF            0
  Personal_FixedLot                     Personal_FixedLot\GRX_Personal_LOT002_DUAL_HYBRID_H1_TREND_TSL150_HURST_GK_CAP.mq5 DUAL_SESSION_HYBRID        1.84           6.86    0.00       0.02           0.00                OFF            0
  Personal_FixedLot                     Personal_FixedLot\GRX_Personal_LOT003_DUAL_HYBRID_H1_TREND_TSL150_HURST_GK_CAP.mq5 DUAL_SESSION_HYBRID        1.84           6.86    0.00       0.03           0.00                OFF            0
```

---

## Cell 10 [Code | exec=12]

```python
import json
import pathlib

_nb_cands = sorted(pathlib.Path.cwd().glob("Strategy_Tester2*.ipynb"), key=lambda p: p.stat().st_mtime, reverse=True)
SRC_NB = _nb_cands[0] if _nb_cands else pathlib.Path("Strategy_Tester2.ipynb")
print(f"[AUDIT EXPORTER] Exporting most recently saved notebook: {SRC_NB.name}")
OUT_DIR = pathlib.Path("audit_exports")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_CHUNK_BYTES = 85_000  # Safe ceiling per uploaded .md file (~85 KB)
MAX_SINGLE_OUTPUT_LINES = 180  # Prevents a single giant stdout dump from hogging a file (keeps head + tail)

# Clear previous notebook parts
for old in OUT_DIR.glob("nb_part_*.md"):
    old.unlink()

nb = json.loads(SRC_NB.read_text(encoding="utf-8"))

def _compact_lines(text: str, max_lines: int = MAX_SINGLE_OUTPUT_LINES) -> str:
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    head_n = int(max_lines * 0.70)
    tail_n = max_lines - head_n
    omitted = len(lines) - head_n - tail_n
    return "\n".join(
        lines[:head_n]
        + [f"... [{omitted:,} middle output lines omitted; full data in reports_part_*.md] ..."]
        + lines[-tail_n:]
    )

def _extract_outputs(cell: dict) -> str:
    parts = []
    for out in cell.get("outputs", []):
        otype = out.get("output_type", "")
        if otype == "stream":
            txt = "".join(out.get("text", []))
            if txt.strip():
                parts.append(txt)
        elif otype in ("execute_result", "display_data"):
            data = out.get("data", {})
            if "text/plain" in data:
                txt = "".join(data["text/plain"])
                if not txt.strip().startswith("<Figure "):
                    parts.append(txt)
            elif any(k.startswith("image/") for k in data):
                parts.append("[PLOT IMAGE STRIPPED]")
        elif otype == "error":
            tb = "\n".join(out.get("traceback", []))
            parts.append(f"[ERROR] {out.get('ename')}: {out.get('evalue')}\n{tb}")
    merged = "\n".join(parts).strip()
    return _compact_lines(merged) if merged else ""

cell_blocks = []
for idx, cell in enumerate(nb.get("cells", []), start=1):
    ctype = cell.get("cell_type", "code")
    src = "".join(cell.get("source", "")).rstrip()
    if not src and not cell.get("outputs"):
        continue

    if ctype == "markdown":
        block = f"## Cell {idx} [Markdown]\n\n{src}\n\n---\n"
    else:
        ec = cell.get("execution_count")
        out_txt = _extract_outputs(cell)
        block = f"## Cell {idx} [Code | exec={ec}]\n\n```python\n{src}\n```\n"
        if out_txt:
            block += f"\n### Cell {idx} Output\n\n```text\n{out_txt}\n```\n"
        block += "\n---\n"
    cell_blocks.append(block)

# Pack cells into <= 85 KB markdown files
parts = []
cur_buf = []
cur_bytes = 0

for block in cell_blocks:
    b_len = len(block.encode("utf-8"))
    if cur_buf and (cur_bytes + b_len > MAX_CHUNK_BYTES):
        parts.append("\n".join(cur_buf))
        cur_buf = [block]
        cur_bytes = b_len
    else:
        cur_buf.append(block)
        cur_bytes += b_len

if cur_buf:
    parts.append("\n".join(cur_buf))

print(f"Source notebook: {SRC_NB.stat().st_size / 1024:.1f} KB -> {len(parts)} Markdown file(s):")
for i, content in enumerate(parts, start=1):
    header = f"# {SRC_NB.name} — Audit Export (Part {i}/{len(parts)})\n\n"
    out_path = OUT_DIR / f"nb_part_{i:02d}.md"
    out_path.write_text(header + content, encoding="utf-8")
    print(f"  [ok] {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
```

### Cell 10 Output

```text
[AUDIT EXPORTER] Exporting most recently saved notebook: Strategy_Tester2.ipynb
Source notebook: 4142.3 KB -> 10 Markdown file(s):
  [ok] audit_exports\nb_part_01.md (0.5 KB)
  [ok] audit_exports\nb_part_02.md (129.6 KB)
  [ok] audit_exports\nb_part_03.md (2.0 KB)
  [ok] audit_exports\nb_part_04.md (100.7 KB)
  [ok] audit_exports\nb_part_05.md (80.6 KB)
  [ok] audit_exports\nb_part_06.md (66.0 KB)
  [ok] audit_exports\nb_part_07.md (98.2 KB)
  [ok] audit_exports\nb_part_08.md (74.4 KB)
  [ok] audit_exports\nb_part_09.md (81.5 KB)
  [ok] audit_exports\nb_part_10.md (5.1 KB)
```

---
