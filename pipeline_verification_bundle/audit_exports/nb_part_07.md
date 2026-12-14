# Strategy_Tester2.ipynb — Audit Export (Part 7/10)

## Cell 7 [Code | exec=5]

```python
import re
# ============================================================================
# CELL 3: PROP-FIRM STRESS-TEST SIMULATOR — v16 (LABS001 0.20%-2.00% RISK SWEEP) (FTMO CFD + FP ZERO + FP LABS001)
#         PART A: OFFICIAL FTMO CFD OBJECTIVES (1-STEP / 2-STEP / INSTANT)
#                 Verified from ftmo.com/en/trading-objectives/ (Dec 2026)
#         PART B: FUNDINGPIPS ZERO ($5K / $10K) — UTC+3, 30D ROLLING, 4% MIN, 1:30 LEV
#         PART B2: FUNDINGPIPS 1-STEP LABS001 ($100K FOR $99) — EVAL -> MASTER DAILY PAYOUTS
#         PART C: EXCLUSIVE >= 200 TRADES/YR PROP-FIRM SURVIVAL LEADERBOARD
#         PART D: FTMO CFD ROLLING 24-START JOURNEY TO $1,000 NET PAYOUT
# ============================================================================
# VERIFIED OFFICIAL FTMO CFD RULES (ftmo.com/en/trading-objectives/, Dec 2026):
#   1. FTMO 1-Step Challenge ($10K-$200K, one-time non-refundable fee):
#      - Profit Target: 10% (Challenge only; none on Funded)
#      - Max Daily Loss: 3% of Initial Capital (recalculated 00:00 CE(S)T)
#      - Max Loss: 10% of Initial Capital (EoD Trailing Balance at 00:00 CE(S)T)
#      - Consistency Rule (orders >= 12 Oct 2026): Best Day <= 50% of total profit
#      - Min Trading Days: None | Reward Split: 90%
#   2. FTMO 2-Step Challenge ($10K-$200K, one-time refundable fee from EUR 89):
#      - Profit Target: 10% (Phase 1 Challenge) + 5% (Phase 2 Verification)
#      - Max Daily Loss: 5% of Initial Capital (recalculated 00:00 CE(S)T)
#      - Max Loss: 10% of Initial Capital (Static floor = 90% of Initial Capital)
#      - Min Trading Days: 4 days per phase (00:00-23:59 CE(S)T) | Consistency: None
#      - Reward Split: Up to 90% + 100% fee refund on first reward
#   3. FTMO Instant Account ($5K-$100K, one-time non-refundable fee EUR 169-2,999):
#      - Direct FTMO Funded Account (No Profit Target, Unlimited Trading Period)
#      - Max Daily Loss: 3% of Initial Capital (recalculated 00:00 CE(S)T)
#      - Max Loss: 10% of Initial Capital (Real-Time Closed-Balance Trailing; never resets)
#      - Consistency Rule: Best Day <= 30% of total cumulative closed profit
#      - Reward Split: 90% | Leverage: up to 1:100 (1:50 on XAUUSD)
# ============================================================================
from pathlib import Path
import numpy as np
import pandas as pd

PROP_REPORT_DIR = Path(globals().get("REPORT_DIR", Path.cwd() / "reports"))
HIGH_FREQ_MIN_TRADES_12M = 200
RUN_LEGACY_FTMO_FUTURES = False  # Subscription-based Futures disabled by default; one-time-fee CFDs prioritized


def _to_unix_sec(ts_series):
    """Pandas-2.x/3.x-safe conversion of UTC timestamps to int64 Unix seconds."""
    s = pd.to_datetime(ts_series, utc=True)
    return np.array([int(x.timestamp()) for x in s], dtype=np.int64)


def _prop_ann_sharpe(pnls, dates=None):
    """Annualized trade-level Sharpe ratio for prop-firm simulation equity streams."""
    arr = np.asarray(pnls, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        return 0.0
    if dates is not None and len(dates) >= 2:
        try:
            d0, d1 = min(dates), max(dates)
            span_yrs = max((d1 - d0).days / 365.25, 0.25)
        except Exception:
            span_yrs = 1.0
    else:
        span_yrs = 1.0
    return round(float(np.mean(arr) / sd * np.sqrt(len(arr) / span_yrs)), 2)


def _attach_et_market_close_flags(df, entry_col, exit_col, daily_close_et_min=16*60+55, friday_close_et_min=16*60+45):
    """Attach DST-aware America/New_York weekend & daily-close violation flags."""
    t_in_et = pd.to_datetime(df[entry_col], utc=True).dt.tz_convert("America/New_York")
    t_out_et = pd.to_datetime(df[exit_col], utc=True).dt.tz_convert("America/New_York")
    in_dow = t_in_et.dt.dayofweek.to_numpy(dtype=int)
    out_dow = t_out_et.dt.dayofweek.to_numpy(dtype=int)
    in_min = (t_in_et.dt.hour * 60 + t_in_et.dt.minute).to_numpy(dtype=int)
    out_min = (t_out_et.dt.hour * 60 + t_out_et.dt.minute).to_numpy(dtype=int)
    in_date = t_in_et.dt.date.to_numpy()
    out_date = t_out_et.dt.date.to_numpy()

    is_wknd_viol = (
        (in_dow == 5) | (out_dow == 5) |
        ((in_dow == 6) & (in_min < 18 * 60)) |
        ((out_dow == 6) & (out_min < 18 * 60)) |
        ((in_dow == 4) & (out_dow != 4)) |
        ((out_dow == 4) & (out_min >= int(friday_close_et_min)))
    )
    is_daily_close_viol = (
        is_wknd_viol |
        ((in_date == out_date) & (in_min < 17 * 60) & (out_min >= int(daily_close_et_min))) |
        ((in_date != out_date) & (in_min < 17 * 60))
    )
    _hols = globals().get("MAJOR_MARKET_HOLIDAYS_ET", set())
    if _hols:
        is_hol_viol = pd.Series(in_date).isin(_hols).to_numpy(dtype=bool) | pd.Series(out_date).isin(_hols).to_numpy(dtype=bool)
    else:
        is_hol_viol = np.zeros(len(df), dtype=bool)
    df["is_wknd_viol"] = is_wknd_viol
    df["is_daily_close_viol"] = is_daily_close_viol
    df["is_hol_viol"] = is_hol_viol
    return df


# ----------------------------------------------------------------------------
# 100% DYNAMIC CSV-DRIVEN STRATEGY DISCOVERY (ZERO HARDCODED FILENAMES/LABELS)
# ----------------------------------------------------------------------------
def _discover_prop_datasets(report_dir: Path, firm_mode: str = "FTMO", max_top_per_group: int = 4):
    """Dynamically discover trade-log CSVs and top strategies from Cells 2, 3A, 3B outputs (separating 12M vs 5Y logs)."""
    discovered = []
    seen = set()

    holdout_log_index = {}
    full5y_log_index = {}
    for csv_path in sorted(report_dir.glob("*TRADE_LOG*.csv")):
        if any(k in csv_path.name.upper() for k in ("SWEEP", "REMEDY")):
            continue
        try:
            hdr = pd.read_csv(csv_path, nrows=1)
            if "run_label" not in hdr.columns:
                continue
            rl_series = pd.read_csv(csv_path, usecols=["run_label"], low_memory=False)["run_label"].dropna().astype(str).unique()
            target_idx = holdout_log_index if "HOLDOUT" in csv_path.name.upper() else full5y_log_index
            for rl in rl_series:
                if rl not in target_idx or "ECON_VOL" in csv_path.name:
                    target_idx[rl] = csv_path.name
        except Exception:
            continue

    def _add(tag, run_lbl, is_5y=False):
        idx_map = full5y_log_index if is_5y else holdout_log_index
        if run_lbl in idx_map and (idx_map[run_lbl], run_lbl) not in seen:
            seen.add((idx_map[run_lbl], run_lbl))
            discovered.append((tag, idx_map[run_lbl], run_lbl))

    def _canon_prop_key(strat_name: str) -> str:
        """Strip lot/sizing prefixes (FIXED_001/002/003, DYN_...PCT_DD15_, HOLDOUT_12M_) because prop simulators re-size dynamically by % risk."""
        s = re.sub(r"^HOLDOUT_\d+M_", "", str(strat_name))
        s = re.sub(r"^FIXED_\d{3}_", "", s)
        s = re.sub(r"^DYN_[\d.]+PCT_DD\d+_", "", s)
        return s

    # 1. Top Cell 3B Gated Champions (12M Holdout) — deduplicated by canonical strategy+policy
    for sum_path in sorted(report_dir.glob("*ECON_VOL*HOLDOUT*SUMMARY*.csv")):
        try:
            sdf = pd.read_csv(sum_path)
            if sdf.empty or "Strategy" not in sdf.columns:
                continue
            if "Ret_DD_Ratio" not in sdf.columns:
                sdf["Ret_DD_Ratio"] = sdf["Net PnL (USD)"] / sdf["Max DD (USD)"].clip(lower=1.0)
            if firm_mode == "FUNDINGPIPS":
                # Only strategies that actively flatten open trades before high-impact news (FP_NEWS / FLAT)
                _news_mask = sdf["Strategy"].astype(str).str.contains("FP_NEWS|FLAT", regex=True)
                _pool = sdf[_news_mask].copy() if _news_mask.any() else sdf.copy()
            else:
                _pool = sdf.copy()
            _pool["_canon"] = _pool["Strategy"].map(_canon_prop_key)
            for ses, grp in _pool.groupby("Session filter", sort=True):
                gated = (
                    grp[grp["Policy"] != "BASELINE"]
                    .sort_values(["Ret_DD_Ratio", "Net PnL (USD)"], ascending=[False, False])
                    .drop_duplicates(subset=["_canon"], keep="first")
                )
                for _, r in gated.head(max_top_per_group).iterrows():
                    _add(f"12M_C3B_{ses}_{r['Policy']}", str(r["Strategy"]), is_5y=False)
                base = (
                    grp[grp["Policy"] == "BASELINE"]
                    .sort_values(["Ret_DD_Ratio", "Net PnL (USD)"], ascending=[False, False])
                    .drop_duplicates(subset=["_canon"], keep="first")
                )
                for _, r in base.head(1).iterrows():
                    _add(f"12M_C3B_{ses}_BASE", str(r["Strategy"]), is_5y=False)
        except Exception:
            continue

    # 2. Top Cell 3B Full 5-Year Gated Champions (strictly from Full-5Y log, deduplicated!)
    for yr_path in sorted(report_dir.glob("*ECON_VOL*YEARLY*AUDIT*.csv")):
        try:
            ydf = pd.read_csv(yr_path)
            if ydf.empty or "Strategy" not in ydf.columns:
                continue
            if firm_mode == "FUNDINGPIPS":
                _nm = ydf["Strategy"].astype(str).str.contains("FP_NEWS|FLAT", regex=True)
                ydf = ydf[_nm].copy() if _nm.any() else ydf.copy()
            else:
                ydf = ydf.copy()
            ydf["_canon"] = ydf["Strategy"].map(_canon_prop_key)
            for ses, grp in ydf.groupby("Session filter", sort=True):
                gated = (
                    grp[grp["Policy"] != "BASELINE"]
                    .sort_values("Total_Net PnL (USD)", ascending=False)
                    .drop_duplicates(subset=["_canon"], keep="first")
                )
                for _, r in gated.head(max(2, max_top_per_group // 2)).iterrows():
                    _add(f"5Y_C3B_{ses}_{r['Policy']}", str(r["Strategy"]), is_5y=True)
        except Exception:
            continue

    # 3. Cell 2 Holdout Reference Baselines (deduplicated by canonical strategy)
    for c2_path in sorted(report_dir.glob("*HOLDOUT*SUMMARY*.csv")):
        if "ECON_VOL" in c2_path.name or "HIGH_FREQ" in c2_path.name:
            continue
        try:
            cdf = pd.read_csv(c2_path)
            if cdf.empty or "Strategy" not in cdf.columns:
                continue
            if firm_mode == "FUNDINGPIPS":
                _nm = cdf["Strategy"].astype(str).str.contains("FP_NEWS|FLAT", regex=True)
                cdf = cdf[_nm].copy() if _nm.any() else cdf.copy()
            else:
                cdf = cdf.copy()
            cdf["_canon"] = cdf["Strategy"].map(_canon_prop_key)
            cdf = cdf.sort_values("Net PnL (USD)", ascending=False).drop_duplicates(subset=["_canon"], keep="first")
            for _, r in cdf.head(max_top_per_group).iterrows():
                _add("12M_C2_REF", str(r["Strategy"]), is_5y=False)
        except Exception:
            continue

    return discovered


# ----------------------------------------------------------------------------
# PART A: OFFICIAL FTMO CFD OBJECTIVES SIMULATOR (1-STEP / 2-STEP / INSTANT)
# ----------------------------------------------------------------------------
# Verified FTMO live XAUUSD CFD costs (Dec 2026):
#   Spread: $0.4723/oz ($47.23/lot) + Commission: $0.0513/oz ($5.13/lot)
#   + Live slippage buffer: $0.0500/oz ($5.00/lot) = $0.5736/oz ($57.36/lot)
#   Backtest net_pnl already embeds $0.3000/oz spread -> Extra drag = $0.2736/oz
FTMO_CFD_SPREAD_OZ      = 0.4723
FTMO_CFD_COMMISSION_OZ  = 0.0513
FTMO_CFD_SLIPPAGE_OZ    = 0.0500
FTMO_CFD_TOTAL_COST_OZ  = FTMO_CFD_SPREAD_OZ + FTMO_CFD_COMMISSION_OZ + FTMO_CFD_SLIPPAGE_OZ
FTMO_CFD_EXTRA_COST_OZ  = FTMO_CFD_TOTAL_COST_OZ - float(globals().get("BROKER_SPREAD_USD_PER_OZ", 0.3000))
FTMO_CFD_LEVERAGE_XAU   = 50.0
FTMO_CFD_TARGET_NET_USD = 1000.0
FTMO_FRIDAY_CLOSE_ET_MIN = 16 * 60 + 45

# Official FTMO CFD Presets: (plan_name, mode, start_bal, p1_target_pct, p2_target_pct, dll_pct, mll_pct, mll_mode, cons_pct, min_days, risk_specs)
FTMO_CFD_PRESETS = [
    ("FTMO_1STEP_10K",    "1_STEP",  10000.0,  10.0, None, 3.0, 10.0, "EOD_TRAILING",       50.0, 0, [0.50, 0.75, 1.00]),
    ("FTMO_1STEP_100K",   "1_STEP",  100000.0, 10.0, None, 3.0, 10.0, "EOD_TRAILING",       50.0, 0, [0.50, 0.75, 1.00]),
    ("FTMO_2STEP_10K",    "2_STEP",  10000.0,  10.0, 5.0,  5.0, 10.0, "STATIC",             None, 4, [0.50, 0.75, 1.00]),
    ("FTMO_2STEP_100K",   "2_STEP",  100000.0, 10.0, 5.0,  5.0, 10.0, "STATIC",             None, 4, [0.50, 0.75, 1.00]),
    ("FTMO_INSTANT_5K",   "INSTANT", 5000.0,   None, None, 3.0, 10.0, "RT_CLOSED_TRAILING", 30.0, 0, [0.50, 0.75, 1.00]),
    ("FTMO_INSTANT_10K",  "INSTANT", 10000.0,  None, None, 3.0, 10.0, "RT_CLOSED_TRAILING", 30.0, 0, [0.50, 0.75, 1.00]),
]

FTMO_TEST_DATASETS = _discover_prop_datasets(PROP_REPORT_DIR, firm_mode="FTMO", max_top_per_group=4)
print(f"[CELL 3 DYNAMIC DISCOVERY] Auto-discovered {len(FTMO_TEST_DATASETS)} FTMO CFD datasets from {PROP_REPORT_DIR}")


def _prep_ftmo_cfd_df(trades_df):
    df = trades_df.copy()
    entry_col = next((c for c in ("dt", "entry_dt") if c in df.columns), None)
    exit_col = next((c for c in ("exit_dt", "dt") if c in df.columns), entry_col)
    df["c_in_ts"] = pd.to_datetime(df[entry_col], utc=True)
    df["c_out_ts"] = pd.to_datetime(df[exit_col], utc=True)
    df = df.sort_values("c_in_ts", kind="stable").reset_index(drop=True)
    df["cest_in_day"] = df["c_in_ts"].dt.tz_convert("Europe/Prague").dt.date
    df["cest_out_day"] = df["c_out_ts"].dt.tz_convert("Europe/Prague").dt.date
    df = _attach_et_market_close_flags(df, entry_col, exit_col, 16 * 60 + 55, FTMO_FRIDAY_CLOSE_ET_MIN)

    qty_col = pd.to_numeric(df["qty_oz"], errors="coerce").replace(0, np.nan).fillna(1.0) if "qty_oz" in df.columns else pd.Series(1.0, index=df.index)
    df["pnl_oz"] = (pd.to_numeric(df["net_pnl"], errors="coerce").fillna(0.0) / qty_col) - FTMO_CFD_EXTRA_COST_OZ
    if "intratrade_max_dd_usd" in df.columns:
        df["intra_oz"] = (pd.to_numeric(df["intratrade_max_dd_usd"], errors="coerce").fillna(0.0) / qty_col) + FTMO_CFD_EXTRA_COST_OZ
    else:
        df["intra_oz"] = np.maximum(0.0, -df["pnl_oz"])
    if "initial_stop_distance" in df.columns:
        df["sl_oz"] = pd.to_numeric(df["initial_stop_distance"], errors="coerce").abs().clip(lower=1.0) + FTMO_CFD_TOTAL_COST_OZ
    elif "atr_at_signal" in df.columns:
        df["sl_oz"] = (2.0 * pd.to_numeric(df["atr_at_signal"], errors="coerce").abs()).clip(lower=1.0) + FTMO_CFD_TOTAL_COST_OZ
    else:
        df["sl_oz"] = np.maximum(df["intra_oz"], 6.0) + FTMO_CFD_TOTAL_COST_OZ
    df["entry_px"] = pd.to_numeric(df["entry_price"], errors="coerce").fillna(3000.0) if "entry_price" in df.columns else 3000.0
    return df


def _run_ftmo_cfd_phase(df, start_idx, start_bal, target_pct, dll_pct, mll_pct, mll_mode, cons_pct, min_days, risk_pct):
    """Simulate a single FTMO CFD phase (1-Step, 2-Step P1/P2, or Instant) with official 00:00 CE(S)T rules."""
    bal = float(start_bal)
    dll_amt = start_bal * (float(dll_pct) / 100.0)
    mll_amt = start_bal * (float(mll_pct) / 100.0)
    target_usd = (start_bal * (float(target_pct) / 100.0)) if target_pct is not None else None

    highest_eod_bal = start_bal
    highest_closed_bal = start_bal
    mll_floor = start_bal - mll_amt

    cur_day = None
    day_start_bal = start_bal
    day_pnls = {}
    opened_days = set()

    trades_taken = 0
    max_dd_used_pct = 0.0
    max_dll_used_pct = 0.0
    max_float_loss = 0.0
    lots_used = []
    trade_pnls, trade_dates = [], []
    breached, breach_reason, breach_date = False, None, None
    pass_idx, pass_date = None, None

    n = len(df)
    for i in range(start_idx, n):
        row = df.iloc[i]
        d_out = row["cest_out_day"]
        d_in = row["cest_in_day"]
        if cur_day is not None and d_out != cur_day:
            if bal > highest_eod_bal:
                highest_eod_bal = bal
                if mll_mode == "EOD_TRAILING":
                    mll_floor = max(mll_floor, highest_eod_bal - mll_amt)
            day_start_bal = bal
        cur_day = d_out

        # ATR-normalized position sizing capped by FTMO 1:50 XAUUSD margin
        risk_usd = start_bal * (float(risk_pct) / 100.0)
        raw_lots = risk_usd / (float(row["sl_oz"]) * 100.0)
        lots = np.floor(raw_lots * 100.0) / 100.0
        max_margin_lots = np.floor((bal * 0.50 * FTMO_CFD_LEVERAGE_XAU) / (float(row["entry_px"]) * 100.0) * 100.0) / 100.0
        lots = max(0.01, min(float(lots), max(0.01, float(max_margin_lots))))
        oz = lots * 100.0

        t_pnl = float(row["pnl_oz"]) * oz
        t_intra = float(row["intra_oz"]) * oz
        trades_taken += 1
        lots_used.append(lots)
        opened_days.add(d_in)
        max_float_loss = max(max_float_loss, t_intra)

        # Intraday equity check against Daily Loss Limit & Maximum Loss Limit
        worst_eq = bal - t_intra
        dll_floor = day_start_bal - dll_amt
        max_dll_used_pct = max(max_dll_used_pct, max(0.0, (day_start_bal - worst_eq) / dll_amt * 100.0))
        max_dd_used_pct = max(max_dd_used_pct, max(0.0, (mll_amt - (worst_eq - mll_floor)) / mll_amt * 100.0))

        if worst_eq <= dll_floor:
            bal = max(0.0, dll_floor)
            breached, breach_reason, breach_date = True, f"MAX_DAILY_LOSS_{int(dll_pct)}PCT_INTRADAY", str(d_out)
            break
        if worst_eq <= mll_floor:
            bal = max(0.0, mll_floor)
            breached, breach_reason, breach_date = True, f"MAX_LOSS_{mll_mode}_10PCT_INTRADAY", str(d_out)
            break

        # Realize trade close
        bal += t_pnl
        trade_pnls.append(t_pnl); trade_dates.append(d_out)
        day_pnls[d_out] = day_pnls.get(d_out, 0.0) + t_pnl
        max_dll_used_pct = max(max_dll_used_pct, max(0.0, (day_start_bal - bal) / dll_amt * 100.0))
        max_dd_used_pct = max(max_dd_used_pct, max(0.0, (mll_amt - (bal - mll_floor)) / mll_amt * 100.0))

        if bal <= dll_floor:
            breached, breach_reason, breach_date = True, f"MAX_DAILY_LOSS_{int(dll_pct)}PCT_CLOSE", str(d_out)
            break
        if bal <= mll_floor:
            breached, breach_reason, breach_date = True, f"MAX_LOSS_{mll_mode}_10PCT_CLOSE", str(d_out)
            break

        # Instant Account: real-time closed-balance trailing updates immediately on new closed high
        if mll_mode == "RT_CLOSED_TRAILING" and bal > highest_closed_bal:
            highest_closed_bal = bal
            mll_floor = max(mll_floor, highest_closed_bal - mll_amt)

        # Check Evaluation Pass (1-Step or 2-Step Phase 1/2)
        cum_profit = bal - start_bal
        if target_usd is not None and cum_profit >= target_usd and len(opened_days) >= int(min_days):
            best_day = max(day_pnls.values()) if day_pnls else 0.0
            cons_ok = True if cons_pct is None else ((best_day / cum_profit * 100.0) <= float(cons_pct))
            if cons_ok:
                pass_idx, pass_date = i + 1, str(d_out)
                break

    total_pnl = bal - start_bal
    best_day = max(day_pnls.values()) if day_pnls else 0.0
    cons_score = (best_day / total_pnl * 100.0) if total_pnl > 0 else np.nan
    return {
        "breached": breached, "breach_reason": breach_reason, "breach_date": breach_date,
        "passed": (pass_idx is not None), "next_idx": pass_idx, "pass_date": pass_date,
        "trades_taken": trades_taken, "trading_days": len(opened_days),
        "avg_lot": float(np.mean(lots_used)) if lots_used else 0.0,
        "net_pnl": total_pnl, "dd_used_pct": max_dd_used_pct, "dll_used_pct": max_dll_used_pct,
        "max_float_loss": max_float_loss, "best_day_pct": cons_score,
        "trade_pnls": trade_pnls, "trade_dates": trade_dates,
        "ann_sharpe": _prop_ann_sharpe(trade_pnls, trade_dates),
        "target_hit_raw": (target_usd is not None and total_pnl >= target_usd),
    }


def _simulate_ftmo_cfd_objectives(trades_df, plan_name, mode, start_bal, p1_tgt, p2_tgt, dll_pct, mll_pct, mll_mode, cons_pct, min_days, risk_pct):
    df = _prep_ftmo_cfd_df(trades_df)
    if mode == "1_STEP":
        r1 = _run_ftmo_cfd_phase(df, 0, start_bal, p1_tgt, dll_pct, mll_pct, mll_mode, cons_pct, min_days, risk_pct)
        if r1["breached"]:
            status = f"BREACHED ({r1['breach_reason']} on {r1['breach_date']})"
        elif r1["passed"]:
            status = f"PASSED_1STEP ({r1['pass_date']})"
        elif r1["target_hit_raw"]:
            status = f"TARGET_HIT_CONSISTENCY_PENDING (BestDay={r1['best_day_pct']:.1f}%>50%)"
        else:
            status = "SURVIVED_BELOW_TARGET"
        res = r1
        pass_date = r1["pass_date"] or "-"
    elif mode == "2_STEP":
        r1 = _run_ftmo_cfd_phase(df, 0, start_bal, p1_tgt, dll_pct, mll_pct, mll_mode, cons_pct, min_days, risk_pct)
        if r1["breached"]:
            status = f"BREACHED_P1 ({r1['breach_reason']} on {r1['breach_date']})"
            res = r1; pass_date = "-"
        elif not r1["passed"]:
            status = "SURVIVED_P1_BELOW_TARGET"
            res = r1; pass_date = "-"
        else:
            r2 = _run_ftmo_cfd_phase(df, r1["next_idx"], start_bal, p2_tgt, dll_pct, mll_pct, mll_mode, cons_pct, min_days, risk_pct)
            res = {
                "trades_taken": r1["trades_taken"] + r2["trades_taken"],
                "avg_lot": (r1["avg_lot"] * r1["trades_taken"] + r2["avg_lot"] * r2["trades_taken"]) / max(r1["trades_taken"] + r2["trades_taken"], 1),
                "net_pnl": r1["net_pnl"] + r2["net_pnl"],
                "dd_used_pct": max(r1["dd_used_pct"], r2["dd_used_pct"]),
                "dll_used_pct": max(r1["dll_used_pct"], r2["dll_used_pct"]),
                "max_float_loss": max(r1["max_float_loss"], r2["max_float_loss"]),
                "best_day_pct": r2["best_day_pct"] if np.isfinite(r2["best_day_pct"]) else r1["best_day_pct"],
                "ann_sharpe": _prop_ann_sharpe(r1["trade_pnls"] + r2["trade_pnls"], r1["trade_dates"] + r2["trade_dates"]),
            }
            if r2["breached"]:
                status = f"BREACHED_P2 ({r2['breach_reason']} on {r2['breach_date']})"
                pass_date = "-"
            elif r2["passed"]:
                status = f"PASSED_2STEP_FULL (P1:{r1['pass_date']} | P2:{r2['pass_date']})"
                pass_date = r2["pass_date"]
            else:
                status = f"PASSED_P1_ONLY (P1:{r1['pass_date']} | P2_PnL:${r2['net_pnl']:,.0f})"
                pass_date = r1["pass_date"]
    else:  # INSTANT FUNDED
        r1 = _run_ftmo_cfd_phase(df, 0, start_bal, None, dll_pct, mll_pct, mll_mode, cons_pct, min_days, risk_pct)
        cons_ok = np.isfinite(r1["best_day_pct"]) and r1["best_day_pct"] <= float(cons_pct)
        if r1["breached"]:
            status = f"BREACHED ({r1['breach_reason']} on {r1['breach_date']})"
        elif r1["net_pnl"] > 0 and cons_ok:
            est_pay = r1["net_pnl"] * 0.90
            status = f"PAYOUT_ELIGIBLE_INSTANT (Est. ${est_pay:,.0f} @90%)"
        elif r1["net_pnl"] > 0:
            status = f"SURVIVED_HOLD (BestDay={r1['best_day_pct']:.1f}%>30%)"
        else:
            status = "SURVIVED_NEGATIVE_PNL"
        res = r1
        pass_date = "DAY_1_FUNDED" if not r1["breached"] else "-"

    return {
        "Firm": "FTMO_CFD",
        "Plan": plan_name, "Account ($)": int(start_bal), "Size Spec": f"RISK_{risk_pct:.2f}PCT",
        "Avg Size": round(res["avg_lot"], 2),
        "Source Trades": int(len(df)), "Trades Taken": int(res["trades_taken"]),
        "Wknd Viol.": int(df["is_wknd_viol"].sum()), "Hol. Viol.": int(df["is_hol_viol"].sum()),
        "Net PnL ($)": round(res["net_pnl"], 2),
        "Ann. Sharpe": res.get("ann_sharpe", 0.0),
        "DD Used (%)": round(res["dd_used_pct"], 1),
        "DLL Used (%)": round(res["dll_used_pct"], 1),
        "Max Float Loss ($)": round(res["max_float_loss"], 2),
        "Best Day (% PnL)": round(res["best_day_pct"], 1) if np.isfinite(res["best_day_pct"]) else np.nan,
        "Pass Date": pass_date, "Status": status,
    }


_ftmo_cfd_all_rows = []
for _ds_label, _csv_name, _run_lbl in FTMO_TEST_DATASETS:
    _csv_path = PROP_REPORT_DIR / _csv_name
    if not _csv_path.exists():
        continue
    _raw_log = pd.read_csv(_csv_path, low_memory=False)
    _sub = _raw_log[_raw_log["run_label"] == _run_lbl].copy()
    if _sub.empty:
        continue
    _ds_rows = []
    for _plan, _mode, _start, _p1, _p2, _dll, _mll, _mll_m, _cons, _md, _rlist in FTMO_CFD_PRESETS:
        for _rp in _rlist:
            _res = _simulate_ftmo_cfd_objectives(_sub, _plan, _mode, _start, _p1, _p2, _dll, _mll, _mll_m, _cons, _md, _rp)
            _res["Dataset"] = _ds_label; _res["Strategy Log"] = _run_lbl
            _ds_rows.append(_res); _ftmo_cfd_all_rows.append(_res)
    print(f"\n=== PART A — OFFICIAL FTMO CFD OBJECTIVES (1-STEP / 2-STEP / INSTANT): {_ds_label} ({_run_lbl}, {len(_sub)} trades) ===")
    _pcols = ["Plan", "Size Spec", "Trades Taken", "Net PnL ($)", "Ann. Sharpe", "DD Used (%)", "DLL Used (%)", "Best Day (% PnL)", "Status"]
    print(pd.DataFrame(_ds_rows)[_pcols].to_string(index=False))

if _ftmo_cfd_all_rows:
    _ftmo_cfd_df = pd.DataFrame(_ftmo_cfd_all_rows)
    _ftmo_cfd_df.to_csv(PROP_REPORT_DIR / "M5_FTMO_CFD_OBJECTIVES_AUDIT_SUMMARY.csv", index=False)
    _n_pass_ftmo = int((~_ftmo_cfd_df["Status"].str.startswith("BREACHED")).sum())
    _n_clean_ftmo = int(_ftmo_cfd_df["Status"].str.startswith(("PASSED_1STEP", "PASSED_2STEP_FULL", "PAYOUT_ELIGIBLE_INSTANT")).sum())
    print(f"[FTMO CFD OBJECTIVES] Saved {len(_ftmo_cfd_df)} scenarios | Survived: {_n_pass_ftmo} | Passed/Payout-Eligible: {_n_clean_ftmo} -> {PROP_REPORT_DIR / 'M5_FTMO_CFD_OBJECTIVES_AUDIT_SUMMARY.csv'}")


# ----------------------------------------------------------------------------
# PART B: FUNDINGPIPS ZERO ($5K / $10K INSTANT-FUNDED CFD) SIMULATOR
# ----------------------------------------------------------------------------
FP_COMMISSION_PER_LOT_RT = 7.00
FP_EXTRA_SPREAD_SLIPPAGE_USD_PER_OZ = 0.05
FP_NEWS_PROHIBITED_WINDOW_MIN = 10.0
FP_FRIDAY_CLOSE_ET_MIN = 16 * 60 + 45
FP_MAX_OPEN_RISK_PCT = 1.0
FP_DAILY_LOSS_PCT = 3.0
FP_TRAILING_LOSS_PCT = 5.0
FP_CONSISTENCY_MAX_PCT = 15.0
FP_MIN_PROFIT_DAY_PCT = 0.25
FP_MIN_PROFIT_DAYS_30D = 7
FP_SAFETY_CUSHION_PCT = 3.0
FP_MIN_WITHDRAW_PCT = 1.0          # Official Zero rule: min 1% reward above 3% safety cushion (>= 4% total profit)
FP_METALS_LEVERAGE = 30.0          # Official FundingPips Metals leverage (1:30)
FP_PLATFORM_UTC_OFFSET_H = 3       # Official FundingPips Platform Time (UTC+3) daily reset
FP_OZ_PER_LOT = 100.0

# Official FundingPips 1-Step Labs001 ($100K for $99) Parameters
LABS_ACCOUNT_SIZE = 100000.0
LABS_FEE_USD = 99.0
LABS_EVAL_TARGET_PCT = 5.0         # $5,000
LABS_DAILY_LOSS_PCT = 1.0          # $1,000 hard breach (higher of opening balance/equity, resets 00:00 UTC+3)
LABS_MAX_LOSS_EOD_PCT = 3.0        # $3,000 trailing EOD (locks permanently at $100,000 once EOD >= $103,000)
LABS_REWARD_UNLOCK_PCT = 3.0       # Must be >= +3% ($3,000) every time you request a reward
LABS_MIN_DAY_PROFIT_USD = 200.0    # Must be up >= $200 on the day of the request
LABS_MAX_REQ_PROFIT_USD = 1000.0   # Max $1,000 profit per daily request ($850 net @ 85%)
LABS_PROFIT_SPLIT = 0.85
LABS_COMM_PER_LOT_RT = 5.00        # Official FundingPips 1-Step Labs001 Metals commission ($5/lot RT)
LABS_EXTRA_SPREAD_SLIP_OZ = 0.05
LABS_NEWS_DEDUCT_MINUTES = 5       # Master +/-5m soft-breach profit deduction (exempt if opened >= 5h before)

_cal_matches = sorted(PROP_REPORT_DIR.glob("*CALENDAR*UTC*.csv"))
_fp_cal_path = _cal_matches[0] if _cal_matches else (PROP_REPORT_DIR / "M5_SCHEDULED_EVENT_CALENDAR_UTC.csv")
if _fp_cal_path.exists():
    _fp_cal_df = pd.read_csv(_fp_cal_path, low_memory=False)
    _fp_ev_col = "event_utc" if "event_utc" in _fp_cal_df.columns else _fp_cal_df.columns[0]
    FP_EVENT_EPOCH_SEC = np.sort(_to_unix_sec(_fp_cal_df[_fp_ev_col].dropna()))
else:
    FP_EVENT_EPOCH_SEC = np.array([], dtype=np.int64)

FP_ACCOUNT_PRESETS = [
    ("FP_ZERO_5K",  5000.0,  [0.01, "AUTO_FLOAT_040_EA_STOP85", "AUTO_FLOAT_070_EA_STOP85"]),
    ("FP_ZERO_10K", 10000.0, [0.01, "AUTO_FLOAT_040_EA_STOP85", "AUTO_FLOAT_070_EA_STOP85"]),
]

FP_TEST_DATASETS = _discover_prop_datasets(PROP_REPORT_DIR, firm_mode="FUNDINGPIPS", max_top_per_group=4)
print(f"\n[CELL 3 DYNAMIC DISCOVERY] Auto-discovered {len(FP_TEST_DATASETS)} FundingPips Zero datasets from {PROP_REPORT_DIR}")


def _simulate_fundingpips_zero(
    trades_df, plan_name, start_bal, lot_spec,
    event_epoch_sec=FP_EVENT_EPOCH_SEC,
    enforce_news_hard_breach=True,
    enforce_weekend_hard_breach=True,
    hard_float_stop_usd=None,
):
    is_auto = isinstance(lot_spec, str) and lot_spec.startswith("AUTO_FLOAT_")
    use_ea_hard_stop = isinstance(lot_spec, str) and "EA_STOP85" in lot_spec
    if use_ea_hard_stop and hard_float_stop_usd is None:
        hard_float_stop_usd = float(start_bal) * 0.0085
    if is_auto:
        _tok = lot_spec.split("_")[2]
        auto_risk_frac = int(_tok) / 10000.0
    else:
        auto_risk_frac = None

    df = trades_df.copy()
    entry_col = next((c for c in ("dt", "entry_dt") if c in df.columns), None)
    exit_col = next((c for c in ("exit_dt", "dt") if c in df.columns), entry_col)
    df["fp_entry_ts"] = pd.to_datetime(df[entry_col], utc=True)
    df["fp_exit_ts"] = pd.to_datetime(df[exit_col], utc=True)
    df = df.sort_values("fp_entry_ts", kind="stable").reset_index(drop=True)
    df["fp_day"] = (df["fp_exit_ts"] + pd.Timedelta(hours=FP_PLATFORM_UTC_OFFSET_H)).dt.date
    df["fp_in_sec"] = _to_unix_sec(df["fp_entry_ts"])
    df["fp_out_sec"] = _to_unix_sec(df["fp_exit_ts"])
    df = _attach_et_market_close_flags(df, entry_col, exit_col, 16 * 60 + 55, FP_FRIDAY_CLOSE_ET_MIN)

    qty_col = pd.to_numeric(df["qty_oz"], errors="coerce").replace(0, np.nan).fillna(1.0) if "qty_oz" in df.columns else pd.Series(1.0, index=df.index)
    pnl_per_oz = pd.to_numeric(df["net_pnl"], errors="coerce").fillna(0.0) / qty_col
    intra_dd_per_oz = (pd.to_numeric(df["intratrade_max_dd_usd"], errors="coerce").fillna(0.0) / qty_col) if "intratrade_max_dd_usd" in df.columns else np.maximum(0.0, -pnl_per_oz)
    if "initial_stop_distance" in df.columns:
        sl_per_oz = pd.to_numeric(df["initial_stop_distance"], errors="coerce").abs().fillna(0.0)
    elif "atr_at_signal" in df.columns:
        sl_per_oz = 2.0 * pd.to_numeric(df["atr_at_signal"], errors="coerce").abs().fillna(5.0)
    else:
        sl_per_oz = np.maximum(intra_dd_per_oz, 8.0)

    df["pnl_oz"] = pnl_per_oz.to_numpy(float)
    df["intra_oz"] = intra_dd_per_oz.to_numpy(float)
    df["sl_oz"] = np.maximum(sl_per_oz.to_numpy(float), 2.0)

    max_open_risk_usd = float(start_bal) * (FP_MAX_OPEN_RISK_PCT / 100.0)
    max_trailing_dd_usd = float(start_bal) * (FP_TRAILING_LOSS_PCT / 100.0)
    daily_loss_frac = FP_DAILY_LOSS_PCT / 100.0
    min_prof_day_usd = float(start_bal) * (FP_MIN_PROFIT_DAY_PCT / 100.0)
    safety_cushion_usd = float(start_bal) * (FP_SAFETY_CUSHION_PCT / 100.0)
    news_win_sec = int(FP_NEWS_PROHIBITED_WINDOW_MIN * 60)

    bal = float(start_bal)
    peak_eq = float(start_bal)
    dd_floor = float(start_bal) - max_trailing_dd_usd

    breached, breach_reason, breach_date = False, "SURVIVED", None
    trades_taken, skipped_high_vol, news_violations, wknd_violations = 0, 0, 0, 0
    lots_used = []
    fp_trade_pnls, fp_trade_dates = [], []
    max_float_loss_seen, max_daily_loss_seen, max_trail_dd_seen = 0.0, 0.0, 0.0
    biggest_win_trade, biggest_loss_trade = 0.0, 0.0
    day_pnls = {}

    for day, grp in df.groupby("fp_day", sort=True):
        day_baseline = bal
        day_dll_usd = day_baseline * daily_loss_frac
        day_pnl = 0.0

        for row in grp.itertuples(index=False):
            if bool(row.is_wknd_viol):
                wknd_violations += 1
                if enforce_weekend_hard_breach:
                    breached, breach_reason, breach_date = True, "WEEKEND_HOLD_FRI1645ET", str(day)
                    break

            if len(event_epoch_sec) > 0:
                idx_lo = np.searchsorted(event_epoch_sec, int(row.fp_in_sec) - news_win_sec, side="left")
                idx_hi = np.searchsorted(event_epoch_sec, int(row.fp_out_sec) + news_win_sec, side="right")
                if idx_hi > idx_lo:
                    news_violations += 1
                    if enforce_news_hard_breach:
                        breached, breach_reason, breach_date = True, "NEWS_WINDOW_10M_BAN", str(day)
                        break

            if is_auto:
                if row.sl_oz * 1.0 > float(start_bal) * 0.0085:
                    skipped_high_vol += 1
                    continue
                target_risk_usd = float(start_bal) * auto_risk_frac
                raw_lots = np.floor((target_risk_usd / max(row.sl_oz * FP_OZ_PER_LOT, 1.0)) / 0.01) * 0.01
                _epx = float(getattr(row, "entry_price", 2500.0)) if pd.notna(getattr(row, "entry_price", 2500.0)) else 2500.0
                _max_lev_lot = np.floor((bal * 0.50 * FP_METALS_LEVERAGE) / (_epx * FP_OZ_PER_LOT) * 100.0) / 100.0
                lots = round(float(np.clip(raw_lots, 0.01, min(0.05, max(0.01, float(_max_lev_lot))))), 2)
            else:
                lots = float(lot_spec)

            oz = lots * FP_OZ_PER_LOT
            comm = lots * FP_COMMISSION_PER_LOT_RT
            extra_slip = oz * float(FP_EXTRA_SPREAD_SLIPPAGE_USD_PER_OZ)
            t_pnl = row.pnl_oz * oz - comm - extra_slip
            t_float_loss = row.intra_oz * oz + comm + extra_slip

            if hard_float_stop_usd is not None and t_float_loss >= hard_float_stop_usd:
                t_float_loss = hard_float_stop_usd
                t_pnl = -hard_float_stop_usd

            trades_taken += 1
            lots_used.append(lots)
            max_float_loss_seen = max(max_float_loss_seen, t_float_loss)

            if t_float_loss >= max_open_risk_usd:
                bal = max(0.0, bal - max_open_risk_usd)
                breached, breach_reason, breach_date = True, "MAX_OPEN_RISK_1PCT_FLOAT", str(day)
                break

            worst_eq = bal - t_float_loss
            intra_day_loss = max(0.0, day_baseline - worst_eq)
            max_daily_loss_seen = max(max_daily_loss_seen, intra_day_loss)
            max_trail_dd_seen = max(max_trail_dd_seen, max(0.0, max_trailing_dd_usd - (worst_eq - dd_floor)))

            if intra_day_loss >= day_dll_usd:
                bal = max(0.0, day_baseline - day_dll_usd)
                breached, breach_reason, breach_date = True, "DAILY_LOSS_3PCT_INTRADAY", str(day)
                break
            if worst_eq <= dd_floor:
                bal = max(dd_floor, bal + t_pnl)
                breached, breach_reason, breach_date = True, "TRAILING_DD_5PCT_INTRADAY", str(day)
                break

            bal += t_pnl
            fp_trade_pnls.append(t_pnl); fp_trade_dates.append(day)
            day_pnl += t_pnl
            if t_pnl > biggest_win_trade:
                biggest_win_trade = t_pnl
            if t_pnl < 0 and abs(t_pnl) > biggest_loss_trade:
                biggest_loss_trade = abs(t_pnl)

            if bal > peak_eq:
                peak_eq = bal
                dd_floor = max(dd_floor, min(peak_eq - max_trailing_dd_usd, float(start_bal)))

            max_trail_dd_seen = max(max_trail_dd_seen, max(0.0, max_trailing_dd_usd - (bal - dd_floor)))
            realized_day_loss = max(0.0, day_baseline - bal)
            max_daily_loss_seen = max(max_daily_loss_seen, realized_day_loss)
            if realized_day_loss >= day_dll_usd:
                breached, breach_reason, breach_date = True, "DAILY_LOSS_3PCT_CLOSE", str(day)
                break
            if bal <= dd_floor:
                breached, breach_reason, breach_date = True, "TRAILING_DD_5PCT_CLOSE", str(day)
                break

        day_pnls[day] = day_pnl
        if breached:
            break

    total_pnl = bal - float(start_bal)
    best_day = max(day_pnls.values()) if day_pnls else 0.0
    cons_score_pct = (best_day / total_pnl * 100.0) if total_pnl > 0 else np.nan
    _qual_dates = sorted(d for d, v in day_pnls.items() if v >= min_prof_day_usd)
    prof_days_total = len(_qual_dates)
    # Official FundingPips Zero rule: >= 7 profitable days (>=0.25%) within ANY rolling 30-day period
    max_prof_days_30d = 0
    for _qi, _qd in enumerate(_qual_dates):
        _cnt = 0
        for _qj in range(_qi, len(_qual_dates)):
            if (_qual_dates[_qj] - _qd).days <= 30:
                _cnt += 1
            else:
                break
        if _cnt > max_prof_days_30d:
            max_prof_days_30d = _cnt
    _sorted_days = sorted(day_pnls.keys())
    max_inact_gap_d = max(((_sorted_days[k] - _sorted_days[k - 1]).days for k in range(1, len(_sorted_days))), default=0)
    min_req_total_usd = float(start_bal) * ((FP_SAFETY_CUSHION_PCT + FP_MIN_WITHDRAW_PCT) / 100.0)

    c1_cons = (np.isfinite(cons_score_pct) and cons_score_pct <= FP_CONSISTENCY_MAX_PCT)
    c2_days = (max_prof_days_30d >= FP_MIN_PROFIT_DAYS_30D)
    c3_cush = (total_pnl >= min_req_total_usd)
    c4_wl = (biggest_loss_trade <= biggest_win_trade) and (biggest_win_trade > 0)
    payout_eligible = (not breached) and c1_cons and c2_days and c3_cush and c4_wl
    withdrawable = max(0.0, (total_pnl - safety_cushion_usd) * 0.95) if payout_eligible else 0.0

    if breached:
        status = f"BREACHED ({breach_reason} on {breach_date})"
    elif payout_eligible:
        status = f"PAYOUT_ELIGIBLE (Est. ${withdrawable:,.0f} @95%)"
    else:
        fails = []
        if not c1_cons: fails.append(f"Cons={cons_score_pct:.1f}%>15%")
        if not c2_days: fails.append(f"Max30dProfDays={max_prof_days_30d}<7")
        if not c3_cush: fails.append(f"PnL<4%(${min_req_total_usd:.0f})")
        if not c4_wl: fails.append("MaxLoss>MaxWin")
        status = "SURVIVED_HOLD (" + ",".join(fails) + ")"

    return {
        "Firm": "FUNDINGPIPS_ZERO",
        "Plan": plan_name, "Account ($)": int(start_bal), "Size Spec": str(lot_spec),
        "Avg Size": round(float(np.mean(lots_used)) if lots_used else 0.0, 3),
        "Source Trades": int(len(df)), "Trades Taken": int(trades_taken), "Vol Skips": int(skipped_high_vol),
        "Wknd Viol.": int(wknd_violations), "Hol. Viol.": int(df["is_hol_viol"].sum()),
        "Net PnL ($)": round(total_pnl, 2),
        "Ann. Sharpe": _prop_ann_sharpe(fp_trade_pnls, fp_trade_dates),
        "Max Float Loss ($)": round(max_float_loss_seen, 2),
        "Float (% Lim)": round(max_float_loss_seen / max_open_risk_usd * 100.0, 1),
        "DD Used (%)": round(max_trail_dd_seen / max_trailing_dd_usd * 100.0, 1),
        "Cons. (%)": round(cons_score_pct, 1) if np.isfinite(cons_score_pct) else np.nan,
        "Prof Days": int(prof_days_total), "Max30d ProfDays": int(max_prof_days_30d), "MaxGap(d)": int(max_inact_gap_d), "Status": status,
    }


_fp_all_rows = []
for _ds_label, _csv_name, _run_lbl in FP_TEST_DATASETS:
    _csv_path = PROP_REPORT_DIR / _csv_name
    if not _csv_path.exists():
        continue
    _raw_log = pd.read_csv(_csv_path, low_memory=False)
    _sub = _raw_log[_raw_log["run_label"] == _run_lbl].copy()
    if _sub.empty:
        continue
    _ds_rows = []
    for _plan, _start, _lot_list in FP_ACCOUNT_PRESETS:
        for _lspec in _lot_list:
            _res = _simulate_fundingpips_zero(_sub, _plan, _start, _lspec)
            _res["Dataset"] = _ds_label; _res["Strategy Log"] = _run_lbl
            _ds_rows.append(_res); _fp_all_rows.append(_res)
    print(f"\n=== PART B — FUNDINGPIPS ZERO: {_ds_label} ({_run_lbl}, {len(_sub)} trades) ===")
    _fp_cols = ["Plan", "Size Spec", "Trades Taken", "Vol Skips", "Wknd Viol.", "Net PnL ($)", "Ann. Sharpe", "Float (% Lim)", "DD Used (%)", "Cons. (%)", "Max30d ProfDays", "MaxGap(d)", "Status"]
    print(pd.DataFrame(_ds_rows)[_fp_cols].to_string(index=False))

if _fp_all_rows:
    _fp_df = pd.DataFrame(_fp_all_rows)
    _fp_df.to_csv(PROP_REPORT_DIR / "M5_FUNDINGPIPS_ZERO_SIMULATION_SUMMARY.csv", index=False)
    print(f"[FUNDINGPIPS SIMULATOR] Saved {len(_fp_df)} scenarios to {PROP_REPORT_DIR / 'M5_FUNDINGPIPS_ZERO_SIMULATION_SUMMARY.csv'}")


# ----------------------------------------------------------------------------
# PART B2: FUNDINGPIPS 1-STEP LABS001 ($100K FOR $99) FULL 2-PHASE SIMULATOR
#          v36: Optional Soft Daily-Loss Circuit Breaker (UTC+3) + 25d Heartbeat
# ----------------------------------------------------------------------------
def _simulate_fundingpips_labs001(
    trades_df,
    risk_pct=0.25,
    event_epoch_sec=FP_EVENT_EPOCH_SEC,
    enforce_master_news_deduct=True,
    soft_daily_loss_pct=None,
    heartbeat_days=None,
):
    """Official FundingPips 1-Step Labs001 ($100K for $99) Evaluation -> Master simulator.
    Optional EA guards:
      - soft_daily_loss_pct (e.g. 0.60): pauses new entries for the rest of the UTC+3 day
        once realized daily loss >= soft_daily_loss_pct of day_start_bal.
      - heartbeat_days (e.g. 25): executes a 0.01-lot micro-trade (~$0.35 cost) if N calendar
        days pass without a trade to prevent the 30-day inactivity breach.
    """
    df = trades_df.copy()
    entry_col = "dt" if "dt" in df.columns else "entry_dt"
    exit_col = "exit_dt" if "exit_dt" in df.columns else entry_col
    df["lb_entry_ts"] = pd.to_datetime(df[entry_col], utc=True)
    df["lb_exit_ts"] = pd.to_datetime(df[exit_col], utc=True)
    df = df.sort_values("lb_entry_ts", kind="stable").reset_index(drop=True)
    df["lb_day"] = (df["lb_exit_ts"] + pd.Timedelta(hours=FP_PLATFORM_UTC_OFFSET_H)).dt.date
    df["lb_in_sec"] = _to_unix_sec(df["lb_entry_ts"])
    df["lb_out_sec"] = _to_unix_sec(df["lb_exit_ts"])

    qty = pd.to_numeric(df["qty_oz"], errors="coerce").replace(0, np.nan).fillna(1.0) if "qty_oz" in df.columns else pd.Series(1.0, index=df.index)
    pnl_oz = pd.to_numeric(df["net_pnl"], errors="coerce").fillna(0.0) / qty
    intra_oz = (pd.to_numeric(df["intratrade_max_dd_usd"], errors="coerce").fillna(0.0) / qty) if "intratrade_max_dd_usd" in df.columns else np.maximum(0.0, -pnl_oz)
    if "initial_stop_distance" in df.columns:
        sl_oz = pd.to_numeric(df["initial_stop_distance"], errors="coerce").abs().clip(lower=2.0)
    elif "atr_at_signal" in df.columns:
        sl_oz = (2.0 * pd.to_numeric(df["atr_at_signal"], errors="coerce").abs().fillna(5.0)).clip(lower=2.0)
    else:
        sl_oz = np.maximum(intra_oz, 8.0)

    def _run_phase(start_i, is_master=False):
        bal = float(LABS_ACCOUNT_SIZE)
        mll_amt = LABS_ACCOUNT_SIZE * (LABS_MAX_LOSS_EOD_PCT / 100.0)
        mll_floor = LABS_ACCOUNT_SIZE - mll_amt
        highest_eod = float(LABS_ACCOUNT_SIZE)
        target_usd = LABS_ACCOUNT_SIZE * (LABS_EVAL_TARGET_PCT / 100.0)
        reward_unlock_usd = LABS_ACCOUNT_SIZE * (LABS_REWARD_UNLOCK_PCT / 100.0)

        cur_day = None
        day_start_bal = bal
        day_pnl = 0.0
        day_paused = False
        breaker_skips = 0
        hb_trades = 0
        max_dd_pct, max_dll_pct, max_float_loss = 0.0, 0.0, 0.0
        trades_taken = 0
        lots_list = []
        lb_trade_pnls, lb_trade_dates = [], []
        breached, breach_reason, breach_date = False, None, None
        pass_idx, pass_date = None, None
        total_withdrawn_gross, payout_count, first_payout_date = 0.0, 0, None
        news_deducted_usd = 0.0
        days_traded = []

        for i in range(start_i, len(df)):
            d = df["lb_day"].iloc[i]
            if cur_day is not None and d != cur_day:
                if is_master and (bal - LABS_ACCOUNT_SIZE) >= reward_unlock_usd and day_pnl >= LABS_MIN_DAY_PROFIT_USD:
                    req = min(LABS_MAX_REQ_PROFIT_USD, bal - LABS_ACCOUNT_SIZE)
                    bal -= req
                    total_withdrawn_gross += req
                    payout_count += 1
                    if first_payout_date is None:
                        first_payout_date = str(cur_day)
                if bal > highest_eod:
                    highest_eod = bal
                    mll_floor = max(mll_floor, min(highest_eod - mll_amt, LABS_ACCOUNT_SIZE))
                if heartbeat_days is not None and heartbeat_days > 0:
                    _gap_now = (d - cur_day).days
                    if _gap_now >= int(heartbeat_days):
                        _n_hb = int(_gap_now // int(heartbeat_days))
                        hb_trades += _n_hb
                        bal -= _n_hb * (0.30 + LABS_COMM_PER_LOT_RT * 0.01)
                day_start_bal = bal
                day_pnl = 0.0
                day_paused = False
            cur_day = d

            # Soft Daily-Loss Circuit Breaker gate (UTC+3 day)
            if soft_daily_loss_pct is not None and day_start_bal > 0:
                if (day_start_bal - bal) / day_start_bal * 100.0 >= float(soft_daily_loss_pct):
                    day_paused = True
            if day_paused:
                breaker_skips += 1
                continue

            days_traded.append(d)

            unit_sl = float(sl_oz.iloc[i]) + LABS_EXTRA_SPREAD_SLIP_OZ + (LABS_COMM_PER_LOT_RT / FP_OZ_PER_LOT)
            risk_usd = LABS_ACCOUNT_SIZE * (float(risk_pct) / 100.0)
            raw_lots = np.floor((risk_usd / (unit_sl * FP_OZ_PER_LOT)) * 100.0) / 100.0
            entry_px = float(df["entry_price"].iloc[i]) if "entry_price" in df.columns and pd.notna(df["entry_price"].iloc[i]) else 2500.0
            max_lev_lots = np.floor((bal * 0.50 * FP_METALS_LEVERAGE) / (entry_px * FP_OZ_PER_LOT) * 100.0) / 100.0
            lots = max(0.01, min(float(raw_lots), max(0.01, float(max_lev_lots))))
            lots_list.append(lots)
            oz = lots * FP_OZ_PER_LOT

            comm = lots * LABS_COMM_PER_LOT_RT
            slip = oz * LABS_EXTRA_SPREAD_SLIP_OZ
            t_pnl = float(pnl_oz.iloc[i]) * oz - comm - slip
            t_intra = float(intra_oz.iloc[i]) * oz + comm + slip
            max_float_loss = max(max_float_loss, t_intra)

            if is_master and enforce_master_news_deduct and t_pnl > 0 and len(event_epoch_sec) > 0:
                in_s, out_s = int(df["lb_in_sec"].iloc[i]), int(df["lb_out_sec"].iloc[i])
                win_s = int(LABS_NEWS_DEDUCT_MINUTES * 60)
                idx_in = np.searchsorted(event_epoch_sec, in_s - win_s, side="left")
                hit_in = (idx_in < len(event_epoch_sec) and event_epoch_sec[idx_in] <= in_s + win_s)
                idx_out = np.searchsorted(event_epoch_sec, out_s - win_s, side="left")
                hit_out = (idx_out < len(event_epoch_sec) and event_epoch_sec[idx_out] <= out_s + win_s and (event_epoch_sec[idx_out] - in_s) < 18000)
                if hit_in or hit_out:
                    news_deducted_usd += t_pnl
                    t_pnl = 0.0

            trades_taken += 1
            dll_amt_day = day_start_bal * (LABS_DAILY_LOSS_PCT / 100.0)
            dll_floor = day_start_bal - dll_amt_day
            worst_eq = bal - t_intra
            max_dll_pct = max(max_dll_pct, max(0.0, (day_start_bal - worst_eq) / dll_amt_day * 100.0))
            max_dd_pct = max(max_dd_pct, max(0.0, (mll_amt - (worst_eq - mll_floor)) / mll_amt * 100.0))

            if worst_eq <= dll_floor:
                breached, breach_reason, breach_date = True, "DAILY_LOSS_1PCT_INTRADAY", str(d)
                bal = max(0.0, dll_floor)
                break
            if worst_eq <= mll_floor:
                breached, breach_reason, breach_date = True, "TRAILING_EOD_3PCT_INTRADAY", str(d)
                bal = max(0.0, mll_floor)
                break

            bal += t_pnl
            lb_trade_pnls.append(t_pnl); lb_trade_dates.append(d)
            day_pnl += t_pnl
            if soft_daily_loss_pct is not None and day_start_bal > 0:
                if (day_start_bal - bal) / day_start_bal * 100.0 >= float(soft_daily_loss_pct):
                    day_paused = True

            max_dll_pct = max(max_dll_pct, max(0.0, (day_start_bal - bal) / dll_amt_day * 100.0))
            max_dd_pct = max(max_dd_pct, max(0.0, (mll_amt - (bal - mll_floor)) / mll_amt * 100.0))

            if bal <= dll_floor:
                breached, breach_reason, breach_date = True, "DAILY_LOSS_1PCT_CLOSE", str(d)
                break
            if bal <= mll_floor:
                breached, breach_reason, breach_date = True, "TRAILING_EOD_3PCT_CLOSE", str(d)
                break
            if not is_master and (bal - LABS_ACCOUNT_SIZE) >= target_usd:
                pass_idx, pass_date = i + 1, str(d)
                break

        if is_master and not breached and (bal - LABS_ACCOUNT_SIZE) >= reward_unlock_usd and day_pnl >= LABS_MIN_DAY_PROFIT_USD:
            req = min(LABS_MAX_REQ_PROFIT_USD, bal - LABS_ACCOUNT_SIZE)
            bal -= req
            total_withdrawn_gross += req
            payout_count += 1
            if first_payout_date is None:
                first_payout_date = str(cur_day)

        _u_days = sorted(set(days_traded))
        max_gap_d = max(((_u_days[k] - _u_days[k - 1]).days for k in range(1, len(_u_days))), default=0)
        eff_gap_d = min(max_gap_d, int(heartbeat_days)) if (heartbeat_days is not None and heartbeat_days > 0) else max_gap_d
        return {
            "breached": breached, "breach_reason": breach_reason, "breach_date": breach_date,
            "passed": (pass_idx is not None), "next_idx": pass_idx, "pass_date": pass_date,
            "trades": trades_taken, "avg_lots": round(float(np.mean(lots_list)), 3) if lots_list else 0.0,
            "net_pnl": round(bal - LABS_ACCOUNT_SIZE + total_withdrawn_gross, 2),
            "dd_pct": round(max_dd_pct, 1), "dll_pct": round(max_dll_pct, 1),
            "max_float_loss": round(max_float_loss, 2),
            "payout_count": int(payout_count),
            "net_payout_85": round(total_withdrawn_gross * LABS_PROFIT_SPLIT, 2),
            "first_payout_date": first_payout_date or "-",
            "news_deduct": round(news_deducted_usd, 2),
            "max_gap_d": int(max_gap_d),
            "eff_gap_d": int(eff_gap_d),
            "breaker_skips": int(breaker_skips),
            "hb_trades": int(hb_trades),
            "trade_pnls": lb_trade_pnls,
            "trade_dates": lb_trade_dates,
        }

    p1 = _run_phase(0, is_master=False)
    if p1["breached"]:
        status = f"BREACHED_EVAL ({p1['breach_reason']} on {p1['breach_date']})"
        p2 = None
    elif not p1["passed"]:
        status = f"EVAL_IN_PROGRESS (${p1['net_pnl']:,.0f} / $5,000)"
        p2 = None
    else:
        p2 = _run_phase(p1["next_idx"], is_master=True)
        if p2["breached"]:
            status = f"BREACHED_MASTER ({p2['breach_reason']} {p2['breach_date']} | Eval:{p1['pass_date']} | Paid:{p2['payout_count']}x=${p2['net_payout_85']:,.0f})"
        elif p2["payout_count"] > 0:
            status = f"MASTER_PAYOUTS ({p2['payout_count']}x = ${p2['net_payout_85']:,.0f} @85% | Eval:{p1['pass_date']})"
        else:
            status = f"EVAL_PASSED_MASTER_BUILDING (Eval:{p1['pass_date']} | MasterPnL:${p2['net_pnl']:,.0f})"

    total_net_pnl = round(p1["net_pnl"] + (p2["net_pnl"] if p2 else 0.0), 2)
    _lb_all_pnls = p1["trade_pnls"] + (p2["trade_pnls"] if p2 else [])
    _lb_all_dates = p1["trade_dates"] + (p2["trade_dates"] if p2 else [])
    _lb_ann_sh = _prop_ann_sharpe(_lb_all_pnls, _lb_all_dates)
    return {
        "Firm": "FUNDINGPIPS_LABS001",
        "Plan": "FP_1STEP_LABS001_100K",
        "Account ($)": int(LABS_ACCOUNT_SIZE),
        "Fee ($)": int(LABS_FEE_USD),
        "Size Spec": f"RISK_{float(risk_pct):.2f}PCT",
        "Soft Breaker": "OFF" if soft_daily_loss_pct is None else f"{float(soft_daily_loss_pct):.2f}%",
        "Avg Size": p1["avg_lots"],
        "Source Trades": int(len(df)),
        "Trades Taken": int(p1["trades"] + (p2["trades"] if p2 else 0)),
        "Breaker Skips": int(p1["breaker_skips"] + (p2["breaker_skips"] if p2 else 0)),
        "HB Trades": int(p1["hb_trades"] + (p2["hb_trades"] if p2 else 0)),
        "Eval Pass Date": p1["pass_date"] or "-",
        "Eval DD (%)": p1["dd_pct"],
        "Eval DLL (%)": p1["dll_pct"],
        "Master Payouts": int(p2["payout_count"]) if p2 else 0,
        "Net Payout @85% ($)": p2["net_payout_85"] if p2 else 0.0,
        "ROI on $99 (%)": round((p2["net_payout_85"] / LABS_FEE_USD * 100.0), 1) if p2 else 0.0,
        "News Ded. ($)": p2["news_deduct"] if p2 else 0.0,
        "MaxGap(d)": max(p1["max_gap_d"], p2["max_gap_d"] if p2 else 0),
        "EffGap(d)": max(p1["eff_gap_d"], p2["eff_gap_d"] if p2 else 0),
        "Net PnL ($)": total_net_pnl,
        "Ann. Sharpe": _lb_ann_sh,
        "DD Used (%)": max(p1["dd_pct"], p2["dd_pct"] if p2 else 0.0),
        "Max Float Loss ($)": max(p1["max_float_loss"], p2["max_float_loss"] if p2 else 0.0),
        "Status": status,
    }


LABS_RISK_LEVELS = (0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00, 1.50, 2.00)
_labs_all_rows = []
for _ds_label, _csv_name, _run_lbl in FTMO_TEST_DATASETS:
    _csv_path = PROP_REPORT_DIR / _csv_name
    if not _csv_path.exists():
        continue
    _raw_log = pd.read_csv(_csv_path, low_memory=False)
    _sub = _raw_log[_raw_log["run_label"] == _run_lbl].copy()
    if _sub.empty:
        continue
    _ds_rows = []
    for _rp_labs in LABS_RISK_LEVELS:
        _res = _simulate_fundingpips_labs001(_sub, risk_pct=_rp_labs)
        _res["Dataset"] = _ds_label; _res["Strategy Log"] = _run_lbl
        _ds_rows.append(_res); _labs_all_rows.append(_res)
    print(f"\n=== PART B2 — FUNDINGPIPS 1-STEP LABS001 ($100K FOR $99): {_ds_label} ({_run_lbl}, {len(_sub)} trades) ===")
    _lb_cols = ["Size Spec", "Avg Size", "Ann. Sharpe", "Eval Pass Date", "Eval DD (%)", "Eval DLL (%)", "Master Payouts", "Net Payout @85% ($)", "ROI on $99 (%)", "News Ded. ($)", "Status"]
    print(pd.DataFrame(_ds_rows)[_lb_cols].to_string(index=False))

if _labs_all_rows:
    _labs_df = pd.DataFrame(_labs_all_rows)
    _labs_df.to_csv(PROP_REPORT_DIR / "M5_FUNDINGPIPS_LABS001_SIMULATION_SUMMARY.csv", index=False)
    _lb_agg = _labs_df.groupby("Size Spec", sort=True).agg(
        Scenarios=("Status", "count"),
        Eval_Pass=("Eval Pass Date", lambda s: int((s != "-").sum())),
        Eval_Breach=("Status", lambda s: int(s.astype(str).str.startswith("BREACHED_EVAL").sum())),
        Master_Breach=("Status", lambda s: int(s.astype(str).str.startswith("BREACHED_MASTER").sum())),
        Paid_Runs=("Master Payouts", lambda s: int((s > 0).sum())),
        Avg_Payouts=("Master Payouts", "mean"),
        Avg_Net85_USD=("Net Payout @85% ($)", "mean"),
        Max_Net85_USD=("Net Payout @85% ($)", "max"),
        Avg_ROI_Pct=("ROI on $99 (%)", "mean"),
        Avg_Ann_Sharpe=("Ann. Sharpe", "mean"),
    ).reset_index()
    _lb_agg["Eval_Pass_%"] = (_lb_agg["Eval_Pass"] / _lb_agg["Scenarios"] * 100.0).round(1)
    _lb_agg["Zero_Breach_%"] = ((_lb_agg["Scenarios"] - _lb_agg["Eval_Breach"] - _lb_agg["Master_Breach"]) / _lb_agg["Scenarios"] * 100.0).round(1)
    _lb_agg.to_csv(PROP_REPORT_DIR / "M5_FUNDINGPIPS_LABS001_RISK_FRONTIER.csv", index=False)
    print("\n=== PART B2 SUMMARY — FUNDINGPIPS 1-STEP LABS001 RISK FRONTIER (0.20% TO 2.00% RISK/TRADE) ===")
    print(_lb_agg[["Size Spec", "Scenarios", "Eval_Pass_%", "Zero_Breach_%", "Avg_Ann_Sharpe", "Eval_Breach", "Master_Breach", "Paid_Runs", "Avg_Payouts", "Avg_Net85_USD", "Max_Net85_USD", "Avg_ROI_Pct"]].round(2).to_string(index=False))
    print(f"[FUNDINGPIPS LABS001 SIMULATOR] Saved {len(_labs_df)} scenarios to {PROP_REPORT_DIR / 'M5_FUNDINGPIPS_LABS001_SIMULATION_SUMMARY.csv'}")

# ----------------------------------------------------------------------------
# PART B2-SB: LABS001 EA SOFT DAILY-LOSS CIRCUIT BREAKER (UTC+3) + 25D HEARTBEAT
#             Tests OFF vs 0.50% vs 0.60% daily pause at 0.25%–0.50% risk
# ----------------------------------------------------------------------------
LABS_SB_RISK_LEVELS = (0.25, 0.30, 0.35, 0.40, 0.50)
LABS_SB_THRESHOLDS  = (None, 0.50, 0.60)
LABS_HEARTBEAT_DAYS = 25
_labs_sb_rows = []
for _ds_label, _csv_name, _run_lbl in FTMO_TEST_DATASETS:
    _csv_path = PROP_REPORT_DIR / _csv_name
    if not _csv_path.exists():
        continue
    _raw_log = pd.read_csv(_csv_path, low_memory=False)
    _sub = _raw_log[_raw_log["run_label"] == _run_lbl].copy()
    if _sub.empty:
        continue
    for _rp_sb in LABS_SB_RISK_LEVELS:
        for _sb_pct in LABS_SB_THRESHOLDS:
            _res_sb = _simulate_fundingpips_labs001(
                _sub,
                risk_pct=_rp_sb,
                soft_daily_loss_pct=_sb_pct,
                heartbeat_days=LABS_HEARTBEAT_DAYS,
            )
            _res_sb["Dataset"] = _ds_label
            _res_sb["Strategy Log"] = _run_lbl
            _labs_sb_rows.append(_res_sb)

if _labs_sb_rows:
    _labs_sb_df = pd.DataFrame(_labs_sb_rows)
    _labs_sb_df.to_csv(PROP_REPORT_DIR / "M5_FUNDINGPIPS_LABS001_SOFT_BREAKER_SUMMARY.csv", index=False)
    _sb_agg = _labs_sb_df.groupby(["Size Spec", "Soft Breaker"], sort=True).agg(
        Scenarios=("Status", "count"),
        Eval_Pass=("Eval Pass Date", lambda s: int((s != "-").sum())),
        Eval_Breach=("Status", lambda s: int(s.astype(str).str.startswith("BREACHED_EVAL").sum())),
        Master_Breach=("Status", lambda s: int(s.astype(str).str.startswith("BREACHED_MASTER").sum())),
        Paid_Runs=("Master Payouts", lambda s: int((s > 0).sum())),
        Avg_Skips=("Breaker Skips", "mean"),
        Avg_Payouts=("Master Payouts", "mean"),
        Avg_Net85_USD=("Net Payout @85% ($)", "mean"),
        Max_Net85_USD=("Net Payout @85% ($)", "max"),
        Raw_MaxGap_d=("MaxGap(d)", "max"),
        Eff_MaxGap_d=("EffGap(d)", "max"),
        Avg_Ann_Sharpe=("Ann. Sharpe", "mean"),
    ).reset_index()
    _sb_agg["Eval_Pass_%"] = (_sb_agg["Eval_Pass"] / _sb_agg["Scenarios"] * 100.0).round(1)
    _sb_agg["Zero_Breach_%"] = ((_sb_agg["Scenarios"] - _sb_agg["Eval_Breach"] - _sb_agg["Master_Breach"]) / _sb_agg["Scenarios"] * 100.0).round(1)
    _sb_agg.to_csv(PROP_REPORT_DIR / "M5_FUNDINGPIPS_LABS001_SOFT_BREAKER_FRONTIER.csv", index=False)
    print("\n=== PART B2-SB — LABS001 SOFT DAILY-LOSS CIRCUIT BREAKER (UTC+3) + 25D HEARTBEAT FRONTIER ===")
    print(_sb_agg[["Size Spec", "Soft Breaker", "Scenarios", "Eval_Pass_%", "Zero_Breach_%", "Avg_Ann_Sharpe", "Avg_Skips", "Paid_Runs", "Avg_Payouts", "Avg_Net85_USD", "Max_Net85_USD", "Raw_MaxGap_d", "Eff_MaxGap_d"]].round(2).to_string(index=False))
    print(f"[LABS001 SOFT BREAKER] Saved {len(_labs_sb_df)} scenarios -> {PROP_REPORT_DIR / 'M5_FUNDINGPIPS_LABS001_SOFT_BREAKER_FRONTIER.csv'}")

# ----------------------------------------------------------------------------
# PART C: EXCLUSIVE >= 200 TRADES/YR PROP-FIRM SURVIVAL LEADERBOARD (FTMO CFD + FP ZERO + LABS001)
# ----------------------------------------------------------------------------
_exc_rows = []
for _r in _ftmo_cfd_all_rows + _fp_all_rows + _labs_all_rows:
    _is_200plus = (_r["Source Trades"] >= HIGH_FREQ_MIN_TRADES_12M) and ("OVERLAP" not in str(_r["Dataset"])) and ("OVERLAP" not in str(_r["Strategy Log"]))
    if _is_200plus:
        _exc_rows.append({
            "Firm": _r["Firm"],
            "Dataset": _r["Dataset"],
            "Strategy Log": _r["Strategy Log"],
            "Source Trades": _r["Source Trades"],
            "Plan": _r["Plan"],
            "Size Spec": _r["Size Spec"],
            "Trades Taken": _r["Trades Taken"],
            "Net PnL ($)": _r["Net PnL ($)"],
            "Ann. Sharpe": _r.get("Ann. Sharpe", 0.0),
            "DD Used (%)": _r["DD Used (%)"],
            "Max Float Loss ($)": _r["Max Float Loss ($)"],
            "Status": _r["Status"],
        })

if _exc_rows:
    _exc_df = pd.DataFrame(_exc_rows)
    _exc_df["Passed_Or_Survived"] = ~_exc_df["Status"].astype(str).str.contains("BREACH", na=False)
    _exc_df = _exc_df.sort_values(["Passed_Or_Survived", "Firm", "Net PnL ($)"], ascending=[False, True, False]).reset_index(drop=True)
    _exc_df.to_csv(PROP_REPORT_DIR / "M5_PROP_200PLUS_TRADES_EXCLUSIVE_SUMMARY.csv", index=False)
    print(f"\n=== PART C — EXCLUSIVE >= {HIGH_FREQ_MIN_TRADES_12M} TRADES/YR PROP-FIRM SURVIVAL LEADERBOARD (FTMO CFD, FUNDINGPIPS ZERO & LABS001) ===")
    print(_exc_df[_exc_df["Passed_Or_Survived"]].drop(columns=["Passed_Or_Survived"]).head(30).to_string(index=False))
    print(f"\n[EXCLUSIVE 200+ SUMMARY] Total scenarios tested: {len(_exc_df)} | Survived/Passed: {int(_exc_df['Passed_Or_Survived'].sum())} | Breached: {int((~_exc_df['Passed_Or_Survived']).sum())}")
    print(f"[EXCLUSIVE 200+ SUMMARY] Saved to {PROP_REPORT_DIR / 'M5_PROP_200PLUS_TRADES_EXCLUSIVE_SUMMARY.csv'}")


# ----------------------------------------------------------------------------
# PART D: FTMO CFD ROLLING 24-START JOURNEY TO $1,000 NET PAYOUT (100% DYNAMIC)
# ----------------------------------------------------------------------------
_cfd_sum_matches = sorted(PROP_REPORT_DIR.glob("*ECON_VOL*HOLDOUT*SUMMARY*.csv"))
_cfd_log_matches = sorted(PROP_REPORT_DIR.glob("*ECON_VOL*HOLDOUT*TRADE_LOG*.csv"))

if _cfd_sum_matches and _cfd_log_matches:
    _cfd_sdf = pd.read_csv(_cfd_sum_matches[0])
    _cfd_tdf = pd.read_csv(_cfd_log_matches[0], low_memory=False)
    if "Ret_DD_Ratio" not in _cfd_sdf.columns:
        _cfd_sdf["Ret_DD_Ratio"] = _cfd_sdf["Net PnL (USD)"] / _cfd_sdf["Max DD (USD)"].clip(lower=1.0)
    _cfd_gated = _cfd_sdf[(_cfd_sdf["Policy"] != "BASELINE") & (_cfd_sdf["Net PnL (USD)"] > 0)].sort_values(
        ["Ret_DD_Ratio", "Net PnL (USD)"], ascending=[False, False]
    )

    _cfd_champs = []
    _hf_news = _cfd_gated[(_cfd_gated["Trades"] >= HIGH_FREQ_MIN_TRADES_12M) & (_cfd_gated["Strategy"].astype(str).str.contains("FP_NEWS|FLAT|NEWS", regex=True))]
    if not _hf_news.empty:
        _cfd_champs.append(str(_hf_news.iloc[0]["Strategy"]))
    _hf_all = _cfd_gated[_cfd_gated["Trades"] >= HIGH_FREQ_MIN_TRADES_12M]
    for _, _r in _hf_all.iterrows():
        if str(_r["Strategy"]) not in _cfd_champs:
            _cfd_champs.append(str(_r["Strategy"]))
            break
    _ov_all = _cfd_gated[_cfd_gated["Session filter"].astype(str).str.contains("OVERLAP")]
    if not _ov_all.empty and str(_ov_all.iloc[0]["Strategy"]) not in _cfd_champs:
        _cfd_champs.append(str(_ov_all.iloc[0]["Strategy"]))

    if _cfd_champs:
        _primary_cfd_lbl = _cfd_champs[0]
        _sub_j = _prep_ftmo_cfd_df(_cfd_tdf[_cfd_tdf["run_label"] == _primary_cfd_lbl].copy())
        _sub_j2 = _sub_j.copy()
        _sub_j2["c_in_ts"] = _sub_j2["c_in_ts"] + pd.Timedelta(days=365)
        _sub_j2["c_out_ts"] = _sub_j2["c_out_ts"] + pd.Timedelta(days=365)
        _sub_j2["cest_in_day"] = _sub_j2["c_in_ts"].dt.tz_convert("Europe/Prague").dt.date
        _sub_j2["cest_out_day"] = _sub_j2["c_out_ts"].dt.tz_convert("Europe/Prague").dt.date
        _cfd_tape = pd.concat([_sub_j, _sub_j2], ignore_index=True)

        def _run_ftmo_cfd_journey(account_type, risk_pct):
            step = max(1, len(_sub_j) // 24)
            starts = list(range(0, len(_sub_j), step))[:24]
            passed_days, passed_trades = [], []
            breaches = {"DLL": 0, "MLL": 0, "TIMEOUT": 0}
            for s_idx in starts:
                if account_type == "1_STEP_10K":
                    r1 = _run_ftmo_cfd_phase(_cfd_tape, s_idx, 10000.0, 10.0, 3.0, 10.0, "EOD_TRAILING", 50.0, 0, risk_pct)
                    if r1["breached"]: breaches["DLL" if "DAILY" in r1["breach_reason"] else "MLL"] += 1; continue
                    if not r1["passed"]: breaches["TIMEOUT"] += 1; continue
                    r2 = _run_ftmo_cfd_phase(_cfd_tape, r1["next_idx"], 10000.0, (FTMO_CFD_TARGET_NET_USD / 0.90) / 100.0, 3.0, 10.0, "EOD_TRAILING", 50.0, 0, risk_pct)
                    if r2["breached"]: breaches["DLL" if "DAILY" in r2["breach_reason"] else "MLL"] += 1; continue
                    if not r2["passed"]: breaches["TIMEOUT"] += 1; continue
                    d_tot = int((_cfd_tape.iloc[r2["next_idx"] - 1]["c_out_ts"] - _cfd_tape.iloc[s_idx]["c_in_ts"]).days) + 2
                    passed_days.append(max(d_tot, 14)); passed_trades.append(r1["trades_taken"] + r2["trades_taken"])
                elif account_type == "2_STEP_10K":
                    r1 = _run_ftmo_cfd_phase(_cfd_tape, s_idx, 10000.0, 10.0, 5.0, 10.0, "STATIC", None, 4, risk_pct)
                    if r1["breached"]: breaches["DLL" if "DAILY" in r1["breach_reason"] else "MLL"] += 1; continue
                    if not r1["passed"]: breaches["TIMEOUT"] += 1; continue
                    r2 = _run_ftmo_cfd_phase(_cfd_tape, r1["next_idx"], 10000.0, 5.0, 5.0, 10.0, "STATIC", None, 4, risk_pct)
                    if r2["breached"]: breaches["DLL" if "DAILY" in r2["breach_reason"] else "MLL"] += 1; continue
                    if not r2["passed"]: breaches["TIMEOUT"] += 1; continue
                    r3 = _run_ftmo_cfd_phase(_cfd_tape, r2["next_idx"], 10000.0, (FTMO_CFD_TARGET_NET_USD / 0.80) / 100.0, 5.0, 10.0, "STATIC", None, 0, risk_pct)
                    if r3["breached"]: breaches["DLL" if "DAILY" in r3["breach_reason"] else "MLL"] += 1; continue
                    if not r3["passed"]: breaches["TIMEOUT"] += 1; continue
                    d_tot = int((_cfd_tape.iloc[r3["next_idx"] - 1]["c_out_ts"] - _cfd_tape.iloc[s_idx]["c_in_ts"]).days) + 3
                    passed_days.append(max(d_tot, 14)); passed_trades.append(r1["trades_taken"] + r2["trades_taken"] + r3["trades_taken"])
                elif account_type == "INSTANT_5K":
                    r1 = _run_ftmo_cfd_phase(_cfd_tape, s_idx, 5000.0, (FTMO_CFD_TARGET_NET_USD / 0.90) / 50.0, 3.0, 10.0, "RT_CLOSED_TRAILING", 30.0, 0, risk_pct)
                    if r1["breached"]: breaches["DLL" if "DAILY" in r1["breach_reason"] else "MLL"] += 1; continue
                    if not r1["passed"]: breaches["TIMEOUT"] += 1; continue
                    d_tot = int((_cfd_tape.iloc[r1["next_idx"] - 1]["c_out_ts"] - _cfd_tape.iloc[s_idx]["c_in_ts"]).days)
                    passed_days.append(max(d_tot, 14)); passed_trades.append(r1["trades_taken"])
            med_d = np.median(passed_days) if passed_days else np.nan
            p25_d = np.percentile(passed_days, 25) if passed_days else np.nan
            p75_d = np.percentile(passed_days, 75) if passed_days else np.nan
            return {
                "Strategy": _primary_cfd_lbl, "Account": account_type, "Risk/Trade (%)": risk_pct,
                "Pass Rate (%)": round(len(passed_days) / max(len(starts), 1) * 100.0, 1),
                "Med Days to $1K": round(med_d, 0) if np.isfinite(med_d) else np.nan,
                "P25-P75 Days": f"{p25_d:.0f}-{p75_d:.0f}" if np.isfinite(med_d) else "-",
                "Med Trades": round(float(np.median(passed_trades)), 0) if passed_trades else np.nan,
                "DLL_Fail": breaches["DLL"], "MLL_Fail": breaches["MLL"],
            }

        _cfd_j_rows = []
        for _acct in ("1_STEP_10K", "2_STEP_10K", "INSTANT_5K"):
            for _rp in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
                _cfd_j_rows.append(_run_ftmo_cfd_journey(_acct, _rp))
        _cfd_j_df = pd.DataFrame(_cfd_j_rows)
        _cfd_j_df.to_csv(PROP_REPORT_DIR / "M5_FTMO_CFD_JOURNEY_TO_1K_SUMMARY.csv", index=False)
        print(f"\n=== PART D — FTMO CFD ROLLING 24-START JOURNEY TO ${FTMO_CFD_TARGET_NET_USD:,.0f} NET PAYOUT ({_primary_cfd_lbl}) ===")
        print(_cfd_j_df.drop(columns=["Strategy"]).to_string(index=False))
        print(f"[FTMO CFD SIMULATOR] Saved {len(_cfd_j_df)} scenarios to {PROP_REPORT_DIR / 'M5_FTMO_CFD_JOURNEY_TO_1K_SUMMARY.csv'}")
```

### Cell 7 Output

```text
[CELL 3 DYNAMIC DISCOVERY] Auto-discovered 23 FTMO CFD datasets from c:\GoldRegime_X\pipeline_verification_bundle\reports

=== PART A — OFFICIAL FTMO CFD OBJECTIVES (1-STEP / 2-STEP / INSTANT): 12M_C3B_DUAL_SESSION_HYBRID_GARCH_H1_HURST_CAP (FIXED_003_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_HURST_CAP, 148 trades) ===
            Plan    Size Spec  Trades Taken  Net PnL ($)  Ann. Sharpe  DD Used (%)  DLL Used (%)  Best Day (% PnL)                                            Status
  FTMO_1STEP_10K RISK_0.50PCT           137      1024.16         2.45         19.7          26.7              10.4                         PASSED_1STEP (2026-11-12)
  FTMO_1STEP_10K RISK_0.75PCT            95      1020.67         2.25         26.6          40.0              17.5                         PASSED_1STEP (2026-08-04)
  FTMO_1STEP_10K RISK_1.00PCT            69      1012.08         2.23         37.8          53.4              23.4                         PASSED_1STEP (2026-06-10)
 FTMO_1STEP_100K RISK_0.50PCT           115     10324.22         2.66         19.9          28.5              12.9                         PASSED_1STEP (2026-09-03)
 FTMO_1STEP_100K RISK_0.75PCT            86     10349.59         2.25         30.3          42.6              19.5                         PASSED_1STEP (2026-07-22)
 FTMO_1STEP_100K RISK_1.00PCT            69     11097.54         2.26         40.1          56.9              24.8                         PASSED_1STEP (2026-06-10)
  FTMO_2STEP_10K RISK_0.50PCT           148      1081.50         2.37         10.7          16.0             128.3       PASSED_P1_ONLY (P1:2026-11-12 | P2_PnL:$57)
  FTMO_2STEP_10K RISK_0.75PCT           121      1525.57         2.73         16.9          24.0              31.4 PASSED_2STEP_FULL (P1:2026-08-04 | P2:2026-09-14)
  FTMO_2STEP_10K RISK_1.00PCT            96      1523.81         2.42         25.3          32.0              43.6 PASSED_2STEP_FULL (P1:2026-06-10 | P2:2026-08-05)
 FTMO_2STEP_100K RISK_0.50PCT           148     13230.43         2.48         16.1          17.1              43.2    PASSED_P1_ONLY (P1:2026-09-03 | P2_PnL:$2,906)
 FTMO_2STEP_100K RISK_0.75PCT           115     15589.97         2.66         20.3          25.5              27.5 PASSED_2STEP_FULL (P1:2026-07-22 | P2:2026-09-03)
 FTMO_2STEP_100K RISK_1.00PCT            96     16584.01         2.44         27.1          34.2              44.8 PASSED_2STEP_FULL (P1:2026-06-10 | P2:2026-08-05)
 FTMO_INSTANT_5K RISK_0.50PCT           148       608.23         2.64         18.2          26.7              14.6          PAYOUT_ELIGIBLE_INSTANT (Est. $547 @90%)
 FTMO_INSTANT_5K RISK_0.75PCT           148       801.79         2.34         31.7          40.0              11.1          PAYOUT_ELIGIBLE_INSTANT (Est. $722 @90%)
 FTMO_INSTANT_5K RISK_1.00PCT           148      1081.50         2.37         43.3          53.4               9.9          PAYOUT_ELIGIBLE_INSTANT (Est. $973 @90%)
FTMO_INSTANT_10K RISK_0.50PCT           148      1081.50         2.37         21.7          26.7               9.9          PAYOUT_ELIGIBLE_INSTANT (Est. $973 @90%)
FTMO_INSTANT_10K RISK_0.75PCT           148      1794.92         2.45         32.3          40.0               9.9        PAYOUT_ELIGIBLE_INSTANT (Est. $1,615 @90%)
FTMO_INSTANT_10K RISK_1.00PCT           148      2480.81         2.49         44.9          53.4               9.5        PAYOUT_ELIGIBLE_INSTANT (Est. $2,233 @90%)

=== PART A — OFFICIAL FTMO CFD OBJECTIVES (1-STEP / 2-STEP / INSTANT): 12M_C3B_DUAL_SESSION_HYBRID_HURST_GK_CAP (FIXED_003_DUAL_HYBRID_H1_TREND_TSL150__HURST_GK_CAP, 150 trades) ===
            Plan    Size Spec  Trades Taken  Net PnL ($)  Ann. Sharpe  DD Used (%)  DLL Used (%)  Best Day (% PnL)                                            Status
  FTMO_1STEP_10K RISK_0.50PCT           139      1004.19         2.40         19.7          26.7              10.6                         PASSED_1STEP (2026-11-12)
  FTMO_1STEP_10K RISK_0.75PCT            98      1057.29         2.29         26.6          40.0              16.8                         PASSED_1STEP (2026-08-05)
  FTMO_1STEP_10K RISK_1.00PCT            82      1007.66         1.88         37.8          53.4              23.5                         PASSED_1STEP (2026-07-08)
 FTMO_1STEP_100K RISK_0.50PCT           118     10322.29         2.64         19.9          28.5              12.9                         PASSED_1STEP (2026-09-03)
 FTMO_1STEP_100K RISK_0.75PCT            94     10140.23         2.01         30.3          42.6              19.9                         PASSED_1STEP (2026-08-03)
 FTMO_1STEP_100K RISK_1.00PCT            71     10397.76         2.09         40.1          56.9              26.5                         PASSED_1STEP (2026-06-10)
  FTMO_2STEP_10K RISK_0.50PCT           150      1061.53         2.31          9.5          16.0             128.3       PASSED_P1_ONLY (P1:2026-11-12 | P2_PnL:$57)
  FTMO_2STEP_10K RISK_0.75PCT           139      1662.09         2.46         18.5          24.0              27.4 PASSED_2STEP_FULL (P1:2026-08-05 | P2:2026-11-12)
  FTMO_2STEP_10K RISK_1.00PCT           110      1508.41         2.22         22.2          32.0              35.2 PASSED_2STEP_FULL (P1:2026-07-08 | P2:2026-08-24)
 FTMO_2STEP_100K RISK_0.50PCT           150     12895.02         2.40         19.5          17.1              48.8    PASSED_P1_ONLY (P1:2026-09-03 | P2_PnL:$2,573)
 FTMO_2STEP_100K RISK_0.75PCT           118     15571.10         2.63         18.1          25.5              34.4 PASSED_2STEP_FULL (P1:2026-08-03 | P2:2026-09-03)
 FTMO_2STEP_100K RISK_1.00PCT            98     15884.23         2.32         27.1          34.2              44.8 PASSED_2STEP_FULL (P1:2026-06-10 | P2:2026-08-05)
 FTMO_INSTANT_5K RISK_0.50PCT           150       582.27         2.50         18.2          26.7              15.3          PAYOUT_ELIGIBLE_INSTANT (Est. $524 @90%)
 FTMO_INSTANT_5K RISK_0.75PCT           150       778.83         2.26         31.7          40.0              11.4          PAYOUT_ELIGIBLE_INSTANT (Est. $701 @90%)
 FTMO_INSTANT_5K RISK_1.00PCT           150      1061.53         2.31         43.3          53.4              10.1          PAYOUT_ELIGIBLE_INSTANT (Est. $955 @90%)
FTMO_INSTANT_10K RISK_0.50PCT           150      1061.53         2.31         21.7          26.7              10.1          PAYOUT_ELIGIBLE_INSTANT (Est. $955 @90%)
FTMO_INSTANT_10K RISK_0.75PCT           150      1751.99         2.38         32.3          40.0              10.2        PAYOUT_ELIGIBLE_INSTANT (Est. $1,577 @90%)
FTMO_INSTANT_10K RISK_1.00PCT           150      2411.93         2.40         44.9          53.4               9.8        PAYOUT_ELIGIBLE_INSTANT (Est. $2,171 @90%)

=== PART A — OFFICIAL FTMO CFD OBJECTIVES (1-STEP / 2-STEP / INSTANT): 12M_C3B_DUAL_SESSION_HYBRID_GARCH_H1_BROADCAST (FIXED_003_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_BROADCAST, 158 trades) ===
            Plan    Size Spec  Trades Taken  Net PnL ($)  Ann. Sharpe  DD Used (%)  DLL Used (%)  Best Day (% PnL)                                            Status
  FTMO_1STEP_10K RISK_0.50PCT           149      1021.78         2.34         25.6          42.9              10.6                         PASSED_1STEP (2026-11-18)
  FTMO_1STEP_10K RISK_0.75PCT           103      1026.52         2.18         41.2          72.6              17.4                         PASSED_1STEP (2026-08-05)
  FTMO_1STEP_10K RISK_1.00PCT            87      1007.08         1.85         55.9          89.2              23.5                         PASSED_1STEP (2026-07-08)
 FTMO_1STEP_100K RISK_0.50PCT           129     10069.39         2.41         29.7          49.0              13.2                         PASSED_1STEP (2026-09-14)
 FTMO_1STEP_100K RISK_0.75PCT            99     10039.76         1.97         45.1          74.3              20.1                         PASSED_1STEP (2026-08-03)
 FTMO_1STEP_100K RISK_1.00PCT            75     10402.78         2.05         60.0          99.4              26.5                         PASSED_1STEP (2026-06-10)
  FTMO_2STEP_10K RISK_0.50PCT           158       999.58         2.13         19.3          25.7              10.6      PASSED_P1_ONLY (P1:2026-11-18 | P2_PnL:$-22)
  FTMO_2STEP_10K RISK_0.75PCT           147      1528.69         2.23         31.5          43.6              33.0 PASSED_2STEP_FULL (P1:2026-08-05 | P2:2026-11-12)
  FTMO_2STEP_10K RISK_1.00PCT           115      1507.83         2.20         43.1          53.5              35.2 PASSED_2STEP_FULL (P1:2026-07-08 | P2:2026-08-24)
 FTMO_2STEP_100K RISK_0.50PCT           158     12147.85         2.22         26.0          29.4              60.4    PASSED_P1_ONLY (P1:2026-09-14 | P2_PnL:$2,078)
 FTMO_2STEP_100K RISK_0.75PCT           128     15084.49         2.39         35.1          44.6              33.7 PASSED_2STEP_FULL (P1:2026-08-03 | P2:2026-09-14)
 FTMO_2STEP_100K RISK_1.00PCT           103     15747.37         2.27         46.6          59.6              43.3 PASSED_2STEP_FULL (P1:2026-06-10 | P2:2026-08-05)
 FTMO_INSTANT_5K RISK_0.50PCT           158       564.33         2.40         22.7          33.2              15.8          PAYOUT_ELIGIBLE_INSTANT (Est. $508 @90%)
 FTMO_INSTANT_5K RISK_0.75PCT           158       744.71         2.13         35.4          59.5              12.0          PAYOUT_ELIGIBLE_INSTANT (Est. $670 @90%)
 FTMO_INSTANT_5K RISK_1.00PCT           158       999.58         2.13         51.3          85.8              10.6          PAYOUT_ELIGIBLE_INSTANT (Est. $900 @90%)
FTMO_INSTANT_10K RISK_0.50PCT           158       999.58         2.13         25.6          42.9              10.6          PAYOUT_ELIGIBLE_INSTANT (Est. $900 @90%)
FTMO_INSTANT_10K RISK_0.75PCT           158      1635.23         2.18         41.2          72.6              10.9        PAYOUT_ELIGIBLE_INSTANT (Est. $1,472 @90%)
FTMO_INSTANT_10K RISK_1.00PCT           158      2290.02         2.24         55.9          89.2              10.3        PAYOUT_ELIGIBLE_INSTANT (Est. $2,061 @90%)

=== PART A — OFFICIAL FTMO CFD OBJECTIVES (1-STEP / 2-STEP / INSTANT): 12M_C3B_DUAL_SESSION_HYBRID_ATR_CAP_ONLY (FIXED_003_DUAL_HYBRID_H1_TREND_TSL150__ATR_CAP_ONLY, 160 trades) ===
            Plan    Size Spec  Trades Taken  Net PnL ($)  Ann. Sharpe  DD Used (%)  DLL Used (%)  Best Day (% PnL)                                            Status
  FTMO_1STEP_10K RISK_0.50PCT           151      1001.81         2.29         25.6          42.9              10.8                         PASSED_1STEP (2026-11-18)
  FTMO_1STEP_10K RISK_0.75PCT           117      1018.55         2.02         41.2          72.6              17.5                         PASSED_1STEP (2026-08-24)
  FTMO_1STEP_10K RISK_1.00PCT            92      1067.17         1.84         55.9          89.2              22.2                         PASSED_1STEP (2026-07-16)
 FTMO_1STEP_100K RISK_0.50PCT           149     10938.57         2.17         29.7          49.0              12.2                         PASSED_1STEP (2026-11-12)
 FTMO_1STEP_100K RISK_0.75PCT           104     10283.60         1.98         45.1          74.3              19.6                         PASSED_1STEP (2026-08-04)
 FTMO_1STEP_100K RISK_1.00PCT            89     10352.17         1.73         60.0          99.4              26.6                         PASSED_1STEP (2026-07-08)
  FTMO_2STEP_10K RISK_0.50PCT           160       979.62         2.08         18.1          25.7              10.8      PASSED_P1_ONLY (P1:2026-11-18 | P2_PnL:$-22)
  FTMO_2STEP_10K RISK_0.75PCT           150      1571.58         2.24         29.4          43.6              30.0 PASSED_2STEP_FULL (P1:2026-08-24 | P2:2026-11-18)
  FTMO_2STEP_10K RISK_1.00PCT           119      1572.25         2.25         40.4          53.5              35.5 PASSED_2STEP_FULL (P1:2026-07-16 | P2:2026-08-27)
 FTMO_2STEP_100K RISK_0.50PCT           160     11812.43         2.15         21.6          29.4             105.3      PASSED_P1_ONLY (P1:2026-11-12 | P2_PnL:$874)
 FTMO_2STEP_100K RISK_0.75PCT           149     16475.73         2.17         33.0          44.6              30.6 PASSED_2STEP_FULL (P1:2026-08-04 | P2:2026-11-12)
 FTMO_2STEP_100K RISK_1.00PCT           117     15476.32         2.07         43.7          59.6              36.0 PASSED_2STEP_FULL (P1:2026-07-08 | P2:2026-08-24)
 FTMO_INSTANT_5K RISK_0.50PCT           160       538.37         2.27         22.7          33.2              16.5          PAYOUT_ELIGIBLE_INSTANT (Est. $485 @90%)
 FTMO_INSTANT_5K RISK_0.75PCT           160       721.75         2.05         35.4          59.5              12.3          PAYOUT_ELIGIBLE_INSTANT (Est. $650 @90%)
 FTMO_INSTANT_5K RISK_1.00PCT           160       979.62         2.08         51.3          85.8              10.9          PAYOUT_ELIGIBLE_INSTANT (Est. $882 @90%)
FTMO_INSTANT_10K RISK_0.50PCT           160       979.62         2.08         25.6          42.9              10.9          PAYOUT_ELIGIBLE_INSTANT (Est. $882 @90%)
FTMO_INSTANT_10K RISK_0.75PCT           160      1592.31         2.11         41.2          72.6              11.2        PAYOUT_ELIGIBLE_INSTANT (Est. $1,433 @90%)
FTMO_INSTANT_10K RISK_1.00PCT           160      2221.14         2.16         55.9          89.2              10.6        PAYOUT_ELIGIBLE_INSTANT (Est. $1,999 @90%)

=== PART A — OFFICIAL FTMO CFD OBJECTIVES (1-STEP / 2-STEP / INSTANT): 12M_C3B_DUAL_SESSION_HYBRID_BASE (FIXED_003_DUAL_HYBRID_H1_TREND_TSL150__BASELINE, 164 trades) ===
            Plan    Size Spec  Trades Taken  Net PnL ($)  Ann. Sharpe  DD Used (%)  DLL Used (%)  Best Day (% PnL)                                            Status
  FTMO_1STEP_10K RISK_0.50PCT           155      1015.25         2.29         25.6          42.9              10.7                         PASSED_1STEP (2026-11-18)
  FTMO_1STEP_10K RISK_0.75PCT           121      1031.99         2.03         41.2          72.6              17.3                         PASSED_1STEP (2026-08-24)
  FTMO_1STEP_10K RISK_1.00PCT            96      1037.58         1.77         55.9          89.2              22.8                         PASSED_1STEP (2026-07-16)
 FTMO_1STEP_100K RISK_0.50PCT           152     10025.49         2.01         29.7          49.0              13.3                         PASSED_1STEP (2026-11-10)
 FTMO_1STEP_100K RISK_0.75PCT           108     10385.88         1.97         45.1          74.3              19.4                         PASSED_1STEP (2026-08-04)
 FTMO_1STEP_100K RISK_1.00PCT            93     10473.12         1.73         60.0          99.4              26.3                         PASSED_1STEP (2026-07-08)
  FTMO_2STEP_10K RISK_0.50PCT           164       993.06         2.09         18.1          25.7              10.7      PASSED_P1_ONLY (P1:2026-11-18 | P2_PnL:$-22)
  FTMO_2STEP_10K RISK_0.75PCT           154      1585.02         2.25         29.4          43.6              30.0 PASSED_2STEP_FULL (P1:2026-08-24 | P2:2026-11-18)
  FTMO_2STEP_10K RISK_1.00PCT           123      1542.66         2.18         40.4          53.5              35.5 PASSED_2STEP_FULL (P1:2026-07-16 | P2:2026-08-27)
 FTMO_2STEP_100K RISK_0.50PCT           164     11858.07         2.14         21.6          29.4              52.3    PASSED_P1_ONLY (P1:2026-11-10 | P2_PnL:$1,833)
 FTMO_2STEP_100K RISK_0.75PCT           153     16578.01         2.16         33.0          44.6              30.6 PASSED_2STEP_FULL (P1:2026-08-04 | P2:2026-11-12)
 FTMO_2STEP_100K RISK_1.00PCT           121     15597.27         2.06         43.7          59.6              36.0 PASSED_2STEP_FULL (P1:2026-07-08 | P2:2026-08-24)
 FTMO_INSTANT_5K RISK_0.50PCT           164       551.81         2.22         27.2          39.5              16.1          PAYOUT_ELIGIBLE_INSTANT (Est. $497 @90%)
 FTMO_INSTANT_5K RISK_0.75PCT           164       735.19         2.05         39.4          59.5              12.1          PAYOUT_ELIGIBLE_INSTANT (Est. $662 @90%)
 FTMO_INSTANT_5K RISK_1.00PCT           164       993.06         2.09         51.3          85.8              10.7          PAYOUT_ELIGIBLE_INSTANT (Est. $894 @90%)
FTMO_INSTANT_10K RISK_0.50PCT           164       993.06         2.09         25.6          42.9              10.7          PAYOUT_ELIGIBLE_INSTANT (Est. $894 @90%)
FTMO_INSTANT_10K RISK_0.75PCT           164      1605.74         2.12         41.2          72.6              11.1        PAYOUT_ELIGIBLE_INSTANT (Est. $1,445 @90%)
FTMO_INSTANT_10K RISK_1.00PCT           164      2191.55         2.12         55.9          89.2              10.8        PAYOUT_ELIGIBLE_INSTANT (Est. $1,972 @90%)

=== PART A — OFFICIAL FTMO CFD OBJECTIVES (1-STEP / 2-STEP / INSTANT): 12M_C3B_LONDON_NY_GARCH_H1_HURST_CAP (FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150__GARCH_H1_HURST_CAP, 242 trades) ===
            Plan    Size Spec  Trades Taken  Net PnL ($)  Ann. Sharpe  DD Used (%)  DLL Used (%)  Best Day (% PnL)                                                              Status
  FTMO_1STEP_10K RISK_0.50PCT           181      1008.23         2.59         26.5          33.9              10.7                                           PASSED_1STEP (2026-09-03)
  FTMO_1STEP_10K RISK_0.75PCT           141      1049.01         2.07         43.2          52.8              15.9                                           PASSED_1STEP (2026-07-24)
  FTMO_1STEP_10K RISK_1.00PCT           114      1001.81         1.68         53.9          69.0              21.6                                           PASSED_1STEP (2026-06-29)
 FTMO_1STEP_100K RISK_0.50PCT           154     10017.66         2.52         28.7          36.9              12.7                                           PASSED_1STEP (2026-08-05)
 FTMO_1STEP_100K RISK_0.75PCT           131     10383.35         1.96         43.4          56.1              18.9                                           PASSED_1STEP (2026-07-16)
 FTMO_1STEP_100K RISK_1.00PCT           114     10907.16         1.70         57.4          75.2              24.3                                           PASSED_1STEP (2026-06-29)
  FTMO_2STEP_10K RISK_0.50PCT           242      1003.33         1.86         42.0          20.4              10.7                         PASSED_P1_ONLY (P1:2026-09-03 | P2_PnL:$-5)
  FTMO_2STEP_10K RISK_0.75PCT           176      1616.35         2.63         25.5          31.7              29.3                   PASSED_2STEP_FULL (P1:2026-07-24 | P2:2026-08-31)
  FTMO_2STEP_10K RISK_1.00PCT           146      1546.42         2.16         37.8          41.4              40.0                   PASSED_2STEP_FULL (P1:2026-06-29 | P2:2026-07-29)
 FTMO_2STEP_100K RISK_0.50PCT           242     12504.87         2.00         25.9          22.2              45.4                      PASSED_P1_ONLY (P1:2026-08-05 | P2_PnL:$2,487)
 FTMO_2STEP_100K RISK_0.75PCT           169     15786.43         2.45         30.8          33.7              31.7                   PASSED_2STEP_FULL (P1:2026-07-16 | P2:2026-08-24)
 FTMO_2STEP_100K RISK_1.00PCT           146     16630.37         2.17         40.9          45.1              40.5                   PASSED_2STEP_FULL (P1:2026-06-29 | P2:2026-07-29)
 FTMO_INSTANT_5K RISK_0.50PCT           242       589.55         2.28         41.4          33.9              18.3                            PAYOUT_ELIGIBLE_INSTANT (Est. $531 @90%)
 FTMO_INSTANT_5K RISK_0.75PCT           242       716.69         1.78         73.0          52.8              15.0                            PAYOUT_ELIGIBLE_INSTANT (Est. $645 @90%)
 FTMO_INSTANT_5K RISK_1.00PCT           242      1003.33         1.86         95.7          67.9              10.7                            PAYOUT_ELIGIBLE_INSTANT (Est. $903 @90%)
FTMO_INSTANT_10K RISK_0.50PCT           242      1003.33         1.86         47.9          33.9              10.7                            PAYOUT_ELIGIBLE_INSTANT (Est. $903 @90%)
... [863 middle output lines omitted; full data in reports_part_*.md] ...
FTMO_CFD 5Y_C3B_DUAL_SESSION_HYBRID_GARCH_H1_HURST_CAP FIXED_003_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150__GARCH_H1_HURST_CAP            720 FTMO_2STEP_100K RISK_1.00PCT           454     16703.45         0.48         91.1              999.98 PASSED_2STEP_FULL (P1:2023-12-14 | P2:2025-10-22)
FTMO_CFD          12M_C3B_LONDON_NY_GARCH_H1_HURST_CAP            FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150__GARCH_H1_HURST_CAP            242 FTMO_2STEP_100K RISK_1.00PCT           146     16630.37         2.17         40.9              999.84 PASSED_2STEP_FULL (P1:2026-06-29 | P2:2026-07-29)
FTMO_CFD                        12M_C3B_LONDON_NY_BASE                      FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150__BASELINE            261 FTMO_2STEP_100K RISK_1.00PCT           157     16087.37         2.06         67.3              999.84 PASSED_2STEP_FULL (P1:2026-05-06 | P2:2026-07-24)
FTMO_CFD                                    12M_C2_REF                    HOLDOUT_12M_FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150            261 FTMO_2STEP_100K RISK_1.00PCT           157     16087.37         2.06         67.3              999.84 PASSED_2STEP_FULL (P1:2026-05-06 | P2:2026-07-24)
FTMO_CFD                12M_C3B_LONDON_NY_HURST_GK_CAP                  FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150__HURST_GK_CAP            245 FTMO_2STEP_100K RISK_1.00PCT           149     16031.77         2.05         40.5              999.84 PASSED_2STEP_FULL (P1:2026-06-29 | P2:2026-07-29)
FTMO_CFD                12M_C3B_LONDON_NY_HURST_GK_CAP                         FIXED_001_SL2.0_TP2.5_LDN_NY__HURST_GK_CAP            245 FTMO_2STEP_100K RISK_1.00PCT           149     16028.55         2.04         40.5              999.84 PASSED_2STEP_FULL (P1:2026-07-01 | P2:2026-07-29)
FTMO_CFD          12M_C3B_LONDON_NY_GARCH_H1_HURST_CAP            FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150__GARCH_H1_HURST_CAP            242 FTMO_2STEP_100K RISK_0.75PCT           169     15786.43         2.45         30.8              749.89 PASSED_2STEP_FULL (P1:2026-07-16 | P2:2026-08-24)
FTMO_CFD          12M_C3B_LONDON_NY_GARCH_H1_HURST_CAP                   FIXED_001_SL2.0_TP2.5_LDN_NY__GARCH_H1_HURST_CAP            242 FTMO_2STEP_100K RISK_1.00PCT           141     15724.02         2.10         40.9              999.84 PASSED_2STEP_FULL (P1:2026-06-29 | P2:2026-07-24)
FTMO_CFD           5Y_C3B_LONDON_NY_GARCH_H1_HURST_CAP            FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150__GARCH_H1_HURST_CAP            736 FTMO_2STEP_100K RISK_0.75PCT           619     15721.09         0.51         77.7              749.99 PASSED_2STEP_FULL (P1:2024-01-03 | P2:2026-07-09)
FTMO_CFD          12M_C3B_LONDON_NY_GARCH_H1_HURST_CAP                   FIXED_001_SL2.0_TP2.5_LDN_NY__GARCH_H1_HURST_CAP            242 FTMO_2STEP_100K RISK_0.75PCT           169     15710.93         2.43         30.8              749.89 PASSED_2STEP_FULL (P1:2026-07-16 | P2:2026-08-24)
FTMO_CFD                                    12M_C2_REF                     HOLDOUT_12M_FIXED_003_DUAL_HYBRID_40_25_TSL150            261 FTMO_2STEP_100K RISK_0.75PCT           169     15679.89         2.39         38.8              749.89 PASSED_2STEP_FULL (P1:2026-07-01 | P2:2026-08-04)
FTMO_CFD                12M_C3B_LONDON_NY_HURST_GK_CAP                  FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150__HURST_GK_CAP            245 FTMO_2STEP_100K RISK_0.75PCT           173     15664.49         2.39         30.5              749.89 PASSED_2STEP_FULL (P1:2026-07-23 | P2:2026-08-24)
FTMO_CFD 5Y_C3B_DUAL_SESSION_HYBRID_GARCH_H1_HURST_CAP FIXED_003_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150__GARCH_H1_HURST_CAP            720 FTMO_2STEP_100K RISK_0.50PCT           654     15638.16         0.66         13.5              499.98 PASSED_2STEP_FULL (P1:2026-06-30 | P2:2026-08-31)
FTMO_CFD                                    12M_C2_REF                     HOLDOUT_12M_FIXED_003_DUAL_HYBRID_40_25_TSL150            261 FTMO_2STEP_100K RISK_1.00PCT           141     15444.94         2.03         60.7              999.84 PASSED_2STEP_FULL (P1:2026-05-05 | P2:2026-07-09)
FTMO_CFD                        12M_C3B_LONDON_NY_BASE                      FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150__BASELINE            261 FTMO_2STEP_100K RISK_0.75PCT           170     15390.61         2.46         43.5              749.89 PASSED_2STEP_FULL (P1:2026-07-09 | P2:2026-08-05)
FTMO_CFD                                    12M_C2_REF                    HOLDOUT_12M_FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150            261 FTMO_2STEP_100K RISK_0.75PCT           170     15390.61         2.46         43.5              749.89 PASSED_2STEP_FULL (P1:2026-07-09 | P2:2026-08-05)
FTMO_CFD           5Y_C3B_LONDON_NY_GARCH_H1_HURST_CAP            FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150__GARCH_H1_HURST_CAP            736 FTMO_2STEP_100K RISK_0.50PCT           670     15373.21         0.71         10.7              499.98 PASSED_2STEP_FULL (P1:2026-07-09 | P2:2026-08-31)
FTMO_CFD                12M_C3B_LONDON_NY_HURST_GK_CAP                         FIXED_001_SL2.0_TP2.5_LDN_NY__HURST_GK_CAP            245 FTMO_2STEP_100K RISK_0.75PCT           172     15286.30         2.33         30.5              749.89 PASSED_2STEP_FULL (P1:2026-07-16 | P2:2026-08-24)
FTMO_CFD                 5Y_C3B_LONDON_NY_HURST_GK_CAP                  FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150__HURST_GK_CAP            721 FTMO_2STEP_100K RISK_0.50PCT           632     15250.62         0.73         60.1              499.98 PASSED_2STEP_FULL (P1:2024-11-01 | P2:2026-08-04)
FTMO_CFD                 5Y_C3B_LONDON_NY_HURST_GK_CAP                  FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150__HURST_GK_CAP            721 FTMO_2STEP_100K RISK_0.75PCT           324     15199.15         0.87         46.8              749.99 PASSED_2STEP_FULL (P1:2022-06-13 | P2:2024-11-01)
FTMO_CFD                 5Y_C3B_LONDON_NY_HURST_GK_CAP                  FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150__HURST_GK_CAP            721 FTMO_2STEP_100K RISK_1.00PCT           177     15176.20         1.22         29.0              999.69 PASSED_2STEP_FULL (P1:2022-05-02 | P2:2023-07-19)
FTMO_CFD           5Y_C3B_LONDON_NY_GARCH_H1_HURST_CAP            FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150__GARCH_H1_HURST_CAP            736 FTMO_2STEP_100K RISK_1.00PCT           230     15149.21         0.88         55.9              999.69 PASSED_2STEP_FULL (P1:2022-06-03 | P2:2024-03-28)
FTMO_CFD                                    12M_C2_REF                     HOLDOUT_12M_FIXED_003_DUAL_HYBRID_40_25_TSL150            261 FTMO_2STEP_100K RISK_0.50PCT           261     14443.54         2.09         25.5              499.92    PASSED_P1_ONLY (P1:2026-08-04 | P2_PnL:$4,021)
FTMO_CFD          12M_C3B_LONDON_NY_GARCH_H1_HURST_CAP                   FIXED_001_SL2.0_TP2.5_LDN_NY__GARCH_H1_HURST_CAP            242 FTMO_2STEP_100K RISK_0.50PCT           242     12542.80         2.00         26.8              499.92    PASSED_P1_ONLY (P1:2026-08-05 | P2_PnL:$2,465)
FTMO_CFD          12M_C3B_LONDON_NY_GARCH_H1_HURST_CAP            FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150__GARCH_H1_HURST_CAP            242 FTMO_2STEP_100K RISK_0.50PCT           242     12504.87         2.00         25.9              499.92    PASSED_P1_ONLY (P1:2026-08-05 | P2_PnL:$2,487)
FTMO_CFD                12M_C3B_LONDON_NY_HURST_GK_CAP                         FIXED_001_SL2.0_TP2.5_LDN_NY__HURST_GK_CAP            245 FTMO_2STEP_100K RISK_0.50PCT           245     12257.97         1.93         30.6              499.92    PASSED_P1_ONLY (P1:2026-08-24 | P2_PnL:$2,087)
FTMO_CFD                12M_C3B_LONDON_NY_HURST_GK_CAP                  FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150__HURST_GK_CAP            245 FTMO_2STEP_100K RISK_0.50PCT           245     12220.04         1.94         30.6              499.92    PASSED_P1_ONLY (P1:2026-08-24 | P2_PnL:$2,018)
FTMO_CFD                        12M_C3B_LONDON_NY_BASE                      FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150__BASELINE            261 FTMO_2STEP_100K RISK_0.50PCT           261     11881.70         1.84         34.2              499.92    PASSED_P1_ONLY (P1:2026-08-05 | P2_PnL:$1,650)
FTMO_CFD                                    12M_C2_REF                    HOLDOUT_12M_FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150            261 FTMO_2STEP_100K RISK_0.50PCT           261     11881.70         1.84         34.2              499.92    PASSED_P1_ONLY (P1:2026-08-05 | P2_PnL:$1,650)
FTMO_CFD                12M_C3B_LONDON_NY_HURST_GK_CAP                         FIXED_001_SL2.0_TP2.5_LDN_NY__HURST_GK_CAP            245 FTMO_1STEP_100K RISK_1.00PCT           120     10953.45         1.65         58.6              999.84                         PASSED_1STEP (2026-07-01)

[EXCLUSIVE 200+ SUMMARY] Total scenarios tested: 330 | Survived/Passed: 227 | Breached: 103
[EXCLUSIVE 200+ SUMMARY] Saved to c:\GoldRegime_X\pipeline_verification_bundle\reports\M5_PROP_200PLUS_TRADES_EXCLUSIVE_SUMMARY.csv

=== PART D — FTMO CFD ROLLING 24-START JOURNEY TO $1,000 NET PAYOUT (FIXED_003_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M__GARCH_H1_HURST_CAP) ===
   Account  Risk/Trade (%)  Pass Rate (%)  Med Days to $1K P25-P75 Days  Med Trades  DLL_Fail  MLL_Fail
1_STEP_10K            0.50            0.0              NaN            -         NaN         0         0
1_STEP_10K            0.75           45.8            508.0      458-518       330.0         0         0
1_STEP_10K            1.00           83.3            394.0      384-428       250.0         0         0
1_STEP_10K            1.25           20.8            283.0      247-287       165.0         0        19
1_STEP_10K            1.50            8.3            130.0      113-148        78.0         8        14
1_STEP_10K            2.00           12.5             70.0        69-76        63.0        12         9
2_STEP_10K            0.50            0.0              NaN            -         NaN         0         0
2_STEP_10K            0.75            0.0              NaN            -         NaN         0         0
2_STEP_10K            1.00           50.0            502.0      449-518       320.0         0         0
2_STEP_10K            1.25           45.8            411.0      400-466       262.0         0         6
2_STEP_10K            1.50           54.2            352.0      297-372       213.0         0        11
2_STEP_10K            2.00           37.5            242.0      167-295       149.0         0        15
INSTANT_5K            0.50            0.0              NaN            -         NaN         0         0
INSTANT_5K            0.75           12.5            595.0      570-609       379.0         0         0
INSTANT_5K            1.00           58.3            456.0      418-480       292.0         0         0
INSTANT_5K            1.25           20.8            285.0      252-297       177.0         0        19
INSTANT_5K            1.50            4.2             94.0        94-94        81.0         9        14
INSTANT_5K            2.00           12.5             68.0        67-74        63.0        13         8
[FTMO CFD SIMULATOR] Saved 18 scenarios to c:\GoldRegime_X\pipeline_verification_bundle\reports\M5_FTMO_CFD_JOURNEY_TO_1K_SUMMARY.csv
```

---
