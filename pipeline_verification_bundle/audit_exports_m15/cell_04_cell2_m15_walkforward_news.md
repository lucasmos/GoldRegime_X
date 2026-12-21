# Cell 04 — cell2_m15_walkforward_news [Code | exec=2]

```python
# ==============================================================================
# CELL 2: M15 ROLLING WALK-FORWARD, NEWS POLICY ABLATIONS & 12M FROZEN HOLDOUT — v5 (FIXED SECTION 6B)
#         Full Parity with Strategy_Tester2.ipynb (nb_part_04.md):
#           A. 3-Fold Rolling Walk-Forward (18m train, 3x3 Plateau Scoring)
#              - Train-Only Parameter Selection table & CSV
#              - Untouched Test-Fold Policy Results (12 policies) & Combined OOS Summary
#              - 2x2 Walk-Forward ATR Grid Retrospective Leaderboard & Heatmap
#           B. Event-Calendar News Policies on Walk-Forward Test Folds
#           C. Full 5-Year Event-Calendar News Policy Audit (Summary + Trade Log)
#           D. Untouched 12M Chronological Holdout + Directional & Worst-Trade Risk Breakdown
#           E. High-Frequency (>= 120 Trades/Yr) ML-Readiness Audit & Export
#           F. All 3 Plots (2x2 WF Grid Heatmap, 12M Holdout Equity, 3-Fold OOS Policy Curves)
# ==============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

assert "bt" in globals() and "_run_m15_backtest" in globals(), "Run Cell 1 first."

REPORT_DIR = Path(globals().get("REPORT_DIR", "reports"))
REPORT_DIR.mkdir(parents=True, exist_ok=True)
HIGH_FREQ_MIN_HOLDOUT_TRADES = int(globals().get("HIGH_FREQ_MIN_HOLDOUT_TRADES", 120))

# ---------------------------------------------------------------------------
# 1. LOAD HIGH-IMPACT USD ECONOMIC CALENDAR (UTC)
# ---------------------------------------------------------------------------
_cal_candidates = [
    REPORT_DIR / "M5_SCHEDULED_EVENT_CALENDAR_UTC.csv",
    Path(r"C:\GoldRegime_X\reports\M5_SCHEDULED_EVENT_CALENDAR_UTC.csv"),
    Path("US_High_Impact_Calendar.csv"),
    Path(r"C:\GoldRegime_X\US_High_Impact_Calendar.csv"),
    Path("data/raw/US_High_Impact_Calendar.csv"),
]
_cal_src = next((p for p in _cal_candidates if p.exists()), None)

if _cal_src is not None:
    _craw = pd.read_csv(_cal_src, low_memory=False)
    _tcol = next((c for c in _craw.columns if c.lower() in ("event_utc", "dt_utc", "time_utc", "dt", "datetime", "time", "date")), _craw.columns[0])
    if "utc" in _tcol.lower() or "M5_SCHEDULED_EVENT_CALENDAR_UTC" in _cal_src.name:
        _ev_utc = pd.to_datetime(_craw[_tcol], utc=True, errors="coerce")
        _offset_note = "pre-converted UTC"
    else:
        _naive = pd.to_datetime(_craw[_tcol], errors="coerce")
        _ev_utc = (_naive - pd.Timedelta(hours=2)).dt.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT")
        _offset_note = "MT5 server UTC+2 -> UTC"

    _imp_col = next((c for c in _craw.columns if "imp" in c.lower()), None)
    _ccy_col = next((c for c in _craw.columns if c.lower() in ("currency", "country", "ccy")), None)
    _mask_ev = _ev_utc.notna()
    if _imp_col is not None:
        _hi = _craw[_imp_col].astype(str).str.upper().str.contains("HIGH|3")
        if _hi.any(): _mask_ev &= _hi
    if _ccy_col is not None:
        _us = _craw[_ccy_col].astype(str).str.upper().str.contains("USD|US")
        if _us.any(): _mask_ev &= _us

    _ev_utc = _ev_utc[_mask_ev].dropna().sort_values().drop_duplicates().reset_index(drop=True)
    EVENT_CALENDAR = pd.DataFrame({
        "event_utc": _ev_utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "currency": "USD", "impact": "HIGH",
    })
    EVENT_TIMES_UTC = _ev_utc.dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    _et_hm = _ev_utc.dt.tz_convert("America/New_York").dt.strftime("%H:%M")
    _anchor_pct = (_et_hm == "08:30").mean() * 100.0 if len(_et_hm) else 0.0
    print(f"[NEWS CALENDAR] Loaded {len(EVENT_CALENDAR):,} HIGH-impact USD events from {_cal_src} ({_offset_note}; 08:30 ET anchor={_anchor_pct:.1f}%).")
    print(f"[NEWS CALENDAR] UTC coverage: {_ev_utc.min()} through {_ev_utc.max()}")
else:
    EVENT_CALENDAR = pd.DataFrame(columns=["event_utc", "currency", "impact"])
    EVENT_TIMES_UTC = np.array([], dtype="datetime64[ns]")
    print("[CALENDAR WARN] No USD High-Impact calendar CSV found; news filters will be no-ops.")

EVENT_CALENDAR.to_csv(REPORT_DIR / "M15_SCHEDULED_EVENT_CALENDAR_UTC.csv", index=False)

_SIG_NS = pd.to_datetime(bt["signal_dt"], utc=True).dt.tz_localize(None).to_numpy(dtype="datetime64[ns]").astype("int64")
_BAR_NS = pd.to_datetime(bt["dt"], utc=True).dt.tz_localize(None).to_numpy(dtype="datetime64[ns]").astype("int64")
_EV_NS  = np.sort(EVENT_TIMES_UTC.astype("int64")) if len(EVENT_TIMES_UTC) else np.array([], dtype="int64")

def _build_news_window_mask(bar_ns, ev_ns, pre_min, post_min):
    if len(ev_ns) == 0 or (pre_min == 0 and post_min == 0):
        return np.zeros(len(bar_ns), dtype=bool)
    pre_ns  = int(pre_min) * 60 * 10**9
    post_ns = int(post_min) * 60 * 10**9
    idx_r = np.searchsorted(ev_ns, bar_ns, side="left")
    in_pre = np.zeros(len(bar_ns), dtype=bool)
    valid_r = idx_r < len(ev_ns)
    in_pre[valid_r] = (ev_ns[idx_r[valid_r]] - bar_ns[valid_r]) <= pre_ns
    idx_l = np.clip(idx_r - 1, 0, len(ev_ns) - 1)
    in_post = np.zeros(len(bar_ns), dtype=bool)
    valid_l = idx_r > 0
    in_post[valid_l] = (bar_ns[valid_l] - ev_ns[idx_l[valid_l]]) <= post_ns
    return in_pre | in_post

NEWS_POLICIES = {
    "BASELINE":       (0,  0,  0),
    "NO_NEWS_10M":    (10, 10, 0),
    "FP_NEWS10M":     (20, 15, 15),  # Strict FTMO +/-2m & FundingPips +/-10m compliance + 15m pre-news flatten
    "FLAT15M":        (20, 60, 15),  # Ultra-strict news restriction: 20m pre, 60m post, 15m flatten
    "NEWS_BLOCK_30M": (30, 30, 0),
}

NEWS_MASKS = {}
for _pname, (_pre, _post, _flat) in NEWS_POLICIES.items():
    _blk = _build_news_window_mask(_SIG_NS, _EV_NS, _pre, _post)
    _flt = _build_news_window_mask(_BAR_NS, _EV_NS, _flat, 0) if _flat > 0 else np.zeros(len(bt), dtype=bool)
    NEWS_MASKS[_pname] = (_blk, _flt)

def _run_policy_backtest(
    spec, news_policy="BASELINE", start_idx=0, end_idx=None, allow_mask=None,
    fixed_lot=FIXED_LOT_SIZE, risk_pct=None, dd_circuit_pct=None, daily_loss_limit_pct=None,
    risk_gate_pct=None, init_balance=INITIAL_ACCOUNT_BALANCE_USD, run_label=None,
    override_sl=None, override_tp=None, override_be=None, override_tsl=None,
):
    blk_m, flt_m = NEWS_MASKS.get(news_policy, (None, None))
    lbl = run_label or (spec["label"] if news_policy == "BASELINE" else f"{spec['label']}_{news_policy}")
    be_v = spec.get("be_trigger_r", 1.0) if override_be is None else override_be
    if isinstance(be_v, str) and be_v == "OFF": be_v = None
    tsl_v = spec.get("tsl_atr", None) if override_tsl is None else override_tsl
    if isinstance(tsl_v, str) and tsl_v == "OFF": tsl_v = None
    lny_tp = spec.get("late_ny_tp_mult", None)
    if lny_tp is not None and pd.isna(lny_tp): lny_tp = None
    return _run_m15_backtest(
        strategy_family=spec["strategy_family"],
        session_mode=spec["session_mode"],
        sl_mult=float(override_sl if override_sl is not None else spec["sl_mult"]),
        tp_mult=float(override_tp if override_tp is not None else spec["tp_mult"]),
        late_ny_tp_mult=float(lny_tp) if lny_tp is not None else None,
        use_h1_trend=bool(spec.get("use_h1_trend", False)),
        block_utc_hours=spec.get("block_utc_hours", None),
        be_trigger_r=be_v,
        be_lock_r=float(spec.get("be_lock_r", 0.20) or 0.20),
        tsl_atr=tsl_v,
        max_hold=int(spec.get("max_hold", 16)),
        start_idx=start_idx, end_idx=end_idx,
        fixed_lot=fixed_lot, risk_pct=risk_pct,
        dd_circuit_pct=dd_circuit_pct, daily_loss_limit_pct=daily_loss_limit_pct,
        risk_gate_pct=risk_gate_pct, init_balance=init_balance,
        allow_mask=allow_mask, news_block_mask=blk_m, news_flatten_mask=flt_m,
        run_label=lbl,
    )

if "PROMOTED_M15_STRATEGIES" not in globals() or not PROMOTED_M15_STRATEGIES:
    _p_csv = REPORT_DIR / "M15_PROMOTED_STRATEGIES_CELL1.csv"
    if not _p_csv.exists():
        raise FileNotFoundError("M15_PROMOTED_STRATEGIES_CELL1.csv not found. Run Cell 1 first.")
    PROMOTED_M15_STRATEGIES = pd.read_csv(_p_csv).to_dict(orient="records")

_WF_ANCHOR_SPEC = PROMOTED_M15_STRATEGIES[0]
WF_ROLLING_TRAIN_MONTHS = 18
_WF_MIN_TRAIN_TRADES = 25
_policy_n = RESEARCH_END_IDX
_dts_index = pd.DatetimeIndex(bt["dt"].iloc[:_policy_n])

def _rolling_train_start(train_end_idx, months=WF_ROLLING_TRAIN_MONTHS):
    end_ts = _dts_index[train_end_idx - 1]
    start_ts = end_ts - pd.DateOffset(months=int(months))
    return int(_dts_index.searchsorted(start_ts, side="left"))

_wf_cuts = [int(_policy_n * 0.50), int(_policy_n * 0.65), int(_policy_n * 0.80), _policy_n]
_policy_folds = [
    ("WF1", _rolling_train_start(_wf_cuts[0]), _wf_cuts[0], _wf_cuts[1]),
    ("WF2", _rolling_train_start(_wf_cuts[1]), _wf_cuts[1], _wf_cuts[2]),
    ("WF3", _rolling_train_start(_wf_cuts[2]), _wf_cuts[2], _wf_cuts[3]),
]
print(f"[WALK-FORWARD CONFIG] mode=ROLLING ({WF_ROLLING_TRAIN_MONTHS}m train); anchor={_WF_ANCHOR_SPEC['label']}; MIN_ATR_FILTER=${MIN_ATR_FILTER:.2f}")

# ---------------------------------------------------------------------------
# A. 3-FOLD ROLLING WALK-FORWARD: 3x3 PLATEAU SELECTION + 12 POLICIES + 2x2 GRID
# ---------------------------------------------------------------------------
_WF_SL_CANDS = [1.25, 1.50, 1.75, 2.00]
_WF_TP_CANDS = [1.50, 2.00, 2.50, 3.00]

_policy_defs = [
    ("BASE_BE_OFF", None, None, None, "OFF", "OFF", None),
    ("BASE_BE_ON", None, None, None, 1.0, "OFF", None),
    ("BASE_BE_ON_TSL_135", None, None, None, 1.0, 1.35, None),
    ("BASE_BE_ON_TSL_150", None, None, None, 1.0, 1.50, None),
    ("DYN_RISK_15PCT_THROTTLE_BE_ON", None, None, None, 1.0, "OFF", 1.5),
    ("DYN_RISK_20PCT_THROTTLE_BE_ON", None, None, None, 1.0, "OFF", 2.0),
    ("DYN_RISK_20PCT_THROTTLE_TSL_150", None, None, None, 1.0, 1.50, 2.0),
    ("RISK_05PCT_BE_ON", 5.0, None, None, 1.0, "OFF", None),
    ("RISK_10PCT_BE_ON", 10.0, None, None, 1.0, "OFF", None),
    ("PEAK_DD_HALT_20PCT_BE_ON", None, 20.0, None, 1.0, "OFF", None),
    ("DAILY_LOSS_HALT_05PCT_BE_ON", None, None, 5.0, 1.0, "OFF", None),
    ("COMBINED_RISK10_DD20_DAILY5_BE_ON", 10.0, 20.0, 5.0, 1.0, "OFF", None),
]

_POLICY_TRAIN_SELECTIONS, _POLICY_RESULTS, _POLICY_TRADE_LOGS, _POLICY_CURVES = [], [], [], []
_GRID_OOS_RESULTS, _NEWS_POLICY_ROWS, _NEWS_POLICY_LOGS = [], [], []

for _fold_id, _tr_lo, _tr_hi, _te_hi in _policy_folds:
    _raw_mat = np.full((len(_WF_SL_CANDS), len(_WF_TP_CANDS)), np.nan, dtype=float)
    for _si, _sl in enumerate(_WF_SL_CANDS):
        for _ti, _tp in enumerate(_WF_TP_CANDS):
            _tr_t = _run_policy_backtest(
                _WF_ANCHOR_SPEC, news_policy="FP_NEWS10M", start_idx=_tr_lo, end_idx=_tr_hi - 1,
                override_sl=_sl, override_tp=_tp, override_be=1.0, override_tsl="OFF",
                run_label=f"_TR_{_fold_id}_{_sl}_{_tp}",
            )
            _st = _summarize(_tr_t, "_TR")
            if _st["Trades"] >= _WF_MIN_TRAIN_TRADES:
                _raw_mat[_si, _ti] = _st["Trade Sharpe"] + 2.0 * np.log(max(_st["Profit Factor"], 0.05)) - 0.02 * _st["%Max DD"]

    _best_sc, _best_pair, _fb_used = -np.inf, (1.50, 2.50), True
    for _si, _sl in enumerate(_WF_SL_CANDS):
        for _ti, _tp in enumerate(_WF_TP_CANDS):
            if not np.isfinite(_raw_mat[_si, _ti]): continue
            _patch = _raw_mat[max(0, _si-1):min(len(_WF_SL_CANDS), _si+2), max(0, _ti-1):min(len(_WF_TP_CANDS), _ti+2)]
            _vp = _patch[np.isfinite(_patch)]
            _psc = 0.50 * _raw_mat[_si, _ti] + 0.50 * float(np.mean(_vp))
            if _psc > _best_sc:
                _best_sc, _cand = _psc, (_sl, _tp)
    if np.isfinite(_best_sc) and _best_sc > 0.0:
        _best_pair, _fb_used = _cand, False
    _f_sl, _f_tp = _best_pair
    _f_start_dt = pd.Timestamp(bt["dt"].iloc[_tr_hi])
    _f_end_dt   = pd.Timestamp(bt["dt"].iloc[_te_hi - 1])
    _POLICY_TRAIN_SELECTIONS.append({
        "Fold": _fold_id, "Train start": str(pd.Timestamp(bt["dt"].iloc[_tr_lo])),
        "Train end exclusive": str(_f_start_dt), "Test start": str(_f_start_dt),
        "Test end": str(_f_end_dt), "Selected SL_ATR": _f_sl, "Selected TP_ATR": _f_tp,
        "Training plateau score": round(float(_best_sc), 4) if np.isfinite(_best_sc) else np.nan,
        "Selection fallback used": _fb_used,
    })
    print(f"[WALK-FORWARD] {_fold_id}: train ends before {_f_start_dt}; test {_f_start_dt} -> {_f_end_dt}; frozen SL={_f_sl:.2f}, TP={_f_tp:.2f}")

    # Evaluate 12 OOS Policies (strictly news-protected with FP_NEWS10M)
    for _pname, _rg, _pdd, _dll, _be, _tsl, _drisk in _policy_defs:
        _lbl = f"{_fold_id}_{_pname}"
        _tt = _run_policy_backtest(
            _WF_ANCHOR_SPEC, news_policy="FP_NEWS10M", start_idx=_tr_hi, end_idx=_te_hi - 1,
            override_sl=_f_sl, override_tp=_f_tp, override_be=_be, override_tsl=_tsl,
            risk_gate_pct=_rg, dd_circuit_pct=_pdd, daily_loss_limit_pct=_dll,
            risk_pct=_drisk, run_label=_lbl,
        )
        _r = _summarize(_tt, _lbl)
        _r.update({
            "Fold": _fold_id,
            "TSL Exits (%)": round(float((_tt["exit_reason"] == "TSL").mean() * 100.0), 2) if not _tt.empty else 0.0,
            "Risk-gate skips": _tt.attrs.get("risk_gate_skips", 0),
            "Peak-DD-halt skips": _tt.attrs.get("peak_dd_skips", 0),
            "Daily-halt skips": _tt.attrs.get("daily_halt_skips", 0),
            "Selected SL_ATR": _f_sl, "Selected TP_ATR": _f_tp,
        })
        _POLICY_RESULTS.append(_r)
        _eq_c = EQUITY_CURVE_STORE.get(_lbl, pd.DataFrame())
        if not _eq_c.empty:
            _ec = _eq_c.copy(); _ec["Fold"] = _fold_id; _ec["Policy"] = _lbl
            _POLICY_CURVES.append(_ec)
        if not _tt.empty:
            _tl = _tt.copy(); _tl.attrs = {}; _tl["fold"] = _fold_id
            _POLICY_TRADE_LOGS.append(_tl)

    # Event-Calendar News Policy Comparison on untouched fold
    _ev_in_fold = int(pd.to_datetime(EVENT_CALENDAR["event_utc"], utc=True).between(_f_start_dt, _f_end_dt).sum()) if not EVENT_CALENDAR.empty else 0
    for _np_name in ("BASELINE", "NO_NEWS_10M", "FP_NEWS10M", "FLAT15M", "NEWS_BLOCK_30M"):
        _nlbl = f"{_fold_id}_{_np_name}"
        _nt = _run_policy_backtest(
            _WF_ANCHOR_SPEC, news_policy=_np_name, start_idx=_tr_hi, end_idx=_te_hi - 1,
            override_sl=_f_sl, override_tp=_f_tp, override_be=1.0, override_tsl=1.50, run_label=_nlbl,
        )
        _nr = _summarize(_nt, _nlbl)
        _nr.update({
            "Fold": _fold_id, "News policy": _np_name,
            "TSL Exits (%)": round(float((_nt["exit_reason"] == "TSL").mean() * 100.0), 2) if not _nt.empty else 0.0,
            "Calendar events in fold": _ev_in_fold,
        })
        _NEWS_POLICY_ROWS.append(_nr)
        if not _nt.empty:
            _nl = _nt.copy(); _nl.attrs = {}; _nl["fold"] = _fold_id; _nl["news_policy"] = _np_name
            _NEWS_POLICY_LOGS.append(_nl)

    # 2x2 Retrospective OOS ATR Grid across folds
    for _gses in ("LDN_NY", "LONDON_OVERLAP"):
        for _gsl in _WF_SL_CANDS:
            for _gtp in _WF_TP_CANDS:
                for _gbe_tag, _gbe_v in (("BE_OFF", None), ("BE_ON", 1.0)):
                    _glbl = f"{_fold_id}_{_gses}_SL{_gsl}_TP{_gtp}_{_gbe_tag}"
                    _gt = _run_m15_backtest(
                        strategy_family=_WF_ANCHOR_SPEC["strategy_family"], session_mode=_gses,
                        sl_mult=_gsl, tp_mult=_gtp, block_utc_hours=_WF_ANCHOR_SPEC.get("block_utc_hours"),
                        be_trigger_r=_gbe_v, be_lock_r=0.20, max_hold=16,
                        start_idx=_tr_hi, end_idx=_te_hi - 1,
                        news_block_mask=NEWS_MASKS["FP_NEWS10M"][0], news_flatten_mask=NEWS_MASKS["FP_NEWS10M"][1],
                        run_label=_glbl,
                    )
                    _gr = _summarize(_gt, _glbl)
                    _gr.update({"Fold": _fold_id, "Session filter": _gses, "SL_ATR": _gsl, "TP_ATR": _gtp, "BE": _gbe_tag})
                    _GRID_OOS_RESULTS.append(_gr)

_POLICY_TRAIN_DF = pd.DataFrame(_POLICY_TRAIN_SELECTIONS)
_POLICY_RES_DF   = pd.DataFrame(_POLICY_RESULTS)
_NEWS_WF_DF      = pd.DataFrame(_NEWS_POLICY_ROWS)
_GRID_OOS_DF     = pd.DataFrame(_GRID_OOS_RESULTS)

print("\n=== EVENT-CALENDAR NEWS POLICIES (WALK-FORWARD TEST FOLDS) ===")
print(_NEWS_WF_DF[["Fold", "News policy", "Trades", "Net PnL (USD)", "%Net PnL", "Max DD (USD)", "%Max DD", "Profit Factor", "Ann. Sharpe", "Insolvency Stops", "TSL Exits (%)", "Calendar events in fold"]].to_string(index=False))

print("\n=== WALK-FORWARD TRAIN-ONLY PARAMETER SELECTION ===")
print(_POLICY_TRAIN_DF.to_string(index=False))

print("\n=== WALK-FORWARD UNTOUCHED TEST-FOLD POLICY RESULTS (ACCOUNT USD) ===")
print(_POLICY_RES_DF[["Fold", "Strategy", "Trades", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Net PnL", "Max DD (USD)", "%Max DD", "TSL Exits (%)", "Risk-gate skips", "Peak-DD-halt skips", "Daily-halt skips"]].to_string(index=False))

if not _POLICY_RES_DF.empty:
    _pol_agg = _POLICY_RES_DF.copy()
    _pol_agg["Policy_Name"] = _pol_agg["Strategy"].str.split("_", n=1).str[1]
    _pol_summary = (
        _pol_agg.groupby("Policy_Name", as_index=False)
        .agg(Folds=("Fold", "nunique"), Trades=("Trades", "sum"),
             Pos_Folds=("Net PnL (USD)", lambda s: int((s > 0).sum())),
             Mean_Ann_Sharpe=("Ann. Sharpe", "mean"), Sum_Net_PnL_USD=("Net PnL (USD)", "sum"),
             Worst_Fold_PnL=("Net PnL (USD)", "min"), Worst_Fold_MaxDD_Pct=("%Max DD", "max"))
        .sort_values(["Pos_Folds", "Sum_Net_PnL_USD"], ascending=[False, False])
    )
    print("\n=== COMBINED 3-FOLD OOS POLICY SUMMARY (AGGREGATED) ===")
    print(_pol_summary.round(2).to_string(index=False))

_GRID_OOS_LB = pd.DataFrame()
if not _GRID_OOS_DF.empty:
    _GRID_OOS_LB = (
        _GRID_OOS_DF.groupby(["Session filter", "SL_ATR", "TP_ATR", "BE"], as_index=False)
        .agg(Fold_Count=("Fold", "nunique"), Trades=("Trades", "sum"),
             Positive_Folds=("Net PnL (USD)", lambda x: int((x > 0).sum())),
             Sum_Net_PnL_USD=("Net PnL (USD)", "sum"), Mean_Net_PnL_USD=("Net PnL (USD)", "mean"),
             Worst_Fold_Net_PnL_USD=("Net PnL (USD)", "min"), Mean_Ann_Sharpe=("Ann. Sharpe", "mean"),
             Worst_Fold_MaxDD_Pct=("%Max DD", "max"))
        .sort_values(["Positive_Folds", "Mean_Net_PnL_USD", "Worst_Fold_Net_PnL_USD"], ascending=[False, False, False])
        .reset_index(drop=True)
    )
    print("\n=== ATR GRID ACROSS ALL THREE TEST FOLDS: RETROSPECTIVE RANKING ===")
    print(_GRID_OOS_LB.head(15).to_string(index=False))

_POLICY_TRAIN_DF.to_csv(REPORT_DIR / "M15_WALK_FORWARD_TRAIN_SELECTIONS.csv", index=False)
_POLICY_RES_DF.to_csv(REPORT_DIR / "M15_WALK_FORWARD_POLICY_SUMMARY.csv", index=False)
_concat_clean(_POLICY_TRADE_LOGS).to_csv(REPORT_DIR / "M15_WALK_FORWARD_POLICY_TRADE_LOG.csv", index=False)
_NEWS_WF_DF.to_csv(REPORT_DIR / "M15_WALK_FORWARD_NEWS_POLICY_SUMMARY.csv", index=False)
_concat_clean(_NEWS_POLICY_LOGS).to_csv(REPORT_DIR / "M15_WALK_FORWARD_NEWS_POLICY_TRADE_LOG.csv", index=False)
_GRID_OOS_DF.to_csv(REPORT_DIR / "M15_WALK_FORWARD_ATR_GRID_SUMMARY.csv", index=False)
_GRID_OOS_LB.to_csv(REPORT_DIR / "M15_WALK_FORWARD_ATR_GRID_LEADERBOARD.csv", index=False)

# --- GRAPH 1: 2x2 Walk-Forward ATR Grid Heatmap ---
if not _GRID_OOS_DF.empty:
    _gp = _GRID_OOS_DF.groupby(["Session filter", "BE", "SL_ATR", "TP_ATR"], as_index=False)["Net PnL (USD)"].mean()
    _gfig, _axs = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for _r, _c, _ses, _be in [(0,0,"LDN_NY","BE_OFF"),(0,1,"LDN_NY","BE_ON"),(1,0,"LONDON_OVERLAP","BE_OFF"),(1,1,"LONDON_OVERLAP","BE_ON")]:
        _sub = _gp[(_gp["Session filter"] == _ses) & (_gp["BE"] == _be)]
        _piv = _sub.pivot(index="SL_ATR", columns="TP_ATR", values="Net PnL (USD)")
        _ax = _axs[_r, _c]
        if not _piv.empty:
            _im = _ax.imshow(_piv.values, aspect="auto", cmap="RdYlGn")
            _ax.set_xticks(range(len(_piv.columns)), labels=[str(x) for x in _piv.columns])
            _ax.set_yticks(range(len(_piv.index)), labels=[str(x) for x in _piv.index])
            for _i in range(_piv.shape[0]):
                for _j in range(_piv.shape[1]):
                    _v = _piv.iloc[_i, _j]
                    if pd.notna(_v): _ax.text(_j, _i, f"{_v:.1f}", ha="center", va="center", fontsize=7)
            _gfig.colorbar(_im, ax=_ax, fraction=0.046, pad=0.04)
        _ax.set_title(f"{_ses} | {_be}"); _ax.set_xlabel("TP ATR"); _ax.set_ylabel("SL ATR")
    _gfig.suptitle("M15 Walk-Forward ATR Grid: Mean Account Net PnL by Fold")
    plt.show(); plt.close(_gfig)

# ---------------------------------------------------------------------------
# B. PROSPECTIVE 12M FROZEN HOLDOUT + FULL 5Y AUDIT (ALL PROMOTED STRATEGIES x NEWS POLICIES)
# ---------------------------------------------------------------------------
holdout_rows, holdout_logs, holdout_detail_rows = [], [], []
full5y_rows, full5y_logs, _HOLDOUT_CURVES = [], [], []

for spec in PROMOTED_M15_STRATEGIES:
    _bhrs_str = str(spec.get("block_utc_hours", "") or "")
    for pname, (n_pre, n_post, n_flat) in NEWS_POLICIES.items():
        run_lbl = spec["label"] if pname == "BASELINE" else f"{spec['label']}_{pname}"
        t_oos = _run_policy_backtest(spec, news_policy=pname, start_idx=RESEARCH_END_IDX, end_idx=len(bt) - 1, run_label=run_lbl)
        r_oos = _summarize(t_oos, run_lbl)
        r_oos.update({
            "Base_Strategy": spec["label"], "Family": spec["strategy_family"],
            "Session filter": spec["session_mode"], "News_Policy": pname,
            "SL_ATR": spec["sl_mult"], "TP_ATR": spec["tp_mult"],
            "Late_NY_TP_ATR": spec.get("late_ny_tp_mult") if pd.notna(spec.get("late_ny_tp_mult")) else np.nan,
            "H1_Trend": bool(spec.get("use_h1_trend", False)),
            "Block_UTC_Hours": _bhrs_str,
            "TSL_ATR": spec.get("tsl_atr") or 0.0,
            "BE_Trigger_R": spec.get("be_trigger_r") or 0.0,
            "BE_Lock_R": spec.get("be_lock_r") or 0.20,
            "Max_Hold": int(spec.get("max_hold", 16)),
            "News_Pre": n_pre, "News_Post": n_post, "News_Flat": n_flat,
        })
        holdout_rows.append(r_oos)
        if not t_oos.empty:
            t_oos_c = t_oos.copy(); t_oos_c.attrs = {}
            t_oos_c["session_filter"] = spec["session_mode"]; t_oos_c["news_policy"] = pname
            holdout_logs.append(t_oos_c)
            _l_m = t_oos_c["trade_direction"] == "LONG"
            _s_m = t_oos_c["trade_direction"] == "SHORT"
            holdout_detail_rows.append({
                "Strategy": run_lbl, "News_Policy": pname,
                "Net PnL (USD)": r_oos["Net PnL (USD)"], "%Net PnL": r_oos["%Net PnL"],
                "Ann. Sharpe": r_oos["Ann. Sharpe"], "Trades": int(len(t_oos_c)),
                "Long Trades": int(_l_m.sum()), "Short Trades": int(_s_m.sum()),
                "Long PnL (USD)": round(float(t_oos_c.loc[_l_m, "net_pnl"].sum()), 2),
                "Short PnL (USD)": round(float(t_oos_c.loc[_s_m, "net_pnl"].sum()), 2),
                "Max DD (USD)": r_oos["Max DD (USD)"], "%Max DD": r_oos["%Max DD"],
                "MaxGap(d)": r_oos["MaxGap(d)"],
                "Worst Trade Loss (% Acct)": round(float(t_oos_c["trade_loss_pct_of_account"].max()), 2),
                "Worst Trade Intra-DD (% Acct)": round(float(t_oos_c["intratrade_max_dd_pct"].max()), 2),
            })
            if pname in ("FP_NEWS10M", "FLAT15M", "BASELINE"):
                _eq_ho = EQUITY_CURVE_STORE.get(run_lbl, pd.DataFrame())
                if not _eq_ho.empty:
                    _hc = _eq_ho.copy(); _hc["Policy"] = run_lbl
                    _HOLDOUT_CURVES.append(_hc)

        t_5y = _run_policy_backtest(spec, news_policy=pname, start_idx=0, end_idx=len(bt) - 1, run_label=f"5Y__{run_lbl}")
        r_5y = _summarize(t_5y, run_lbl)
        r_5y.update({"Base_Strategy": spec["label"], "Family": spec["strategy_family"], "Session filter": spec["session_mode"], "News_Policy": pname})
        full5y_rows.append(r_5y)
        if not t_5y.empty and pname in ("FP_NEWS10M", "FLAT15M", "BASELINE"):
            t5c = t_5y.copy(); t5c.attrs = {}; t5c["run_label"] = run_lbl; t5c["session_filter"] = spec["session_mode"]
            full5y_logs.append(t5c)

holdout_df = pd.DataFrame(holdout_rows).sort_values(["Ret_DD_Ratio", "Profit Factor"], ascending=[False, False]).reset_index(drop=True)
holdout_detail_df = pd.DataFrame(holdout_detail_rows).sort_values(["Net PnL (USD)", "Ann. Sharpe"], ascending=[False, False]).reset_index(drop=True)
full5y_df = pd.DataFrame(full5y_rows).sort_values(["Ret_DD_Ratio", "Profit Factor"], ascending=[False, False]).reset_index(drop=True)

holdout_df.to_csv(REPORT_DIR / "M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_SUMMARY.csv", index=False)
_concat_clean(holdout_logs).to_csv(REPORT_DIR / "M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv", index=False)
holdout_detail_df.to_csv(REPORT_DIR / "M15_HOLDOUT_12M_DETAILED_BREAKDOWN.csv", index=False)
full5y_df.to_csv(REPORT_DIR / "M15_FULL_5Y_NEWS_POLICY_SUMMARY.csv", index=False)
_concat_clean(full5y_logs).to_csv(REPORT_DIR / "M15_FULL_5Y_NEWS_POLICY_TRADE_LOG.csv", index=False)

print("\n=== FULL 5-YEAR EVENT-CALENDAR NEWS POLICY AUDIT (TOP 15) ===")
print(full5y_df[["Strategy", "Session filter", "News_Policy", "Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Max DD", "MaxGap(d)"]].head(15).to_string(index=False))

print(f"\n=== UNTOUCHED {HOLDOUT_MONTHS}-MONTH CHRONOLOGICAL HOLDOUT RESULTS (TOP 18) ===")
print(holdout_df[["Strategy", "Session filter", "News_Policy", "Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Max DD", "Ret_DD_Ratio", "MaxGap(d)"]].head(18).to_string(index=False))

print(f"\n=== UNTOUCHED {HOLDOUT_MONTHS}-MONTH HOLDOUT: DIRECTIONAL & WORST-TRADE RISK BREAKDOWN (TOP 15) ===")
print(holdout_detail_df.head(15).to_string(index=False))

# High-Frequency (>= 120 Trades/Yr) ML-Readiness Audit & Export (Strict News-Protected Priority)
_hf_summary = holdout_df[holdout_df["Trades"] >= HIGH_FREQ_MIN_HOLDOUT_TRADES].copy()
_hf_logs = [df for df in holdout_logs if len(df) >= HIGH_FREQ_MIN_HOLDOUT_TRADES]
if not _hf_summary.empty:
    _spec_map = {s["label"]: s for s in PROMOTED_M15_STRATEGIES}
    _dev_counts = []
    for _, _r in _hf_summary.iterrows():
        _sp = _spec_map.get(str(_r["Base_Strategy"]))
        _dt = _run_policy_backtest(_sp, news_policy=str(_r["News_Policy"]), start_idx=0, end_idx=RESEARCH_END_IDX - 1, run_label="_HF_DEV") if _sp else pd.DataFrame()
        _dev_counts.append(len(_dt))
    _hf_summary["Dev_48M_Trades"] = _dev_counts
    _hf_summary["Total_5Y_Trades"] = _hf_summary["Dev_48M_Trades"] + _hf_summary["Trades"]
    print(f"\n=== HIGH-FREQUENCY (>= {HIGH_FREQ_MIN_HOLDOUT_TRADES} TRADES/YR) M15 ML-READINESS AUDIT ===")
    print(_hf_summary[["Strategy", "News_Policy", "Dev_48M_Trades", "Trades", "Total_5Y_Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Max DD", "MaxGap(d)"]].head(18).to_string(index=False))
    _hf_summary.to_csv(REPORT_DIR / "M15_HIGH_FREQ_120PLUS_HOLDOUT_SUMMARY.csv", index=False)
    _concat_clean(_hf_logs).to_csv(REPORT_DIR / "M15_HIGH_FREQ_120PLUS_HOLDOUT_TRADE_LOG.csv", index=False)

# --- GRAPH 2: Untouched 12M Holdout Equity Curve ---
if _HOLDOUT_CURVES:
    _top_ho = set(holdout_df["Strategy"].head(8).astype(str))
    _show_ho = [hc for hc in _HOLDOUT_CURVES if str(hc["Policy"].iloc[0]) in _top_ho][:8] or _HOLDOUT_CURVES[:8]
    _hf, _hax = plt.subplots(figsize=(12, 4.5), constrained_layout=True)
    for _hc in _show_ho:
        _v = _plot_thin(_hc); _hax.plot(_v["dt"], _v["equity_usd"], lw=1.1, label=str(_v["Policy"].iloc[0]))
    _hax.axhline(INITIAL_ACCOUNT_BALANCE_USD, color="#90A4AE", ls=":", lw=0.8)
    _hax.set_title(f"M15 Untouched {HOLDOUT_MONTHS}-Month Chronological Holdout: Equity Curve")
    _hax.set_xlabel("UTC time"); _hax.set_ylabel("Equity (USD)")
    _hax.grid(alpha=0.2); _hax.legend(fontsize=7, ncol=2, loc="upper left")
    _hf.autofmt_xdate(); plt.show(); plt.close(_hf)


# ============================================================================
# 6B. CELL 2 SIZING ABLATIONS: FIXED LOTS (0.01 / 0.02 / 0.03) + DYNAMIC RISK (1.0% / 1.5% / 2.0%)
#     Evaluated on BOTH 12M Untouched Holdout and Full 5-Year Sample (News-Protected FP_NEWS10M & BASELINE)
# ============================================================================
_c2_sz_ho_rows, _c2_sz_5y_rows = [], []
_c2_sz_ho_logs, _c2_sz_5y_logs = [], []

for _sp in PROMOTED_M15_STRATEGIES:
    for _np in ("BASELINE", "FP_NEWS10M"):
        _sfx = "" if _np == "BASELINE" else f"_{_np}"
        # Fixed lots: 0.01, 0.02, 0.03
        for _fl in (0.01, 0.02, 0.03):
            _lbl = f"FIXED_{int(round(_fl * 100)):03d}_{_sp['label']}{_sfx}"
            _tho = _run_policy_backtest(_sp, news_policy=_np, start_idx=RESEARCH_END_IDX, end_idx=len(bt) - 1, fixed_lot=_fl, risk_pct=None, run_label=f"HO_{_lbl}")
            _rho = _summarize(_tho, _lbl)
            _rho.update({"Session filter": _sp["session_mode"], "News_Policy": _np, "Sizing_Mode": f"FIXED_{_fl:.2f}", "Avg Lot": _fl, "Max Lot": _fl})
            _c2_sz_ho_rows.append(_rho)
            if not _tho.empty:
                _c = _tho.copy(); _c.attrs = {}; _c["run_label"] = _lbl; _c["session_filter"] = _sp["session_mode"]; _c["sizing_mode"] = f"FIXED_{_fl:.2f}"
                _c2_sz_ho_logs.append(_c)

            _t5 = _run_policy_backtest(_sp, news_policy=_np, start_idx=0, end_idx=len(bt) - 1, fixed_lot=_fl, risk_pct=None, run_label=f"5Y_{_lbl}")
            _r5 = _summarize(_t5, _lbl)
            _r5.update({"Session filter": _sp["session_mode"], "News_Policy": _np, "Sizing_Mode": f"FIXED_{_fl:.2f}", "Avg Lot": _fl, "Max Lot": _fl})
            _c2_sz_5y_rows.append(_r5)
            if not _t5.empty:
                _c5 = _t5.copy(); _c5.attrs = {}; _c5["run_label"] = _lbl; _c5["session_filter"] = _sp["session_mode"]; _c5["sizing_mode"] = f"FIXED_{_fl:.2f}"
                _c2_sz_5y_logs.append(_c5)

        # Dynamic Risk %: 1.0%, 1.5%, 2.0% (DD >= 15% halves risk)
        for _rp in (1.0, 1.5, 2.0):
            _lbl = f"DYN_{_rp:.1f}PCT_DD15_{_sp['label']}{_sfx}"
            _tho = _run_policy_backtest(_sp, news_policy=_np, start_idx=RESEARCH_END_IDX, end_idx=len(bt) - 1, risk_pct=_rp, run_label=f"HO_{_lbl}")
            _rho = _summarize(_tho, _lbl)
            _rho.update({
                "Session filter": _sp["session_mode"], "News_Policy": _np, "Sizing_Mode": f"DYN_{_rp:.1f}PCT",
                "Avg Lot": round(float(_tho["lots"].mean()), 3) if not _tho.empty else 0.0,
                "Max Lot": round(float(_tho["lots"].max()), 2) if not _tho.empty else 0.0,
            })
            _c2_sz_ho_rows.append(_rho)
            if not _tho.empty:
                _c = _tho.copy(); _c.attrs = {}; _c["run_label"] = _lbl; _c["session_filter"] = _sp["session_mode"]; _c["sizing_mode"] = f"DYN_{_rp:.1f}PCT"
                _c2_sz_ho_logs.append(_c)

            _t5 = _run_policy_backtest(_sp, news_policy=_np, start_idx=0, end_idx=len(bt) - 1, risk_pct=_rp, run_label=f"5Y_{_lbl}")
            _r5 = _summarize(_t5, _lbl)
            _r5.update({
                "Session filter": _sp["session_mode"], "News_Policy": _np, "Sizing_Mode": f"DYN_{_rp:.1f}PCT",
                "Avg Lot": round(float(_t5["lots"].mean()), 3) if not _t5.empty else 0.0,
                "Max Lot": round(float(_t5["lots"].max()), 2) if not _t5.empty else 0.0,
            })
            _c2_sz_5y_rows.append(_r5)
            if not _t5.empty:
                _c5 = _t5.copy(); _c5.attrs = {}; _c5["run_label"] = _lbl; _c5["session_filter"] = _sp["session_mode"]; _c5["sizing_mode"] = f"DYN_{_rp:.1f}PCT"
                _c2_sz_5y_logs.append(_c5)

c2_sz_ho_df = pd.DataFrame(_c2_sz_ho_rows).sort_values(["Ret_DD_Ratio", "Ann. Sharpe"], ascending=[False, False]).reset_index(drop=True)
c2_sz_5y_df = pd.DataFrame(_c2_sz_5y_rows).sort_values(["Ret_DD_Ratio", "Ann. Sharpe"], ascending=[False, False]).reset_index(drop=True)
c2_sz_ho_df.to_csv(REPORT_DIR / "M15_HOLDOUT_12M_SIZING_ABLATIONS.csv", index=False)
c2_sz_5y_df.to_csv(REPORT_DIR / "M15_FULL_5Y_SIZING_ABLATIONS.csv", index=False)
_concat_clean(_c2_sz_ho_logs).to_csv(REPORT_DIR / "M15_HOLDOUT_12M_SIZING_TRADE_LOG.csv", index=False)
_concat_clean(_c2_sz_5y_logs).to_csv(REPORT_DIR / "M15_FULL_5Y_SIZING_TRADE_LOG.csv", index=False)

print("\n=== CELL 2 — 12M FROZEN HOLDOUT: FIXED-LOT (0.01/0.02/0.03) & DYNAMIC RISK (1.0/1.5/2.0%) ABLATIONS (TOP 24) ===")
print(c2_sz_ho_df[["Strategy", "Sizing_Mode", "News_Policy", "Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Max DD", "Avg Lot", "Max Lot", "MaxGap(d)"]].head(24).to_string(index=False))

print("\n=== CELL 2 — FULL 5-YEAR: FIXED-LOT (0.01/0.02/0.03) & DYNAMIC RISK (1.0/1.5/2.0%) ABLATIONS (TOP 24) ===")
print(c2_sz_5y_df[["Strategy", "Sizing_Mode", "News_Policy", "Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Max DD", "Avg Lot", "Max Lot", "MaxGap(d)"]].head(24).to_string(index=False))

# --- GRAPH 3: 3-Fold OOS Walk-Forward Policy Equity & Drawdown ---
if _POLICY_CURVES:
    _policy_colors = {
        "BASE_BE_OFF": "#78909C", "BASE_BE_ON": "#00E676", "BASE_BE_ON_TSL_135": "#00BFA5",
        "BASE_BE_ON_TSL_150": "#00C853", "DYN_RISK_15PCT_THROTTLE_BE_ON": "#FF6D00",
        "DYN_RISK_20PCT_THROTTLE_BE_ON": "#D50000", "DYN_RISK_20PCT_THROTTLE_TSL_150": "#880E4F",
        "RISK_05PCT_BE_ON": "#29B6F6", "RISK_10PCT_BE_ON": "#42A5F5",
        "PEAK_DD_HALT_20PCT_BE_ON": "#FFCA28", "DAILY_LOSS_HALT_05PCT_BE_ON": "#EF5350",
        "COMBINED_RISK10_DD20_DAILY5_BE_ON": "#AB47BC",
    }
    _wf_fig, (_eq, _dd) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]}, constrained_layout=True)
    _pplot = _concat_clean(_POLICY_CURVES)
    for (_fold, _pol), _curve in _pplot.groupby(["Fold", "Policy"], sort=False, dropna=False):
        _suf = str(_pol).split("_", 1)[1] if "_" in str(_pol) else str(_pol)
        _col = _policy_colors.get(_suf, "#78909C")
        _ct = _plot_thin(_curve)
        _eq.plot(_ct["dt"], _ct["equity_usd"], color=_col, lw=0.75, label=f"{_fold} {_suf}")
        _dd.plot(_ct["dt"], -_ct["drawdown_usd"], color=_col, lw=0.65)
    _eq.set_title("M15 Out-of-sample equity; folds are separate accounts"); _eq.set_ylabel("USD"); _eq.grid(alpha=0.2); _eq.legend(fontsize=5, ncol=3)
    _dd.set_title("M15 Walk-forward drawdown from running peak"); _dd.set_ylabel("USD"); _dd.grid(alpha=0.2)
    _wf_fig.autofmt_xdate(); plt.show(); plt.close(_wf_fig)
```

## Cell 04 Output

```text
[NEWS CALENDAR] Loaded 1,953 HIGH-impact USD events from reports\M5_SCHEDULED_EVENT_CALENDAR_UTC.csv (pre-converted UTC; 08:30 ET anchor=31.3%).
[NEWS CALENDAR] UTC coverage: 2021-01-04 14:45:00+00:00 through 2026-12-30 15:30:00+00:00
[WALK-FORWARD CONFIG] mode=ROLLING (18m train); anchor=M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP; MIN_ATR_FILTER=$1.25
[WALK-FORWARD] WF1: train ends before 2023-12-06 11:00:00+00:00; test 2023-12-06 11:00:00+00:00 -> 2024-07-17 21:00:00+01:00; frozen SL=1.50, TP=2.50
[WALK-FORWARD] WF2: train ends before 2024-07-17 21:15:00+01:00; test 2024-07-17 21:15:00+01:00 -> 2025-02-26 09:45:00+00:00; frozen SL=1.50, TP=2.50
[WALK-FORWARD] WF3: train ends before 2025-02-26 10:00:00+00:00; test 2025-02-26 10:00:00+00:00 -> 2025-12-18 07:00:00+00:00; frozen SL=2.00, TP=3.00

=== EVENT-CALENDAR NEWS POLICIES (WALK-FORWARD TEST FOLDS) ===
Fold    News policy  Trades  Net PnL (USD)  %Net PnL  Max DD (USD)  %Max DD  Profit Factor  Ann. Sharpe  Insolvency Stops  TSL Exits (%)  Calendar events in fold
 WF1       BASELINE     147          26.13      5.23         46.55     8.81          1.083        0.529                 0          11.56                      203
 WF1    NO_NEWS_10M     141          28.92      5.78         46.55     8.86          1.096        0.592                 0          10.64                      203
 WF1     FP_NEWS10M     139         -10.20     -2.04         47.37     9.34          0.966       -0.215                 0           9.35                      203
 WF1        FLAT15M     124          -1.55     -0.31         50.49     9.52          0.994       -0.036                 0           9.68                      203
 WF1 NEWS_BLOCK_30M     126          12.21      2.44         41.26     8.06          1.044        0.263                 0          10.32                      203
 WF2       BASELINE     182           3.30      0.66         71.90    13.04          1.007        0.049                 0          12.64                      190
 WF2    NO_NEWS_10M     177          14.76      2.95         66.29    12.11          1.031        0.222                 0          12.99                      190
 WF2     FP_NEWS10M     168           1.70      0.34         67.12    12.21          1.004        0.027                 0          13.10                      190
 WF2        FLAT15M     148          26.03      5.21         66.30    12.32          1.070        0.440                 0          14.86                      190
 WF2 NEWS_BLOCK_30M     156          29.03      5.81         65.86    12.20          1.072        0.468                 0          14.74                      190
 WF3       BASELINE     219         126.87     25.37        126.90    17.90          1.119        0.749                 0          22.83                      254
 WF3    NO_NEWS_10M     216          70.28     14.06        134.27    19.18          1.064        0.405                 0          22.69                      254
 WF3     FP_NEWS10M     214         129.01     25.80        102.02    15.24          1.130        0.781                 0          16.82                      254
 WF3        FLAT15M     197         195.41     39.08         94.28    12.40          1.226        1.236                 0          17.77                      254
 WF3 NEWS_BLOCK_30M     199          60.37     12.07        112.14    17.13          1.060        0.366                 0          22.11                      254

=== WALK-FORWARD TRAIN-ONLY PARAMETER SELECTION ===
Fold               Train start       Train end exclusive                Test start                  Test end  Selected SL_ATR  Selected TP_ATR  Training plateau score  Selection fallback used
 WF1 2022-06-06 10:45:00+01:00 2023-12-06 11:00:00+00:00 2023-12-06 11:00:00+00:00 2024-07-17 21:00:00+01:00              1.5              2.5                 -2.1676                     True
 WF2 2023-01-17 21:00:00+00:00 2024-07-17 21:15:00+01:00 2024-07-17 21:15:00+01:00 2025-02-26 09:45:00+00:00              1.5              2.5                 -1.3078                     True
 WF3 2023-08-28 00:00:00+01:00 2025-02-26 10:00:00+00:00 2025-02-26 10:00:00+00:00 2025-12-18 07:00:00+00:00              2.0              3.0                  0.3369                    False

=== WALK-FORWARD UNTOUCHED TEST-FOLD POLICY RESULTS (ACCOUNT USD) ===
Fold                              Strategy  Trades  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Net PnL  Max DD (USD)  %Max DD  TSL Exits (%)  Risk-gate skips  Peak-DD-halt skips  Daily-halt skips
 WF1                       WF1_BASE_BE_OFF     135          1.108        0.664          33.67      6.73         45.23     8.68           0.00                0                   0                 0
 WF1                        WF1_BASE_BE_ON     139          0.957       -0.274         -12.97     -2.59         45.23     8.87           0.00                0                   0                 0
 WF1                WF1_BASE_BE_ON_TSL_135     139          0.973       -0.174          -8.20     -1.64         46.86     9.22          13.67                0                   0                 0
 WF1                WF1_BASE_BE_ON_TSL_150     139          0.966       -0.215         -10.20     -2.04         47.37     9.34           9.35                0                   0                 0
 WF1     WF1_DYN_RISK_15PCT_THROTTLE_BE_ON     139          0.954       -0.307         -17.29     -3.46         63.63    12.05           0.00                0                   0                 0
 WF1     WF1_DYN_RISK_20PCT_THROTTLE_BE_ON     139          0.842       -1.109         -68.87    -13.77        102.01    19.83           0.00                0                   0                 0
 WF1   WF1_DYN_RISK_20PCT_THROTTLE_TSL_150     139          0.868       -0.922         -59.95    -11.99         85.90    16.92           9.35                0                   0                 0
 WF1                  WF1_RISK_05PCT_BE_ON     139          0.957       -0.274         -12.97     -2.59         45.23     8.87           0.00                0                   0                 0
 WF1                  WF1_RISK_10PCT_BE_ON     139          0.957       -0.274         -12.97     -2.59         45.23     8.87           0.00                0                   0                 0
 WF1          WF1_PEAK_DD_HALT_20PCT_BE_ON     139          0.957       -0.274         -12.97     -2.59         45.23     8.87           0.00                0                   0                 0
 WF1       WF1_DAILY_LOSS_HALT_05PCT_BE_ON     139          0.957       -0.274         -12.97     -2.59         45.23     8.87           0.00                0                   0                 0
 WF1 WF1_COMBINED_RISK10_DD20_DAILY5_BE_ON     139          0.957       -0.274         -12.97     -2.59         45.23     8.87           0.00                0                   0                 0
 WF2                       WF2_BASE_BE_OFF     162          1.096        0.667          44.72      8.94         51.87     8.84           0.00                0                   0                 0
 WF2                        WF2_BASE_BE_ON     167          1.057        0.383          24.80      4.96         62.02    11.23           0.00                0                   0                 0
 WF2                WF2_BASE_BE_ON_TSL_135     168          1.022        0.154           9.81      1.96         64.58    11.76          17.26                0                   0                 0
 WF2                WF2_BASE_BE_ON_TSL_150     168          1.004        0.027           1.70      0.34         67.12    12.21          13.10                0                   0                 0
 WF2     WF2_DYN_RISK_15PCT_THROTTLE_BE_ON     167          1.051        0.348          24.12      4.82         69.17    12.20           0.00                0                   0                 0
 WF2     WF2_DYN_RISK_20PCT_THROTTLE_BE_ON     167          1.052        0.362          32.19      6.44         84.31    14.44           0.00                0                   0                 0
 WF2   WF2_DYN_RISK_20PCT_THROTTLE_TSL_150     168          1.007        0.053           4.53      0.91         89.34    15.25          13.10                0                   0                 0
 WF2                  WF2_RISK_05PCT_BE_ON     167          1.057        0.383          24.80      4.96         62.02    11.23           0.00                0                   0                 0
 WF2                  WF2_RISK_10PCT_BE_ON     167          1.057        0.383          24.80      4.96         62.02    11.23           0.00                0                   0                 0
 WF2          WF2_PEAK_DD_HALT_20PCT_BE_ON     167          1.057        0.383          24.80      4.96         62.02    11.23           0.00                0                   0                 0
 WF2       WF2_DAILY_LOSS_HALT_05PCT_BE_ON     167          1.057        0.383          24.80      4.96         62.02    11.23           0.00                0                   0                 0
 WF2 WF2_COMBINED_RISK10_DD20_DAILY5_BE_ON     167          1.057        0.383          24.80      4.96         62.02    11.23           0.00                0                   0                 0
 WF3                       WF3_BASE_BE_OFF     206          1.151        0.911         158.42     31.68        111.47    16.51           0.00                0                   0                 0
 WF3                        WF3_BASE_BE_ON     213          1.182        1.057         179.06     35.81         94.28    12.47           0.00                0                   0                 0
 WF3                WF3_BASE_BE_ON_TSL_135     214          1.118        0.722         117.35     23.47        103.91    16.23          19.16                0                   0                 0
 WF3                WF3_BASE_BE_ON_TSL_150     214          1.130        0.781         129.01     25.80        102.02    15.24          16.82                0                   0                 0
 WF3     WF3_DYN_RISK_15PCT_THROTTLE_BE_ON     213          1.182        1.057         179.06     35.81         94.28    12.47           0.00                0                   0                 0
 WF3     WF3_DYN_RISK_20PCT_THROTTLE_BE_ON     213          1.194        1.125         191.09     38.22         94.28    12.28           0.00                0                   0                 0
 WF3   WF3_DYN_RISK_20PCT_THROTTLE_TSL_150     214          1.137        0.823         136.23     27.25         94.80    14.16          16.82                0                   0                 0
 WF3                  WF3_RISK_05PCT_BE_ON     209          1.146        0.893         137.13     27.43         87.96    14.81           0.00                4                   0                 0
 WF3                  WF3_RISK_10PCT_BE_ON     213          1.182        1.057         179.06     35.81         94.28    12.47           0.00                0                   0                 0
 WF3          WF3_PEAK_DD_HALT_20PCT_BE_ON     213          1.182        1.057         179.06     35.81         94.28    12.47           0.00                0                   0                 0
 WF3       WF3_DAILY_LOSS_HALT_05PCT_BE_ON     212          1.171        0.993         167.97     33.59        102.38    13.54           0.00                0                   0                 2
 WF3 WF3_COMBINED_RISK10_DD20_DAILY5_BE_ON     212          1.171        0.993         167.97     33.59        102.38    13.54           0.00                0                   0                 2

=== COMBINED 3-FOLD OOS POLICY SUMMARY (AGGREGATED) ===
                      Policy_Name  Folds  Trades  Pos_Folds  Mean_Ann_Sharpe  Sum_Net_PnL_USD  Worst_Fold_PnL  Worst_Fold_MaxDD_Pct
                      BASE_BE_OFF      3     503          3             0.75           236.81           33.67                 16.51
                       BASE_BE_ON      3     519          2             0.39           190.89          -12.97                 12.47
         PEAK_DD_HALT_20PCT_BE_ON      3     519          2             0.39           190.89          -12.97                 12.47
                 RISK_10PCT_BE_ON      3     519          2             0.39           190.89          -12.97                 12.47
    DYN_RISK_15PCT_THROTTLE_BE_ON      3     519          2             0.37           185.89          -17.29                 12.47
COMBINED_RISK10_DD20_DAILY5_BE_ON      3     518          2             0.37           179.80          -12.97                 13.54
      DAILY_LOSS_HALT_05PCT_BE_ON      3     518          2             0.37           179.80          -12.97                 13.54
    DYN_RISK_20PCT_THROTTLE_BE_ON      3     519          2             0.13           154.41          -68.87                 19.83
                 RISK_05PCT_BE_ON      3     515          2             0.33           148.96          -12.97                 14.81
               BASE_BE_ON_TSL_150      3     521          2             0.20           120.51          -10.20                 15.24
               BASE_BE_ON_TSL_135      3     521          2             0.23           118.96           -8.20                 16.23
  DYN_RISK_20PCT_THROTTLE_TSL_150      3     521          2            -0.02            80.81          -59.95                 16.92

=== ATR GRID ACROSS ALL THREE TEST FOLDS: RETROSPECTIVE RANKING ===
Session filter  SL_ATR  TP_ATR     BE  Fold_Count  Trades  Positive_Folds  Sum_Net_PnL_USD  Mean_Net_PnL_USD  Worst_Fold_Net_PnL_USD  Mean_Ann_Sharpe  Worst_Fold_MaxDD_Pct
LONDON_OVERLAP    1.75     3.0  BE_ON           3     512               3           296.86         98.953333                   19.44         0.852333                 15.22
LONDON_OVERLAP    2.00     3.0  BE_ON           3     501               3           284.38         94.793333                    6.38         0.831333                 12.47
LONDON_OVERLAP    2.00     3.0 BE_OFF           3     488               3           256.08         85.360000                   14.89         0.746333                 16.51
LONDON_OVERLAP    1.75     3.0 BE_OFF           3     494               3           211.34         70.446667                   36.82         0.720667                 17.56
LONDON_OVERLAP    2.00     2.5 BE_OFF           3     493               3           208.33         69.443333                    6.01         0.629333                 19.56
LONDON_OVERLAP    1.50     3.0  BE_ON           3     534               3           201.90         67.300000                    3.69         0.613333                 18.54
LONDON_OVERLAP    1.50     3.0 BE_OFF           3     510               3           191.81         63.936667                   31.55         0.673667                 18.11
LONDON_OVERLAP    1.75     2.5  BE_ON           3     515               3           188.48         62.826667                    6.64         0.521000                 16.61
LONDON_OVERLAP    1.75     2.5 BE_OFF           3     499               3           153.81         51.270000                   37.55         0.616667                 18.97
LONDON_OVERLAP    1.50     2.5 BE_OFF           3     516               3           133.30         44.433333                   33.67         0.559667                 19.45
LONDON_OVERLAP    1.75     2.0 BE_OFF           3     512               3           132.22         44.073333                   10.07         0.407000                 18.07
LONDON_OVERLAP    1.25     3.0 BE_OFF           3     538               3           120.58         40.193333                   22.23         0.504333                 18.21
LONDON_OVERLAP    1.25     2.5 BE_OFF           3     545               3            66.35         22.116667                    9.22         0.367333                 18.87
LONDON_OVERLAP    2.00     2.5  BE_ON           3     505               2           221.93         73.976667                   -5.02         0.585667                 14.05
        LDN_NY    2.00     3.0  BE_ON           3     669               2           187.49         62.496667                  -76.76         0.281000                 19.64


[Plot Figure Rendered]


=== FULL 5-YEAR EVENT-CALENDAR NEWS POLICY AUDIT (TOP 15) ===
                                           Strategy Session filter    News_Policy  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Max DD  MaxGap(d)
 M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_NEWS_BLOCK_30M LONDON_OVERLAP NEWS_BLOCK_30M     407         62.41          1.511        1.355         635.42    11.57         37
                 M15_TP_BASE_LONDON_OVERLAP_FLAT15M LONDON_OVERLAP        FLAT15M     296         50.00          1.429        0.936         287.39     7.92         45
          M15_TP_BASE_LONDON_OVERLAP_NEWS_BLOCK_30M LONDON_OVERLAP NEWS_BLOCK_30M     303         51.49          1.479        1.056         331.50     8.31         44
     M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M LONDON_OVERLAP     FP_NEWS10M     436         59.40          1.399        1.124         531.25    12.23         37
              M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M LONDON_OVERLAP     FP_NEWS10M     317         49.84          1.404        0.932         295.08     9.36         44
    M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_NO_NEWS_10M LONDON_OVERLAP    NO_NEWS_10M     478         61.30          1.382        1.172         598.77    17.14         37
             M15_TP_BASE_LONDON_OVERLAP_NO_NEWS_10M LONDON_OVERLAP    NO_NEWS_10M     334         50.60          1.353        0.871         284.94    10.46         44
                M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP LONDON_OVERLAP       BASELINE     502         60.56          1.356        1.137         591.64    23.39         37
        M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M LONDON_OVERLAP        FLAT15M     404         59.65          1.368        0.997         456.73    10.86         38
                         M15_TP_BASE_LONDON_OVERLAP LONDON_OVERLAP       BASELINE     347         49.86          1.317        0.813         268.23    13.29         44
                 M15_VE_BASE_LONDON_OVERLAP_FLAT15M LONDON_OVERLAP        FLAT15M     134         55.22          1.394        0.656         132.14     6.49         87
    M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M LONDON_OVERLAP        FLAT15M    1139         50.66          1.126        0.605         534.96    33.83         14
            M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP LONDON_OVERLAP       BASELINE    1354         51.40          1.120        0.658         643.07    32.30         13
M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_NO_NEWS_10M LONDON_OVERLAP    NO_NEWS_10M    1316         51.37          1.114        0.616         598.23    33.61         13
          M15_IND_ALL_CORE_COMBO_LDN_NY_NO_NEWS_10M         LDN_NY    NO_NEWS_10M     252         52.38          1.313        0.637         306.54    21.04         67

=== UNTOUCHED 12-MONTH CHRONOLOGICAL HOLDOUT RESULTS (TOP 18) ===
                                           Strategy Session filter    News_Policy  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Max DD  Ret_DD_Ratio  MaxGap(d)
                M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP LONDON_OVERLAP       BASELINE     108         66.67          1.764        2.589         511.58    12.92         7.227         18
    M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_NO_NEWS_10M LONDON_OVERLAP    NO_NEWS_10M     104         66.35          1.743        2.477         483.05    12.92         6.152         18
 M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_NEWS_BLOCK_30M LONDON_OVERLAP NEWS_BLOCK_30M      86         65.12          1.763        2.289         413.14     8.51         5.262         18
                 M15_TP_BASE_LONDON_OVERLAP_FLAT15M LONDON_OVERLAP        FLAT15M      67         52.24          1.745        1.793         218.38     8.56         4.972         18
          M15_TP_BASE_LONDON_OVERLAP_NEWS_BLOCK_30M LONDON_OVERLAP NEWS_BLOCK_30M      67         55.22          1.824        2.000         247.73     7.74         4.424         18
             M15_TP_BASE_LONDON_OVERLAP_NO_NEWS_10M LONDON_OVERLAP    NO_NEWS_10M      74         54.05          1.664        1.801         231.65     8.17         4.137         18
                         M15_TP_BASE_LONDON_OVERLAP LONDON_OVERLAP       BASELINE      76         53.95          1.642        1.781         230.43     8.17         4.115         18
              M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M LONDON_OVERLAP     FP_NEWS10M      71         52.11          1.728        1.836         229.69     8.56         4.102         18
     M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M LONDON_OVERLAP     FP_NEWS10M      94         59.57          1.605        1.946         356.09    14.54         3.707         18
        M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M LONDON_OVERLAP        FLAT15M      85         57.65          1.469        1.497         267.99    14.54         2.414         18
    M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M LONDON_OVERLAP        FLAT15M     264         53.03          1.217        1.233         408.66    25.91         2.153          8
 M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M LONDON_OVERLAP     FP_NEWS10M     289         52.25          1.176        1.071         374.13    30.67         2.132          8
M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_NO_NEWS_10M LONDON_OVERLAP    NO_NEWS_10M     301         52.16          1.176        1.132         409.72    39.47         1.976          8
            M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP LONDON_OVERLAP       BASELINE     308         52.27          1.166        1.088         396.90    39.47         1.915          8
           M15_IND_ALL_CORE_COMBO_LDN_NY_FP_NEWS10M         LDN_NY     FP_NEWS10M      55         54.55          1.565        1.338         229.30    20.19         1.675         40
          M15_IND_ALL_CORE_COMBO_LDN_NY_NO_NEWS_10M         LDN_NY    NO_NEWS_10M      65         55.38          1.440        1.165         226.46    23.99         1.654         27
                      M15_IND_ALL_CORE_COMBO_LDN_NY         LDN_NY       BASELINE      66         54.55          1.403        1.089         212.70    23.99         1.553         27
              M15_IND_ALL_CORE_COMBO_LDN_NY_FLAT15M         LDN_NY        FLAT15M      53         52.83          1.496        1.182         201.42    20.19         1.471         40

=== UNTOUCHED 12-MONTH HOLDOUT: DIRECTIONAL & WORST-TRADE RISK BREAKDOWN (TOP 15) ===
                                              Strategy    News_Policy  Net PnL (USD)  %Net PnL  Ann. Sharpe  Trades  Long Trades  Short Trades  Long PnL (USD)  Short PnL (USD)  Max DD (USD)  %Max DD  MaxGap(d)  Worst Trade Loss (% Acct)  Worst Trade Intra-DD (% Acct)
                   M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP       BASELINE         511.58    102.32        2.589     108           47            61           13.49           498.09         70.79    12.92         18                       6.87                          10.62
       M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_NO_NEWS_10M    NO_NEWS_10M         483.05     96.61        2.477     104           46            58           -1.15           484.20         78.52    12.92         18                       6.87                          10.62
    M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_NEWS_BLOCK_30M NEWS_BLOCK_30M         413.14     82.63        2.289      86           34            52          -33.68           446.82         78.52     8.51         18                       4.51                           5.58
   M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_NO_NEWS_10M    NO_NEWS_10M         409.72     81.94        1.132     301          136           165          -25.41           435.13        207.31    39.47          8                      16.70                          43.13
       M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M        FLAT15M         408.66     81.73        1.233     264          118           146          -18.32           426.98        189.77    25.91          8                      12.28                          31.71
               M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP       BASELINE         396.90     79.38        1.088     308          138           170          -45.93           442.83        207.31    39.47          8                      17.14                          44.25
    M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M     FP_NEWS10M         374.13     74.83        1.071     289          132           157           -5.74           379.87        175.46    30.67          8                      13.64                          35.23
        M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M     FP_NEWS10M         356.09     71.22        1.946      94           38            56          -93.71           449.80         96.06    14.54         18                       6.91                          10.68
M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_NEWS_BLOCK_30M NEWS_BLOCK_30M         288.92     57.78        0.839     263          119           144          -12.15           301.07        213.93    32.58          8                      14.76                          38.12
           M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M        FLAT15M         267.99     53.60        1.497      85           34            51         -149.90           417.89        111.03    14.54         18                       6.91                          10.68
             M15_TP_BASE_LONDON_OVERLAP_NEWS_BLOCK_30M NEWS_BLOCK_30M         247.73     49.55        2.000      67           28            39            7.65           240.08         56.00     7.74         18                       2.32                           6.07
                M15_TP_BASE_LONDON_OVERLAP_NO_NEWS_10M    NO_NEWS_10M         231.65     46.33        1.801      74           33            41           -1.97           233.62         56.00     8.17         18                       3.36                          10.28
                            M15_TP_BASE_LONDON_OVERLAP       BASELINE         230.43     46.09        1.781      76           33            43           -1.97           232.40         56.00     8.17         18                       3.36                          10.28
                 M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M     FP_NEWS10M         229.69     45.94        1.836      71           31            40          -16.01           245.70         56.00     8.56         18                       3.40                          10.42
              M15_IND_ALL_CORE_COMBO_LDN_NY_FP_NEWS10M     FP_NEWS10M         229.30     45.86        1.338      55           18            37          111.93           117.37        136.92    20.19         40                       5.29                           6.72

=== HIGH-FREQUENCY (>= 120 TRADES/YR) M15 ML-READINESS AUDIT ===
                                              Strategy    News_Policy  Dev_48M_Trades  Trades  Total_5Y_Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Max DD  MaxGap(d)
       M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M        FLAT15M             875     264             1139         53.03          1.217        1.233         408.66    25.91          8
    M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M     FP_NEWS10M             980     289             1269         52.25          1.176        1.071         374.13    30.67          8
   M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_NO_NEWS_10M    NO_NEWS_10M            1015     301             1316         52.16          1.176        1.132         409.72    39.47          8
               M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP       BASELINE            1046     308             1354         52.27          1.166        1.088         396.90    39.47          8
M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_NEWS_BLOCK_30M NEWS_BLOCK_30M             895     263             1158         51.33          1.140        0.839         288.92    32.58          8


[Plot Figure Rendered]


=== CELL 2 — 12M FROZEN HOLDOUT: FIXED-LOT (0.01/0.02/0.03) & DYNAMIC RISK (1.0/1.5/2.0%) ABLATIONS (TOP 24) ===
                                                      Strategy Sizing_Mode News_Policy  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Max DD  Avg Lot  Max Lot  MaxGap(d)
                 FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP  FIXED_0.01    BASELINE     108         66.67          1.764        2.589         511.58    12.92    0.010     0.01         18
                 FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP  FIXED_0.02    BASELINE     108         66.67          1.764        2.589        1023.09    25.36    0.020     0.02         18
                 FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP  FIXED_0.03    BASELINE     108         66.67          1.764        2.589        1534.74    37.35    0.030     0.03         18
           DYN_1.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP  DYN_1.0PCT    BASELINE     108         66.67          1.764        2.589         511.58    12.92    0.010     0.01         18
           DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP  DYN_1.5PCT    BASELINE     108         66.67          1.764        2.589         511.58    12.92    0.010     0.01         18
           DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP  DYN_2.0PCT    BASELINE     108         66.67          1.764        2.589         511.58    12.92    0.010     0.01         18
                    DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP  DYN_1.5PCT    BASELINE      76         53.95          1.659        1.824         236.39     8.17    0.010     0.02         18
         DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M  DYN_1.5PCT  FP_NEWS10M      71         52.11          1.747        1.880         235.65     8.56    0.010     0.02         18
                    DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP  DYN_2.0PCT    BASELINE      76         53.95          1.601        1.733         231.35     8.17    0.011     0.02         18
                          FIXED_002_M15_TP_BASE_LONDON_OVERLAP  FIXED_0.02    BASELINE      76         53.95          1.643        1.782         460.90    15.79    0.020     0.02         18
                          FIXED_003_M15_TP_BASE_LONDON_OVERLAP  FIXED_0.03    BASELINE      76         53.95          1.643        1.782         691.34    22.91    0.030     0.03         18
                          FIXED_001_M15_TP_BASE_LONDON_OVERLAP  FIXED_0.01    BASELINE      76         53.95          1.642        1.781         230.43     8.17    0.010     0.01         18
                    DYN_1.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP  DYN_1.0PCT    BASELINE      76         53.95          1.642        1.781         230.43     8.17    0.010     0.01         18
               FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M  FIXED_0.01  FP_NEWS10M      71         52.11          1.728        1.836         229.69     8.56    0.010     0.01         18
               FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M  FIXED_0.02  FP_NEWS10M      71         52.11          1.728        1.836         459.43    16.68    0.020     0.02         18
               FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M  FIXED_0.03  FP_NEWS10M      71         52.11          1.728        1.836         689.12    24.40    0.030     0.03         18
         DYN_1.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M  DYN_1.0PCT  FP_NEWS10M      71         52.11          1.728        1.836         229.69     8.56    0.010     0.01         18
         DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M  DYN_2.0PCT  FP_NEWS10M      71         52.11          1.674        1.783         230.61     8.56    0.011     0.02         18
      FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M  FIXED_0.01  FP_NEWS10M      94         59.57          1.605        1.946         356.09    14.54    0.010     0.01         18
      FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M  FIXED_0.02  FP_NEWS10M      94         59.57          1.605        1.946         712.17    28.20    0.020     0.02         18
      FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M  FIXED_0.03  FP_NEWS10M      94         59.57          1.605        1.946        1068.30    41.06    0.030     0.03         18
DYN_1.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M  DYN_1.0PCT  FP_NEWS10M      94         59.57          1.605        1.946         356.09    14.54    0.010     0.01         18
DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M  DYN_1.5PCT  FP_NEWS10M      94         59.57          1.605        1.946         356.09    14.54    0.010     0.01         18
DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M  DYN_2.0PCT  FP_NEWS10M      94         59.57          1.605        1.946         356.09    14.54    0.010     0.01         18

=== CELL 2 — FULL 5-YEAR: FIXED-LOT (0.01/0.02/0.03) & DYNAMIC RISK (1.0/1.5/2.0%) ABLATIONS (TOP 24) ===
                                                      Strategy Sizing_Mode News_Policy  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Max DD  Avg Lot  Max Lot  MaxGap(d)
DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M  DYN_2.0PCT  FP_NEWS10M     436         59.40          1.360        1.106         545.44    16.17    0.013     0.03         37
DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M  DYN_1.5PCT  FP_NEWS10M     436         59.40          1.393        1.132         539.35    12.60    0.011     0.02         37
      FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M  FIXED_0.01  FP_NEWS10M     436         59.40          1.399        1.124         531.25    12.23    0.010     0.01         37
      FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M  FIXED_0.02  FP_NEWS10M     436         59.40          1.399        1.124        1062.34    22.79    0.020     0.02         37
      FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M  FIXED_0.03  FP_NEWS10M     436         59.40          1.399        1.124        1593.60    32.00    0.030     0.03         37
DYN_1.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M  DYN_1.0PCT  FP_NEWS10M     436         59.40          1.399        1.124         531.25    12.23    0.010     0.01         37
               FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M  FIXED_0.01  FP_NEWS10M     317         49.84          1.404        0.932         295.08     9.36    0.010     0.01         44
               FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M  FIXED_0.02  FP_NEWS10M     317         49.84          1.404        0.932         590.16    18.05    0.020     0.02         44
               FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M  FIXED_0.03  FP_NEWS10M     317         49.84          1.404        0.932         885.27    26.15    0.030     0.03         44
           DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP  DYN_1.5PCT    BASELINE     502         60.56          1.355        1.140         594.52    22.33    0.010     0.02         37
                 FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP  FIXED_0.01    BASELINE     502         60.56          1.356        1.137         591.64    23.39    0.010     0.01         37
           DYN_1.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP  DYN_1.0PCT    BASELINE     502         60.56          1.356        1.137         591.64    23.39    0.010     0.01         37
                 FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP  FIXED_0.02    BASELINE     502         60.56          1.356        1.137        1183.06    45.59    0.020     0.02         37
                 FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP  FIXED_0.03    BASELINE     502         60.56          1.356        1.137        1774.72    66.69    0.030     0.03         37
                          FIXED_001_M15_TP_BASE_LONDON_OVERLAP  FIXED_0.01    BASELINE     347         49.86          1.317        0.813         268.23    13.29    0.010     0.01         44
                          FIXED_003_M15_TP_BASE_LONDON_OVERLAP  FIXED_0.03    BASELINE     347         49.86          1.317        0.813         804.68    37.10    0.030     0.03         44
                          FIXED_002_M15_TP_BASE_LONDON_OVERLAP  FIXED_0.02    BASELINE     347         49.86          1.317        0.813         536.43    25.62    0.020     0.02         44
         DYN_1.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M  DYN_1.0PCT  FP_NEWS10M     317         49.84          1.343        0.847         272.88    13.95    0.012     0.02         44
           DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP  DYN_2.0PCT    BASELINE     502         60.56          1.309        1.047         558.44    29.52    0.012     0.02         37
       DYN_1.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP  DYN_1.0PCT    BASELINE    1354         51.40          1.122        0.671         656.36    31.62    0.010     0.02         13
             FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP  FIXED_0.01    BASELINE    1354         51.40          1.120        0.658         643.07    32.30    0.010     0.01         13
             FIXED_003_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP  FIXED_0.03    BASELINE    1354         51.40          1.120        0.658        1929.13    63.16    0.030     0.03         13
             FIXED_002_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP  FIXED_0.02    BASELINE    1354         51.40          1.120        0.658        1285.93    50.98    0.020     0.02         13
                    DYN_1.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP  DYN_1.0PCT    BASELINE     347         49.86          1.261        0.713         239.34    19.22    0.012     0.02         44


[Plot Figure Rendered]
```
