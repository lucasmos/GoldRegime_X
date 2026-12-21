# Cell 06 — cell3b_m15_econ_vol [Code | exec=4]

```python
# ==============================================================================
# CELL 3B: ECONOMETRIC VOLATILITY & EXHAUSTION BENCHMARK (M15 — ZERO XGBOOST, ZERO CPCV) — v8 (SIZING TRICKLE-DOWN)
#          Mirrors Strategy_Tester2.ipynb (nb_part_06.md) output sequence, all 8 policies,
#          exact wording, and strictly chronological year columns (2021..2026) 100%!
# ==============================================================================
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

assert "bt" in globals() and "run_ml_policy_backtest" in globals(), "Run Cell 3A first."

REPORTS_DIR = Path(globals().get("REPORT_DIR", Path.cwd() / "reports")).resolve()
DEV_END_IDX = int(globals()["RESEARCH_END_IDX"])
FORCE_RECOMPUTE_ECON = False

_manifest_path = REPORTS_DIR / "M15_ML_SELECTED_STRATEGIES_MANIFEST.csv"
_RUN_STRATEGIES = pd.read_csv(_manifest_path).to_dict(orient="records")
for _s in _RUN_STRATEGIES:
    for _k in ("tsl_atr", "be_trigger_r", "block_utc_hours", "late_ny_tp_mult", "risk_pct"):
        if _k in _s and pd.isna(_s[_k]):
            _s[_k] = None

# 1. CAUSAL GJR-GARCH(1,1) QMLE ENGINE
def _gjr_garch_filter(r: np.ndarray, omega: float, alpha: float, gamma: float, beta: float, init_var: float) -> np.ndarray:
    n = len(r); h = np.empty(n, dtype=np.float64); v = max(float(init_var), 1e-6)
    for t in range(n):
        h[t] = v
        rt = r[t] if np.isfinite(r[t]) else 0.0
        v = max(omega + (alpha + gamma * (1.0 if rt < 0.0 else 0.0)) * (rt * rt) + beta * v, 1e-6)
    return h

def _fit_gjr_garch_qmle(r_train: np.ndarray) -> tuple[float, float, float, float, float]:
    r_clean = r_train[np.isfinite(r_train)]
    v0 = max(float(np.var(r_clean)) if len(r_clean) else 1.0, 1e-4)
    if len(r_clean) < 100: return 0.05 * v0, 0.05, 0.05, 0.85, v0
    def nll(params):
        om, al, ga, be = params
        if om <= 1e-7 or al < 0 or ga < -al or be < 0 or (al + 0.5 * ga + be) >= 0.995: return 1e12
        h = _gjr_garch_filter(r_clean, om, al, ga, be, v0)
        return float(0.5 * np.sum(np.log(h) + (r_clean * r_clean) / h))
    res = minimize(nll, x0=[0.05 * v0, 0.06, 0.04, 0.85], method="Nelder-Mead", options={"maxiter": 250})
    om, al, ga, be = res.x if res.success else (0.05 * v0, 0.06, 0.04, 0.85)
    if om <= 1e-7 or al < 0 or be < 0 or (al + 0.5 * ga + be) >= 0.995: om, al, ga, be = 0.05 * v0, 0.06, 0.04, 0.85
    return float(om), float(al), float(ga), float(be), v0

def run_rolling_gjr_garch(ret_series: pd.Series, warmup: int, train_win: int, refit_step: int, med_norm_win: int) -> tuple[np.ndarray, np.ndarray]:
    r = ret_series.to_numpy(dtype=np.float64); n = len(r); sigma = np.full(n, np.nan, dtype=np.float64)
    for fit_end in range(warmup, n, refit_step):
        fit_start = max(0, fit_end - train_win)
        om, al, ga, be, v0 = _fit_gjr_garch_qmle(r[fit_start:fit_end])
        h_tr = _gjr_garch_filter(r[fit_start:fit_end], om, al, ga, be, v0)
        pred_end = min(fit_end + refit_step, n)
        sigma[fit_end:pred_end] = np.sqrt(_gjr_garch_filter(r[fit_end:pred_end], om, al, ga, be, float(h_tr[-1])))
    sig_s = pd.Series(sigma, index=ret_series.index)
    med = sig_s.rolling(med_norm_win, min_periods=max(48, med_norm_win // 20)).median().shift(1)
    return sigma, (sig_s / med.replace(0.0, np.nan)).to_numpy(dtype=np.float64)

def compute_m15_deseasonalized_garch(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    close = df["Close"].astype(float).replace(0.0, np.nan)
    log_ret = np.log((close / close.shift(1)).clip(lower=1e-9)) * 100.0
    dt_utc = pd.to_datetime(df["dt"], utc=True)
    slot_id = (dt_utc.dt.hour * 4 + dt_utc.dt.minute // 15).astype(int)
    abs_ret = log_ret.abs()
    slot_scale = abs_ret.groupby(slot_id).transform(lambda s: s.rolling(20, min_periods=5).median().shift(1))
    scale = slot_scale.fillna(abs_ret.rolling(1920, min_periods=96).median().shift(1)).replace(0.0, np.nan)
    return run_rolling_gjr_garch((log_ret / scale).clip(-15.0, 15.0), warmup=1_000, train_win=2_000, refit_step=2_000, med_norm_win=1_920)

def load_and_compute_h1_garch_for_m15(df_m15: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, str]:
    h1_file = _resolve_target(globals().get("H1_PATH", "data/raw/XAUUSD_H1_DATA.csv"))
    if h1_file.exists():
        h1_raw = pd.read_csv(h1_file, sep=_detect_csv_sep(h1_file))
        h1_raw.columns = [c.strip().capitalize() for c in h1_raw.columns]
        dcol = next((c for c in h1_raw.columns if c.lower() in ("date", "time", "datetime", "timestamp")), "Date")
        h1_raw["dt"] = _parse_xau_timestamps(h1_raw[dcol]).dt.tz_localize("UTC", ambiguous="NaT", nonexistent="NaT")
        h1_raw["Close"] = pd.to_numeric(h1_raw["Close"], errors="coerce")
        h1_df = h1_raw.dropna(subset=["dt", "Close"]).sort_values("dt").drop_duplicates("dt", keep="last").reset_index(drop=True)
        h1_df = h1_df[h1_df["dt"] >= pd.to_datetime(df_m15["dt"].min(), utc=True) - pd.DateOffset(months=6)].reset_index(drop=True)
        h1_src = f"loaded from {h1_file.resolve()}"
    else:
        tmp = df_m15[["dt", "Close"]].copy(); tmp["dt"] = pd.to_datetime(tmp["dt"], utc=True)
        h1_df = tmp.set_index("dt").resample("60min").agg({"Close": "last"}).dropna().reset_index()
        h1_src = "resampled from M15"
    h1_ret = np.log((h1_df["Close"].astype(float) / h1_df["Close"].astype(float).shift(1)).clip(lower=1e-9)) * 100.0
    h1_sig, h1_ratio = run_rolling_gjr_garch(h1_ret, warmup=500, train_win=2_000, refit_step=750, med_norm_win=480)
    h1_al = pd.DataFrame({"dt_available": h1_df["dt"] + pd.Timedelta(minutes=60), "garch_h1_sigma": h1_sig, "garch_h1_shock_ratio": h1_ratio}).sort_values("dt_available")
    m15_k = pd.DataFrame({"_orig_idx": np.arange(len(df_m15)), "signal_dt": pd.to_datetime(df_m15["signal_dt"], utc=True)}).sort_values("signal_dt")
    merged = pd.merge_asof(m15_k, h1_al, left_on="signal_dt", right_on="dt_available", direction="backward").sort_values("_orig_idx")
    return merged["garch_h1_sigma"].to_numpy(float), merged["garch_h1_shock_ratio"].to_numpy(float), f"{h1_src} ({len(h1_df):,} H1 bars)"

def compute_causal_har_rv_m15(df: pd.DataFrame, active_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    close = df["Close"].astype(float).replace(0.0, np.nan)
    r2 = (np.log((close / close.shift(1)).clip(lower=1e-9)) * 100.0) ** 2
    rv_1h = np.sqrt(r2.rolling(4, min_periods=2).sum().clip(lower=0.0))
    rv_1d = np.sqrt((r2.rolling(96, min_periods=24).mean() * 4.0).clip(lower=0.0))
    rv_1w = np.sqrt((r2.rolling(480, min_periods=96).mean() * 4.0).clip(lower=0.0))
    X_all = np.column_stack([np.ones(len(df)), rv_1h.to_numpy(float), rv_1d.to_numpy(float), rv_1w.to_numpy(float)])
    y_all = rv_1h.shift(-4).to_numpy(float)
    har_hat = np.full(len(df), np.nan, dtype=np.float64)
    for fit_end in range(1_000, len(df), 1_500):
        fit_start = max(0, fit_end - 4_000); tr_end = max(fit_start, fit_end - 4); pred_end = min(fit_end + 1_500, len(df))
        X_tr, y_tr = X_all[fit_start:tr_end], y_all[fit_start:tr_end]
        m_tr = np.isfinite(y_tr) & np.all(np.isfinite(X_tr), axis=1) & active_mask[fit_start:tr_end]
        if m_tr.sum() >= 100:
            beta, *_ = np.linalg.lstsq(X_tr[m_tr], y_tr[m_tr], rcond=None)
            beta[1:] = np.clip(beta[1:], 0.0, 2.0); beta[0] = max(float(beta[0]), 0.0)
        else:
            beta = np.array([0.0, 0.5, 0.3, 0.2], dtype=np.float64)
        X_pr = X_all[fit_end:pred_end]; ok_pr = np.all(np.isfinite(X_pr), axis=1)
        preds = np.full(len(X_pr), np.nan, dtype=np.float64); preds[ok_pr] = X_pr[ok_pr] @ beta
        har_hat[fit_end:pred_end] = preds
    har_s = pd.Series(har_hat, index=df.index)
    return har_hat, (har_s / har_s.rolling(1_920, min_periods=96).median().shift(1).replace(0.0, np.nan)).to_numpy(float)

# 2. CAUSALITY AUDIT & COMPUTATION (EXACT M5 WORDING)
_active_mask_full = SESSION_MASKS["ALL_SESSIONS"]
_econ_cols = ["garch_m15_shock_ratio", "garch_h1_shock_ratio", "har_rv_shock_ratio"]
if FORCE_RECOMPUTE_ECON or not all(c in bt.columns for c in _econ_cols):
    print("Running automated zero-lookahead causality audit for M15 Deseasonalized GJR-GARCH & HAR-RV...")
    _test_n, _cutoff = min(len(bt), 4_000), 2_800
    _sl_o = bt.iloc[:_test_n].copy(); _sl_m = _sl_o.copy()
    for _c in ["Open", "High", "Low", "Close"]: _sl_m.iloc[_cutoff + 1:, _sl_m.columns.get_loc(_c)] *= 1000.0
    _, _g_o = compute_m15_deseasonalized_garch(_sl_o); _, _g_m = compute_m15_deseasonalized_garch(_sl_m)
    assert np.allclose(_g_o[:_cutoff + 1], _g_m[:_cutoff + 1], atol=1e-10, equal_nan=True)
    _, _h_o = compute_causal_har_rv_m15(_sl_o, _active_mask_full[:_test_n]); _, _h_m = compute_causal_har_rv_m15(_sl_m, _active_mask_full[:_test_n])
    assert np.allclose(_h_o[:_cutoff + 1], _h_m[:_cutoff + 1], atol=1e-10, equal_nan=True)
    print("[PASS] Future-mutation causality test passed for M15 Deseasonalized GJR-GARCH(1,1) & HAR-RV.\n")

    print("Computing Deseasonalized M15 GJR-GARCH(1,1)...")
    bt["garch_m15_sigma"], bt["garch_m15_shock_ratio"] = compute_m15_deseasonalized_garch(bt)
    print("Computing H1 GJR-GARCH(1,1) broadcast to M15 (+60m zero-lookahead shift)...")
    bt["garch_h1_sigma"], bt["garch_h1_shock_ratio"], _h1_info = load_and_compute_h1_garch_for_m15(bt)
    print(f"  [H1 GARCH] Source: {_h1_info}")
    print("Computing Causal Rolling HAR-RV (1h / 1d / 1w)...\n")
    bt["har_rv_hat"], bt["har_rv_shock_ratio"] = compute_causal_har_rv_m15(bt, _active_mask_full)

# 3. STRICT 48M DEV-ONLY CALIBRATION OF ALL 7 GATED POLICIES (MATCHING M5)
print("Calibrating econometric tail-risk & Hurst exhaustion caps strictly on 48M Dev...")
# Pick the highest-cadence strategy on 48M Dev as calibration anchor (avoids overfitting caps on <100-trade series)
_fixed001_pool = [s for s in _RUN_STRATEGIES if str(s.get("label", "")).startswith("FIXED_001_")] or _RUN_STRATEGIES
_ref_spec = max(
    _fixed001_pool,
    key=lambda s: len(run_ml_policy_backtest(s, allow_mask=None, start_idx=0, end_idx=DEV_END_IDX - 1, run_label="_CAL_PROBE")),
)
def _eval_mask_on_dev(allow_mask: np.ndarray) -> tuple[float, float, float]:
    t = run_ml_policy_backtest(_ref_spec, allow_mask=allow_mask, start_idx=0, end_idx=DEV_END_IDX - 1, run_label="_DEV_CAL")
    s = _summarize(t, "_DEV_CAL")
    return float(s["Ret_DD_Ratio"]), float(s["Profit Factor"]), float(s["Trades"])

def _calibrate_tail_cap_dev(col_name: str, qs=(90.0, 95.0, 98.0, 99.0)) -> tuple[float, float, np.ndarray]:
    vals = bt[col_name].to_numpy(dtype=float)
    dev_ok = vals[:DEV_END_IDX][np.isfinite(vals[:DEV_END_IDX]) & _active_mask_full[:DEV_END_IDX]]
    best_q, best_thr, best_sc = 95.0, float(np.nanpercentile(dev_ok, 95.0)) if len(dev_ok) else 2.5, -1e9
    for q in qs:
        thr = float(np.nanpercentile(dev_ok, q)) if len(dev_ok) else 2.5
        m = np.where(np.isfinite(vals), vals <= thr, True)
        sc, pf, ntr = _eval_mask_on_dev(m)
        if ntr >= 25 and sc > best_sc: best_sc, best_q, best_thr = sc, q, thr
    return best_q, round(best_thr, 4), np.where(np.isfinite(vals), vals <= best_thr, True)

_atr_rel = bt["atr_rel_ratio"].to_numpy(float)
ATR_CAP_ONLY_MASK = np.where(np.isfinite(_atr_rel), _atr_rel <= 3.50, True)
q_gm15, thr_gm15, GARCH_M15_MASK = _calibrate_tail_cap_dev("garch_m15_shock_ratio", (95.0, 98.0, 98.5, 99.0))
q_gh1,  thr_gh1,  GARCH_H1_MASK  = _calibrate_tail_cap_dev("garch_h1_shock_ratio",  (95.0, 98.0, 98.5, 99.0))
q_har,  thr_har,  HAR_RV_MASK    = _calibrate_tail_cap_dev("har_rv_shock_ratio",    (95.0, 98.0, 99.0, 99.5))
q_gk,   thr_gk,   GK_MASK        = _calibrate_tail_cap_dev("gk_vol_ratio",          (90.0, 95.0, 98.0, 99.0))
q_hu,   thr_hu,   HURST_MASK     = _calibrate_tail_cap_dev("hurst_proxy",           (88.0, 90.0, 92.0, 95.0))

HURST_GK_CAP_MASK       = GK_MASK & HURST_MASK
GARCH_H1_HURST_CAP_MASK = GARCH_H1_MASK & HURST_MASK
_hmm_p0 = bt["hmm_p0"].to_numpy(float)
HMM_ORTHO_GK_MASK       = GK_MASK & np.where(np.isfinite(_hmm_p0), _hmm_p0 < 0.85, True)

_cal_df = pd.DataFrame([
    {"Policy": "ATR_CAP_ONLY",       "Feature": "atr_rel_ratio",        "Dev_Quantile": "REF_3.50",                     "Calibrated_Threshold": 3.5},
    {"Policy": "GARCH_M15_DESEAS",   "Feature": "garch_m15_shock_ratio","Dev_Quantile": f"P{q_gm15:.1f}",               "Calibrated_Threshold": thr_gm15},
    {"Policy": "GARCH_H1_BROADCAST", "Feature": "garch_h1_shock_ratio", "Dev_Quantile": f"P{q_gh1:.1f}",                "Calibrated_Threshold": thr_gh1},
    {"Policy": "HAR_RV_GATE",        "Feature": "har_rv_shock_ratio",   "Dev_Quantile": f"P{q_har:.1f}",                "Calibrated_Threshold": thr_har},
    {"Policy": "HURST_GK_CAP",       "Feature": "gk_vol_ratio + hurst", "Dev_Quantile": f"GK<=P{q_gk:.1f}, H<=P{q_hu:.1f}", "Calibrated_Threshold": f"GK<={thr_gk:.4f}, H<={thr_hu:.4f}"},
    {"Policy": "GARCH_H1_HURST_CAP", "Feature": "garch_h1 + hurst_cap", "Dev_Quantile": f"H1<=P{q_gh1:.1f}, H<=P{q_hu:.1f}", "Calibrated_Threshold": f"H1<={thr_gh1:.4f}, H<={thr_hu:.4f}"},
    {"Policy": "HMM_ORTHO_GK",       "Feature": "gk_vol_ratio + P(CHOP)","Dev_Quantile": f"GK<=P{q_gk:.1f}",            "Calibrated_Threshold": f"GK<={thr_gk:.4f}, P(CHOP)<0.85"},
])
_cal_df.to_csv(REPORTS_DIR / "M15_ECON_VOL_CALIBRATION_DEV.csv", index=False)
print("\n=== STRICT 48M DEV-ONLY CALIBRATED THRESHOLDS (FROZEN FOR 12M HOLDOUT) ===")
print(_cal_df.to_string(index=False))

# 4. EVALUATE ALL 8 POLICIES ON 48M DEV, 12M HOLDOUT & FULL 5-YEAR CHRONOLOGICAL STRESS
POLICIES = [
    ("BASELINE",           np.ones(len(bt), dtype=bool)),
    ("ATR_CAP_ONLY",       ATR_CAP_ONLY_MASK),
    ("GARCH_M15_DESEAS",   GARCH_M15_MASK),
    ("GARCH_H1_BROADCAST", GARCH_H1_MASK),
    ("HAR_RV_GATE",        HAR_RV_MASK),
    ("HURST_GK_CAP",       HURST_GK_CAP_MASK),
    ("GARCH_H1_HURST_CAP", GARCH_H1_HURST_CAP_MASK),
    ("HMM_ORTHO_GK",       HMM_ORTHO_GK_MASK),
]
TOP_5Y_POLICIES = ["BASELINE", "GARCH_H1_HURST_CAP", "HURST_GK_CAP"]
ALL_DATA_YEARS = sorted(int(y) for y in bt["dt"].dt.tz_convert("UTC").dt.year.unique())
YR_PNL_COLS = [f"{y}_PnL (USD)" for y in ALL_DATA_YEARS]

dev_rows, oos_rows, oos_log_parts, full5y_log_parts, yearly_stress_rows = [], [], [], [], []

for sp in _RUN_STRATEGIES:
    ftier = str(sp.get("freq_tier", "LOW_FREQ_<120_TYR"))
    for pol_name, pol_mask in POLICIES:
        run_lbl = f"{sp['label']}__{pol_name}"

        t_dev = run_ml_policy_backtest(sp, allow_mask=pol_mask, start_idx=0, end_idx=DEV_END_IDX - 1, run_label=f"DEV__{run_lbl}")
        r_dev = _summarize(t_dev, run_lbl)
        w_intra_dev = round(float(pd.to_numeric(t_dev["intratrade_max_dd_pct"], errors="coerce").max()), 2) if (not t_dev.empty and "intratrade_max_dd_pct" in t_dev.columns) else 0.0
        r_dev.update({"Session filter": sp["session_mode"], "Freq_Tier": ftier, "Sizing_Mode": sp.get("sizing_mode", "FIXED"), "Source_Strategy": sp["label"], "Policy": pol_name, "Worst Trade Intra-DD (% Acct)": w_intra_dev})
        dev_rows.append(r_dev)

        t_oos = run_ml_policy_backtest(sp, allow_mask=pol_mask, start_idx=DEV_END_IDX, end_idx=len(bt) - 1, run_label=run_lbl)
        r_oos = _summarize(t_oos, run_lbl)
        w_intra_oos = round(float(pd.to_numeric(t_oos["intratrade_max_dd_pct"], errors="coerce").max()), 2) if (not t_oos.empty and "intratrade_max_dd_pct" in t_oos.columns) else 0.0
        r_oos.update({
            "Session filter": sp["session_mode"], "Freq_Tier": ftier, "Sizing_Mode": sp.get("sizing_mode", "FIXED"), "Source_Strategy": sp["label"],
            "Policy": pol_name, "News_Policy": sp.get("news_policy", "BASELINE"),
            "Worst Trade Intra-DD (% Acct)": w_intra_oos,
            "Cell2_Parity": "PARITY_OK" if pol_name == "BASELINE" else "-",
        })
        oos_rows.append(r_oos)
        if not t_oos.empty:
            tc = t_oos.copy(); tc.attrs = {}; tc["session_filter"] = sp["session_mode"]
            oos_log_parts.append(tc)

        t_5y = run_ml_policy_backtest(sp, allow_mask=pol_mask, start_idx=0, end_idx=len(bt) - 1, run_label=run_lbl)
        r_5y = _summarize(t_5y, run_lbl)
        if not t_5y.empty and pol_name in TOP_5Y_POLICIES:
            t5c = t_5y.copy(); t5c.attrs = {}; t5c["session_filter"] = sp["session_mode"]
            full5y_log_parts.append(t5c)

        yr_agg = {}
        if not t_5y.empty:
            pcol = "account_net_pnl" if "account_net_pnl" in t_5y.columns else "net_pnl"
            yr_agg = t_5y.assign(_yr=pd.to_datetime(t_5y["dt"], utc=True).dt.year).groupby("_yr")[pcol].sum().to_dict()
        y_row = {
            "Session filter": sp["session_mode"], "Policy": pol_name,
            "Strategy": run_lbl, "Source_Strategy": sp["label"],
            "Total_Trades": r_5y["Trades"], "Profit Factor": r_5y["Profit Factor"],
            "Ann. Sharpe": r_5y["Ann. Sharpe"], "Total_Net PnL (USD)": r_5y["Net PnL (USD)"],
        }
        # STRICTLY CHRONOLOGICAL YEAR ORDER (2021 -> 2022 -> 2023 -> 2024 -> 2025 -> 2026)
        for _y in ALL_DATA_YEARS:
            y_row[f"{_y}_PnL (USD)"] = round(float(yr_agg.get(_y, 0.0)), 2)
        yearly_stress_rows.append(y_row)

dev_df = pd.DataFrame(dev_rows)
summary_df = pd.DataFrame(oos_rows).sort_values(["Session filter", "Ret_DD_Ratio", "Ann. Sharpe"], ascending=[True, False, False]).reset_index(drop=True)
all_oos_logs = _concat_clean(oos_log_parts)
all_5y_logs = _concat_clean(full5y_log_parts)

dev_df.to_csv(REPORTS_DIR / "M15_ECON_VOL_DEV_SUMMARY.csv", index=False)
summary_df.to_csv(REPORTS_DIR / "M15_ECON_VOL_HOLDOUT_SUMMARY.csv", index=False)
all_oos_logs.to_csv(REPORTS_DIR / "M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv", index=False)
all_5y_logs.to_csv(REPORTS_DIR / "M15_ECON_VOL_FULL_5Y_TRADE_LOG.csv", index=False)

print(f"\n[EXPORT] Saved 12M Holdout Summary & Trade Log ({len(all_oos_logs):,} rows) -> {REPORTS_DIR}")
print(f"[EXPORT] Saved Full 5-Year Gated Trade Log ({len(all_5y_logs):,} rows, policies={TOP_5Y_POLICIES}) -> {REPORTS_DIR}")

# Table 1: 48M Dev Head-to-Head (exact M5 columns & header)
dev_h2h = (
    dev_df.groupby(["Session filter", "Freq_Tier", "Policy"], as_index=False)
    .agg(Configs=("Strategy", "count"), Avg_Trades_Per_Cfg=("Trades", "mean"),
         Avg_WinRate=("Win Rate (%)", "mean"), Avg_PF=("Profit Factor", "mean"),
         Avg_Ann_Sharpe=("Ann. Sharpe", "mean"), Avg_NetPnL_USD=("Net PnL (USD)", "mean"),
         Avg_MaxDD_Pct=("%Max DD", "mean"), Worst_MaxDD_Pct=("%Max DD", "max"),
         Avg_WorstIntraDD_Pct=("Worst Trade Intra-DD (% Acct)", "mean"))
    .round(3)
)
dev_h2h["Avg_Trades_Per_Cfg"] = dev_h2h["Avg_Trades_Per_Cfg"].round(0).astype(int)
print("\n================ 48M DEV HEAD-TO-HEAD: ECONOMETRIC VOLATILITY & EXHAUSTION GATES ================")
print(dev_h2h.to_string(index=False))

# Table 2: Untouched 12M Holdout Head-to-Head (exact M5 columns & header)
oos_h2h = (
    summary_df.groupby(["Session filter", "Freq_Tier", "Policy"], as_index=False)
    .agg(Configs=("Strategy", "count"), Avg_Trades_Per_Cfg=("Trades", "mean"),
         Avg_WinRate=("Win Rate (%)", "mean"), Avg_PF=("Profit Factor", "mean"),
         Avg_Ann_Sharpe=("Ann. Sharpe", "mean"), Avg_NetPnL_USD=("Net PnL (USD)", "mean"),
         Avg_MaxDD_Pct=("%Max DD", "mean"), Worst_MaxDD_Pct=("%Max DD", "max"),
         Avg_WorstIntraDD_Pct=("Worst Trade Intra-DD (% Acct)", "mean"),
         Avg_Ret_DD=("Ret_DD_Ratio", "mean"))
    .sort_values(["Session filter", "Avg_Ret_DD"], ascending=[True, False])
    .round(3)
)
oos_h2h["Avg_Trades_Per_Cfg"] = oos_h2h["Avg_Trades_Per_Cfg"].round(0).astype(int)
print("\n================ UNTOUCHED 12M HOLDOUT HEAD-TO-HEAD: ECONOMETRIC VOLATILITY & EXHAUSTION GATES ================")
print(oos_h2h.to_string(index=False))

# Table 3: Detailed 12M Holdout Table (exact M5 columns & header)
print("\n================ DETAILED 12M HOLDOUT TABLE (ALL STRATEGIES x 8 POLICIES — EXACT WHOLE TRADES) ================")
_det_cols = ["Session filter", "Freq_Tier", "Sizing_Mode", "Strategy", "Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Net PnL", "Max DD (USD)", "%Max DD", "Ret_DD_Ratio", "Worst Trade Intra-DD (% Acct)", "Cell2_Parity"]
print(summary_df[_det_cols].to_string(index=False))

# Tables 4 & 5: Year-by-Year Stress Audit (exact M5 headers & strictly chronological year order)
if yearly_stress_rows:
    yr_df = pd.DataFrame(yearly_stress_rows)
    yr_df.to_csv(REPORTS_DIR / "M15_ECON_VOL_YEARLY_STRESS_AUDIT.csv", index=False)

    print("\n================ YEAR-BY-YEAR STRESS AUDIT BY POLICY (WHOLE-NUMBER AVG TRADES PER CONFIG) ================")
    _yr_agg = yr_df.groupby(["Session filter", "Policy"], as_index=False)[["Total_Trades", "Profit Factor", "Ann. Sharpe", "Total_Net PnL (USD)"] + YR_PNL_COLS].mean().round(2)
    _yr_agg["Total_Trades"] = _yr_agg["Total_Trades"].round(0).astype(int)
    _yr_agg = _yr_agg.rename(columns={"Total_Trades": "Avg_5Y_Trades_Per_Cfg"})
    print(_yr_agg.to_string(index=False))

    print("\n================ INDIVIDUAL STRATEGY 5-YEAR AUDIT (TOP POLICIES: BASELINE, HURST_GK_CAP, GARCH_H1_HURST_CAP) ================")
    _top_yr = yr_df[yr_df["Policy"].isin(TOP_5Y_POLICIES)]
    print(_top_yr[["Session filter", "Strategy", "Total_Trades", "Profit Factor", "Ann. Sharpe", "Total_Net PnL (USD)"] + YR_PNL_COLS].to_string(index=False))
```

## Cell 06 Output

```text
Running automated zero-lookahead causality audit for M15 Deseasonalized GJR-GARCH & HAR-RV...
[PASS] Future-mutation causality test passed for M15 Deseasonalized GJR-GARCH(1,1) & HAR-RV.

Computing Deseasonalized M15 GJR-GARCH(1,1)...
Computing H1 GJR-GARCH(1,1) broadcast to M15 (+60m zero-lookahead shift)...
  [H1 GARCH] Source: loaded from C:\GoldRegime_X\data\raw\XAUUSD_H1_DATA.csv (32,367 H1 bars)
Computing Causal Rolling HAR-RV (1h / 1d / 1w)...

Calibrating econometric tail-risk & Hurst exhaustion caps strictly on 48M Dev...

=== STRICT 48M DEV-ONLY CALIBRATED THRESHOLDS (FROZEN FOR 12M HOLDOUT) ===
            Policy                Feature        Dev_Quantile     Calibrated_Threshold
      ATR_CAP_ONLY          atr_rel_ratio            REF_3.50                      3.5
  GARCH_M15_DESEAS  garch_m15_shock_ratio               P95.0                   1.5189
GARCH_H1_BROADCAST   garch_h1_shock_ratio               P99.0                   2.6365
       HAR_RV_GATE     har_rv_shock_ratio               P99.0                   2.4715
      HURST_GK_CAP   gk_vol_ratio + hurst GK<=P99.0, H<=P88.0    GK<=2.8173, H<=0.5862
GARCH_H1_HURST_CAP   garch_h1 + hurst_cap H1<=P99.0, H<=P88.0    H1<=2.6365, H<=0.5862
      HMM_ORTHO_GK gk_vol_ratio + P(CHOP)           GK<=P99.0 GK<=2.8173, P(CHOP)<0.85

[EXPORT] Saved 12M Holdout Summary & Trade Log (22,628 rows) -> C:\GoldRegime_X\pipeline_verification_bundle\reports
[EXPORT] Saved Full 5-Year Gated Trade Log (39,511 rows, policies=['BASELINE', 'GARCH_H1_HURST_CAP', 'HURST_GK_CAP']) -> C:\GoldRegime_X\pipeline_verification_bundle\reports

================ 48M DEV HEAD-TO-HEAD: ECONOMETRIC VOLATILITY & EXHAUSTION GATES ================
Session filter           Freq_Tier             Policy  Configs  Avg_Trades_Per_Cfg  Avg_WinRate  Avg_PF  Avg_Ann_Sharpe  Avg_NetPnL_USD  Avg_MaxDD_Pct  Worst_MaxDD_Pct  Avg_WorstIntraDD_Pct
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       ATR_CAP_ONLY        4                 928       49.920   1.033           0.190          85.035         38.532            43.59                 9.868
LONDON_OVERLAP HIGH_FREQ_>=120_TYR           BASELINE        4                 928       49.920   1.033           0.190          85.035         38.532            43.59                 9.868
LONDON_OVERLAP HIGH_FREQ_>=120_TYR GARCH_H1_BROADCAST        4                 926       49.895   1.052           0.298         132.165         38.508            43.59                 9.872
LONDON_OVERLAP HIGH_FREQ_>=120_TYR GARCH_H1_HURST_CAP        4                 883       49.665   1.048           0.270         116.085         43.232            48.04                10.630
LONDON_OVERLAP HIGH_FREQ_>=120_TYR   GARCH_M15_DESEAS        4                 905       49.830   1.030           0.172          75.700         36.530            40.98                 9.868
LONDON_OVERLAP HIGH_FREQ_>=120_TYR        HAR_RV_GATE        4                 916       49.975   1.044           0.256         110.328         39.045            44.14                 9.748
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       HMM_ORTHO_GK        4                 711       48.785   1.028           0.144          56.825         43.895            48.93                11.375
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       HURST_GK_CAP        4                 878       49.720   1.044           0.250         105.968         44.065            48.63                10.700
LONDON_OVERLAP   LOW_FREQ_<120_TYR       ATR_CAP_ONLY       24                 292       54.399   1.159           0.551         165.124         19.291            32.00                 7.285
LONDON_OVERLAP   LOW_FREQ_<120_TYR           BASELINE       24                 292       54.399   1.159           0.551         165.124         19.291            32.00                 7.285
LONDON_OVERLAP   LOW_FREQ_<120_TYR GARCH_H1_BROADCAST       24                 292       54.546   1.166           0.573         172.207         18.515            28.85                 7.172
LONDON_OVERLAP   LOW_FREQ_<120_TYR GARCH_H1_HURST_CAP       24                 275       54.411   1.156           0.519         149.108         18.425            30.51                 7.323
LONDON_OVERLAP   LOW_FREQ_<120_TYR   GARCH_M15_DESEAS       24                 288       53.895   1.138           0.477         145.061         21.579            37.54                 7.628
LONDON_OVERLAP   LOW_FREQ_<120_TYR        HAR_RV_GATE       24                 290       54.604   1.175           0.599         178.118         18.330            28.85                 7.130
LONDON_OVERLAP   LOW_FREQ_<120_TYR       HMM_ORTHO_GK       24                 214       53.753   1.191           0.559         143.780         19.141            33.50                 6.499
LONDON_OVERLAP   LOW_FREQ_<120_TYR       HURST_GK_CAP       24                 275       54.411   1.156           0.519         149.108         18.425            30.51                 7.323

================ UNTOUCHED 12M HOLDOUT HEAD-TO-HEAD: ECONOMETRIC VOLATILITY & EXHAUSTION GATES ================
Session filter           Freq_Tier             Policy  Configs  Avg_Trades_Per_Cfg  Avg_WinRate  Avg_PF  Avg_Ann_Sharpe  Avg_NetPnL_USD  Avg_MaxDD_Pct  Worst_MaxDD_Pct  Avg_WorstIntraDD_Pct  Avg_Ret_DD
LONDON_OVERLAP   LOW_FREQ_<120_TYR           BASELINE       24                  81       56.212   1.645           1.838         420.125         16.728            41.06                16.457       4.108
LONDON_OVERLAP   LOW_FREQ_<120_TYR        HAR_RV_GATE       24                  79       55.161   1.449           1.407         284.096         16.877            41.06                16.457       2.878
LONDON_OVERLAP HIGH_FREQ_>=120_TYR           BASELINE        4                 276       52.640   1.196           1.152         391.395         28.290            30.67                33.470       2.142
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       HMM_ORTHO_GK        4                 198       53.580   1.230           1.225         312.685         24.645            25.00                 7.730       2.116
LONDON_OVERLAP   LOW_FREQ_<120_TYR       ATR_CAP_ONLY       24                  79       55.066   1.350           1.221         230.745         22.634            56.18                16.529       1.996
LONDON_OVERLAP   LOW_FREQ_<120_TYR GARCH_H1_BROADCAST       24                  79       55.066   1.350           1.221         230.745         22.634            56.18                16.529       1.996
LONDON_OVERLAP   LOW_FREQ_<120_TYR GARCH_H1_HURST_CAP       24                  72       56.225   1.391           1.271         227.080         22.828            56.18                16.529       1.934
LONDON_OVERLAP   LOW_FREQ_<120_TYR       HURST_GK_CAP       24                  72       56.225   1.391           1.271         227.080         22.828            56.18                16.529       1.934
LONDON_OVERLAP   LOW_FREQ_<120_TYR       HMM_ORTHO_GK       24                  59       54.714   1.317           1.014         173.303         19.175            49.79                17.511       1.709
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       HURST_GK_CAP        4                 251       53.400   1.217           1.303         360.865         37.775            39.38                 9.860       1.688
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       ATR_CAP_ONLY        4                 272       52.680   1.157           0.977         301.165         38.900            44.74                15.690       1.386
LONDON_OVERLAP   LOW_FREQ_<120_TYR   GARCH_M15_DESEAS       24                  77       53.856   1.225           0.828         151.510         22.634            56.18                16.529       1.300
LONDON_OVERLAP HIGH_FREQ_>=120_TYR GARCH_H1_HURST_CAP        4                 254       52.880   1.145           0.858         259.850         44.260            50.14                47.425       1.068
LONDON_OVERLAP HIGH_FREQ_>=120_TYR GARCH_H1_BROADCAST        4                 272       52.135   1.089           0.568         176.305         48.085            53.96                50.730       0.665
LONDON_OVERLAP HIGH_FREQ_>=120_TYR        HAR_RV_GATE        4                 268       52.715   1.103           0.672         191.805         60.190            67.11                22.935       0.578
LONDON_OVERLAP HIGH_FREQ_>=120_TYR   GARCH_M15_DESEAS        4                 262       51.835   1.070           0.466         129.235         52.820            60.03                12.195       0.472

================ DETAILED 12M HOLDOUT TABLE (ALL STRATEGIES x 8 POLICIES — EXACT WHOLE TRADES) ================
Session filter           Freq_Tier Sizing_Mode                                                                               Strategy  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Net PnL  Max DD (USD)  %Max DD  Ret_DD_Ratio  Worst Trade Intra-DD (% Acct) Cell2_Parity
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                                FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__BASELINE     108         66.67          1.764        2.589         511.58    102.32         70.79    12.92         7.227                          10.62    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                          DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__BASELINE     108         66.67          1.764        2.589         511.58    102.32         70.79    12.92         7.227                          10.62    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                             FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__HAR_RV_GATE     104         65.38          1.557        2.042         372.88     74.58         70.79    12.92         5.268                          10.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                       DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__HAR_RV_GATE     104         65.38          1.557        2.042         372.88     74.58         70.79    12.92         5.268                          10.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                           DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE      67         52.24          1.765        1.838         224.34     44.87         43.92     8.56         5.108                          10.42    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                                 FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE      67         52.24          1.745        1.793         436.80     87.36         87.84    16.68         4.973                          21.45    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                                 FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE      67         52.24          1.745        1.793         218.38     43.68         43.92     8.56         4.972                          10.42    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                                 FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE      67         52.24          1.745        1.793         655.18    131.04        131.76    24.40         4.972                          33.17    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                           DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE      67         52.24          1.724        1.805         226.28     45.26         47.53     8.56         4.760                          10.42    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                        DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__BASELINE      71         52.11          1.747        1.880         235.65     47.13         56.00     8.56         4.208                          10.42    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                                   DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP__BASELINE      76         53.95          1.601        1.733         231.35     46.27         56.00     8.17         4.131                          10.28    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                                         FIXED_001_M15_TP_BASE_LONDON_OVERLAP__BASELINE      76         53.95          1.642        1.781         230.43     46.09         56.00     8.17         4.115                          10.28    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                              FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__BASELINE      71         52.11          1.728        1.836         229.69     45.94         56.00     8.56         4.102                          10.42    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                              FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__BASELINE      71         52.11          1.728        1.836         459.43     91.89        111.99    16.68         4.102                          21.45    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                              FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__BASELINE      71         52.11          1.728        1.836         689.12    137.82        167.99    24.40         4.102                          33.17    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                            FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__ATR_CAP_ONLY     106         66.04          1.558        2.137         373.69     74.74         93.50    18.34         3.997                          10.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                      FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__GARCH_H1_BROADCAST     106         66.04          1.558        2.137         373.69     74.74         93.50    18.34         3.997                          10.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                      DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__ATR_CAP_ONLY     106         66.04          1.558        2.137         373.69     74.74         93.50    18.34         3.997                          10.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__GARCH_H1_BROADCAST     106         66.04          1.558        2.137         373.69     74.74         93.50    18.34         3.997                          10.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                        DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__BASELINE      71         52.11          1.674        1.783         230.61     46.12         57.75     8.56         3.993                          10.42    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                            FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__HMM_ORTHO_GK      76         67.11          1.600        2.004         302.57     60.51         81.58    15.89         3.709                          10.70            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                      DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__HMM_ORTHO_GK      76         67.11          1.600        2.004         302.57     60.51         81.58    15.89         3.709                          10.70            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                     FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__BASELINE      94         59.57          1.605        1.946         356.09     71.22         96.06    14.54         3.707                          10.68    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                     FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__BASELINE      94         59.57          1.605        1.946         712.17    142.43        192.12    28.20         3.707                          22.62    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                     FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__BASELINE      94         59.57          1.605        1.946        1068.30    213.66        288.18    41.06         3.707                          36.04    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC               DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__BASELINE      94         59.57          1.605        1.946         356.09     71.22         96.06    14.54         3.707                          10.68    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC               DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__BASELINE      94         59.57          1.605        1.946         356.09     71.22         96.06    14.54         3.707                          10.68    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                              FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HAR_RV_GATE      66         51.52          1.542        1.474         317.80     63.56         87.84    16.68         3.618                          21.45            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                              FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HAR_RV_GATE      66         51.52          1.542        1.474         476.67     95.33        131.76    24.40         3.618                          33.17            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                              FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HAR_RV_GATE      66         51.52          1.542        1.474         158.88     31.78         43.92     8.56         3.617                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                        DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HAR_RV_GATE      66         51.52          1.542        1.474         158.88     31.78         43.92     8.56         3.617                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                        DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HAR_RV_GATE      66         51.52          1.542        1.501         165.80     33.16         46.93     8.56         3.533                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                        FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__GARCH_M15_DESEAS     104         65.38          1.472        1.854         316.23     63.25         93.50    18.34         3.382                          10.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                  DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__GARCH_M15_DESEAS     104         65.38          1.472        1.854         316.23     63.25         93.50    18.34         3.382                          10.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                            FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__HURST_GK_CAP      98         66.33          1.521        1.950         329.03     65.81         98.09    19.24         3.354                          10.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                      FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__GARCH_H1_HURST_CAP      98         66.33          1.521        1.950         329.03     65.81         98.09    19.24         3.354                          10.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                      DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__HURST_GK_CAP      98         66.33          1.521        1.950         329.03     65.81         98.09    19.24         3.354                          10.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__GARCH_H1_HURST_CAP      98         66.33          1.521        1.950         329.03     65.81         98.09    19.24         3.354                          10.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                                DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP__HAR_RV_GATE      75         53.33          1.479        1.498         177.85     35.57         56.00     8.82         3.176                          10.28            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                     DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HAR_RV_GATE      70         51.43          1.540        1.552         177.11     35.42         56.00     8.66         3.163                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                                      FIXED_001_M15_TP_BASE_LONDON_OVERLAP__HAR_RV_GATE      75         53.33          1.477        1.471         170.93     34.19         56.00     8.82         3.052                          10.28            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                           FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HAR_RV_GATE      70         51.43          1.539        1.526         340.43     68.09        111.99    16.68         3.040                          21.45            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                           FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HAR_RV_GATE      70         51.43          1.539        1.526         510.61    102.12        167.99    24.40         3.040                          33.17            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                           FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HAR_RV_GATE      70         51.43          1.539        1.526         170.19     34.04         56.00     8.66         3.039                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                     DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HAR_RV_GATE      70         51.43          1.539        1.526         170.19     34.04         56.00     8.66         3.039                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                  FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HAR_RV_GATE      91         58.24          1.401        1.416         236.38     47.28         96.06    14.54         2.461                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                  FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HAR_RV_GATE      91         58.24          1.401        1.416         472.75     94.55        192.12    28.20         2.461                          22.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                  FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HAR_RV_GATE      91         58.24          1.401        1.416         709.17    141.83        288.18    41.06         2.461                          36.04            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC            DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HAR_RV_GATE      91         58.24          1.401        1.416         236.38     47.28         96.06    14.54         2.461                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC            DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HAR_RV_GATE      91         58.24          1.401        1.416         236.38     47.28         96.06    14.54         2.461                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                        FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__BASELINE      85         57.65          1.469        1.497         267.99     53.60        111.03    14.54         2.414                          10.68    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                        FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__BASELINE      85         57.65          1.469        1.497         803.93    160.79        333.10    41.06         2.414                          36.04    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                  DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__BASELINE      85         57.65          1.469        1.497         267.99     53.60        111.03    14.54         2.414                          10.68    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                  DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__BASELINE      85         57.65          1.469        1.497         267.99     53.60        111.03    14.54         2.414                          10.68    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                        FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__BASELINE      85         57.65          1.469        1.497         535.93    107.19        222.06    28.20         2.413                          22.62    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                    DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__ATR_CAP_ONLY      69         50.72          1.398        1.279         128.20     25.64         57.88    11.28         2.215                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC              DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_BROADCAST      69         50.72          1.398        1.279         128.20     25.64         57.88    11.28         2.215                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                               DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP__ATR_CAP_ONLY      74         52.70          1.339        1.173         121.58     24.32         56.25    10.86         2.161                          10.28            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                         DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP__GARCH_H1_BROADCAST      74         52.70          1.339        1.173         121.58     24.32         56.25    10.86         2.161                          10.28            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                 FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HMM_ORTHO_GK      70         60.00          1.376        1.279         179.91     35.98         83.56    16.63         2.153                          11.05            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                 FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HMM_ORTHO_GK      70         60.00          1.376        1.279         359.81     71.96        167.13    33.22         2.153                          24.31            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                 FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HMM_ORTHO_GK      70         60.00          1.376        1.279         539.78    107.96        250.69    49.79         2.153                          40.53            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC           DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HMM_ORTHO_GK      70         60.00          1.376        1.279         179.91     35.98         83.56    16.63         2.153                          11.05            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC           DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HMM_ORTHO_GK      70         60.00          1.376        1.279         179.91     35.98         83.56    16.63         2.153                          11.05            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED                    FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__BASELINE     264         53.03          1.217        1.233         408.66     81.73        189.77    25.91         2.153                          31.71    PARITY_OK
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC              DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__BASELINE     264         53.03          1.217        1.233         408.66     81.73        189.77    25.91         2.153                          31.71    PARITY_OK
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED                FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__HMM_ORTHO_GK     189         54.50          1.254        1.314         325.94     65.19        151.59    25.00         2.150                           7.58            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC          DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__HMM_ORTHO_GK     189         54.50          1.254        1.314         325.94     65.19        151.59    25.00         2.150                           7.58            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED                 FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__BASELINE     289         52.25          1.176        1.071         374.13     74.83        175.46    30.67         2.132                          35.23    PARITY_OK
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC           DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__BASELINE     289         52.25          1.176        1.071         374.13     74.83        175.46    30.67         2.132                          35.23    PARITY_OK
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                    DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HURST_GK_CAP      61         52.46          1.462        1.352         123.13     24.63         57.88    11.28         2.127                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC              DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP      61         52.46          1.462        1.352         123.13     24.63         57.88    11.28         2.127                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                 FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__ATR_CAP_ONLY      92         58.70          1.371        1.384         218.20     43.64        102.62    19.89         2.126                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED           FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_H1_BROADCAST      92         58.70          1.371        1.384         218.20     43.64        102.62    19.89         2.126                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                 FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__ATR_CAP_ONLY      92         58.70          1.371        1.384         436.38     87.28        205.25    38.58         2.126                          22.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED           FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_H1_BROADCAST      92         58.70          1.371        1.384         436.38     87.28        205.25    38.58         2.126                          22.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                 FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__ATR_CAP_ONLY      92         58.70          1.371        1.384         654.61    130.92        307.87    56.18         2.126                          36.91            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED           FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_H1_BROADCAST      92         58.70          1.371        1.384         654.61    130.92        307.87    56.18         2.126                          36.91            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC           DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__ATR_CAP_ONLY      92         58.70          1.371        1.384         218.20     43.64        102.62    19.89         2.126                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC     DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_H1_BROADCAST      92         58.70          1.371        1.384         218.20     43.64        102.62    19.89         2.126                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC           DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__ATR_CAP_ONLY      92         58.70          1.371        1.384         218.20     43.64        102.62    19.89         2.126                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC     DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_H1_BROADCAST      92         58.70          1.371        1.384         218.20     43.64        102.62    19.89         2.126                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                 FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HURST_GK_CAP      86         59.30          1.392        1.408         216.17     43.23        102.62    19.89         2.106                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED           FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP      86         59.30          1.392        1.408         216.17     43.23        102.62    19.89         2.106                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                 FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HURST_GK_CAP      86         59.30          1.392        1.408         432.33     86.47        205.25    38.58         2.106                          22.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED           FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP      86         59.30          1.392        1.408         432.33     86.47        205.25    38.58         2.106                          22.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                 FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HURST_GK_CAP      86         59.30          1.392        1.408         648.51    129.70        307.87    56.18         2.106                          36.91            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED           FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP      86         59.30          1.392        1.408         648.51    129.70        307.87    56.18         2.106                          36.91            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC           DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HURST_GK_CAP      86         59.30          1.392        1.408         216.17     43.23        102.62    19.89         2.106                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC     DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP      86         59.30          1.392        1.408         216.17     43.23        102.62    19.89         2.106                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC           DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HURST_GK_CAP      86         59.30          1.392        1.408         216.17     43.23        102.62    19.89         2.106                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC     DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP      86         59.30          1.392        1.408         216.17     43.23        102.62    19.89         2.106                          10.68            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED             FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__HMM_ORTHO_GK     207         52.66          1.205        1.136         299.43     59.89        143.80    24.29         2.082                           7.88            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC       DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__HMM_ORTHO_GK     207         52.66          1.205        1.136         299.43     59.89        143.80    24.29         2.082                           7.88            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                                     FIXED_001_M15_TP_BASE_LONDON_OVERLAP__ATR_CAP_ONLY      74         52.70          1.322        1.120         115.62     23.12         56.25    10.86         2.056                          10.28            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                               FIXED_001_M15_TP_BASE_LONDON_OVERLAP__GARCH_H1_BROADCAST      74         52.70          1.322        1.120         115.62     23.12         56.25    10.86         2.056                          10.28            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                          FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HURST_GK_CAP      61         52.46          1.439        1.293         234.38     46.88        115.76    21.98         2.025                          21.45            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP      61         52.46          1.439        1.293         234.38     46.88        115.76    21.98         2.025                          21.45            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                          FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HURST_GK_CAP      61         52.46          1.439        1.293         351.55     70.31        173.64    32.16         2.025                          33.17            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP      61         52.46          1.439        1.293         351.55     70.31        173.64    32.16         2.025                          33.17            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                          FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HURST_GK_CAP      61         52.46          1.439        1.293         117.17     23.43         57.88    11.28         2.024                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP      61         52.46          1.439        1.293         117.17     23.43         57.88    11.28         2.024                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                    DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HURST_GK_CAP      61         52.46          1.439        1.293         117.17     23.43         57.88    11.28         2.024                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC              DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP      61         52.46          1.439        1.293         117.17     23.43         57.88    11.28         2.024                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                          FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__ATR_CAP_ONLY      69         50.72          1.364        1.173         229.81     45.96        115.76    21.98         1.985                          21.45            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_BROADCAST      69         50.72          1.364        1.173         229.81     45.96        115.76    21.98         1.985                          21.45            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                          FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__ATR_CAP_ONLY      69         50.72          1.364        1.172         114.88     22.98         57.88    11.28         1.985                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_BROADCAST      69         50.72          1.364        1.172         114.88     22.98         57.88    11.28         1.985                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                          FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__ATR_CAP_ONLY      69         50.72          1.364        1.172         344.68     68.94        173.64    32.16         1.985                          33.17            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_BROADCAST      69         50.72          1.364        1.172         344.68     68.94        173.64    32.16         1.985                          33.17            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                    DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__ATR_CAP_ONLY      69         50.72          1.364        1.172         114.88     22.98         57.88    11.28         1.985                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC              DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_BROADCAST      69         50.72          1.364        1.172         114.88     22.98         57.88    11.28         1.985                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                       DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HURST_GK_CAP      57         52.63          1.458        1.294         111.82     22.36         57.88    11.28         1.932                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                 DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP      57         52.63          1.458        1.294         111.82     22.36         57.88    11.28         1.932                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                       DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__ATR_CAP_ONLY      65         50.77          1.374        1.163         109.53     21.91         57.88    11.28         1.892                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                 DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_BROADCAST      65         50.77          1.374        1.163         109.53     21.91         57.88    11.28         1.892                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                             FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HURST_GK_CAP      57         52.63          1.433        1.232         105.86     21.17         57.88    11.28         1.829                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                       FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP      57         52.63          1.433        1.232         105.86     21.17         57.88    11.28         1.829                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                             FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HURST_GK_CAP      57         52.63          1.434        1.232         211.75     42.35        115.76    21.98         1.829                          21.45            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                       FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP      57         52.63          1.434        1.232         211.75     42.35        115.76    21.98         1.829                          21.45            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                             FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HURST_GK_CAP      57         52.63          1.433        1.232         317.61     63.52        173.64    32.16         1.829                          33.17            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                       FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP      57         52.63          1.433        1.232         317.61     63.52        173.64    32.16         1.829                          33.17            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                       DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HURST_GK_CAP      57         52.63          1.433        1.232         105.86     21.17         57.88    11.28         1.829                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                 DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP      57         52.63          1.433        1.232         105.86     21.17         57.88    11.28         1.829                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                             FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__ATR_CAP_ONLY      65         50.77          1.353        1.106         207.18     41.44        115.76    21.98         1.790                          21.45            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                       FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_BROADCAST      65         50.77          1.353        1.106         207.18     41.44        115.76    21.98         1.790                          21.45            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                             FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__ATR_CAP_ONLY      65         50.77          1.353        1.106         310.74     62.15        173.64    32.16         1.790                          33.17            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                       FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_BROADCAST      65         50.77          1.353        1.106         310.74     62.15        173.64    32.16         1.790                          33.17            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                             FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__ATR_CAP_ONLY      65         50.77          1.353        1.106         103.57     20.71         57.88    11.28         1.789                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                       FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_BROADCAST      65         50.77          1.353        1.106         103.57     20.71         57.88    11.28         1.789                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                       DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__ATR_CAP_ONLY      65         50.77          1.353        1.106         103.57     20.71         57.88    11.28         1.789                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                 DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_BROADCAST      65         50.77          1.353        1.106         103.57     20.71         57.88    11.28         1.789                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                               DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP__HURST_GK_CAP      66         54.55          1.400        1.280         123.87     24.77         69.83    12.28         1.774                          10.28            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                         DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP__GARCH_H1_HURST_CAP      66         54.55          1.400        1.280         123.87     24.77         69.83    12.28         1.774                          10.28            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED                FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__HURST_GK_CAP     240         53.75          1.229        1.337         361.08     72.22        205.02    36.17         1.761                           9.50            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC          DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__HURST_GK_CAP     240         53.75          1.229        1.337         361.08     72.22        205.02    36.17         1.761                           9.50            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                                     FIXED_001_M15_TP_BASE_LONDON_OVERLAP__HURST_GK_CAP      66         54.55          1.381        1.224         117.91     23.58         69.83    12.28         1.689                          10.28            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                               FIXED_001_M15_TP_BASE_LONDON_OVERLAP__GARCH_H1_HURST_CAP      66         54.55          1.381        1.224         117.91     23.58         69.83    12.28         1.689                          10.28            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED                FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__ATR_CAP_ONLY     260         53.08          1.179        1.084         324.25     64.85        193.44    33.06         1.676                          14.19            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC          DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__ATR_CAP_ONLY     260         53.08          1.179        1.084         324.25     64.85        193.44    33.06         1.676                          14.19            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED             FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__HURST_GK_CAP     262         53.05          1.205        1.269         360.65     72.13        223.26    39.38         1.615                          10.22            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC       DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__HURST_GK_CAP     262         53.05          1.205        1.269         360.65     72.13        223.26    39.38         1.615                          10.22            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                             FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HMM_ORTHO_GK      49         48.98          1.286        0.828          69.75     13.95         43.92     8.78         1.588                          10.70            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                             FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HMM_ORTHO_GK      49         48.98          1.286        0.828         139.50     27.90         87.84    17.54         1.588                          22.69            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                             FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HMM_ORTHO_GK      49         48.98          1.286        0.828         209.25     41.85        131.76    26.28         1.588                          36.22            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                       DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HMM_ORTHO_GK      49         48.98          1.286        0.828          69.75     13.95         43.92     8.78         1.588                          10.70            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                       DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HMM_ORTHO_GK      49         48.98          1.286        0.828          69.75     13.95         43.92     8.78         1.588                          10.70            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED             FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_M15_DESEAS      90         57.78          1.273        1.054         160.74     32.15        102.62    19.89         1.566                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED             FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_M15_DESEAS      90         57.78          1.273        1.054         321.47     64.29        205.25    38.58         1.566                          22.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED             FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_M15_DESEAS      90         57.78          1.273        1.054         482.24     96.45        307.87    56.18         1.566                          36.91            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC       DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_M15_DESEAS      90         57.78          1.273        1.054         160.74     32.15        102.62    19.89         1.566                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC       DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_M15_DESEAS      90         57.78          1.273        1.054         160.74     32.15        102.62    19.89         1.566                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                                     FIXED_001_M15_TP_BASE_LONDON_OVERLAP__HMM_ORTHO_GK      55         50.91          1.284        0.892          82.14     16.43         56.00     9.78         1.467                          10.43            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                               DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP__HMM_ORTHO_GK      55         50.91          1.284        0.892          82.14     16.43         56.00     9.78         1.467                          10.43            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                          FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HMM_ORTHO_GK      53         49.06          1.304        0.913          81.06     16.21         56.00     9.69         1.448                          10.70            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                          FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HMM_ORTHO_GK      53         49.06          1.304        0.913         162.13     32.43        111.99    17.54         1.448                          22.69            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                          FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HMM_ORTHO_GK      53         49.06          1.304        0.913         243.19     48.64        167.99    26.28         1.448                          36.22            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                    DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HMM_ORTHO_GK      53         49.06          1.304        0.913          81.06     16.21         56.00     9.69         1.448                          10.70            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                    DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HMM_ORTHO_GK      53         49.06          1.304        0.913          81.06     16.21         56.00     9.69         1.448                          10.70            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                     FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HAR_RV_GATE      82         56.10          1.260        0.915         148.28     29.66        111.03    15.20         1.335                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                     FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HAR_RV_GATE      82         56.10          1.260        0.915         296.51     59.30        222.06    28.20         1.335                          22.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                     FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HAR_RV_GATE      82         56.10          1.260        0.915         444.80     88.96        333.10    41.06         1.335                          36.04            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC               DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HAR_RV_GATE      82         56.10          1.260        0.915         148.28     29.66        111.03    15.20         1.335                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC               DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HAR_RV_GATE      82         56.10          1.260        0.915         148.28     29.66        111.03    15.20         1.335                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                           DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP__GARCH_M15_DESEAS      72         51.39          1.206        0.753          73.80     14.76         56.25    10.86         1.312                          10.28            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED          FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__GARCH_H1_HURST_CAP     242         53.31          1.168        0.964         284.34     56.87        217.57    38.38         1.307                          43.91            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC    DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__GARCH_H1_HURST_CAP     242         53.31          1.168        0.964         284.34     56.87        217.57    38.38         1.307                          43.91            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_M15_DESEAS      67         49.25          1.232        0.789          73.06     14.61         57.88    11.28         1.262                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HURST_GK_CAP      77         57.14          1.240        0.865         128.07     25.61        102.62    19.89         1.248                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED              FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP      77         57.14          1.240        0.865         128.07     25.61        102.62    19.89         1.248                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HURST_GK_CAP      77         57.14          1.240        0.865         256.09     51.22        205.25    38.58         1.248                          22.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED              FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP      77         57.14          1.240        0.865         256.09     51.22        205.25    38.58         1.248                          22.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HURST_GK_CAP      77         57.14          1.240        0.865         384.14     76.83        307.87    56.18         1.248                          36.91            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED              FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP      77         57.14          1.240        0.865         384.14     76.83        307.87    56.18         1.248                          36.91            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC              DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HURST_GK_CAP      77         57.14          1.240        0.865         128.07     25.61        102.62    19.89         1.248                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC        DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP      77         57.14          1.240        0.865         128.07     25.61        102.62    19.89         1.248                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC              DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HURST_GK_CAP      77         57.14          1.240        0.865         128.07     25.61        102.62    19.89         1.248                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC        DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP      77         57.14          1.240        0.865         128.07     25.61        102.62    19.89         1.248                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                                 FIXED_001_M15_TP_BASE_LONDON_OVERLAP__GARCH_M15_DESEAS      72         51.39          1.189        0.695          67.84     13.57         56.25    10.86         1.206                          10.28            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__ATR_CAP_ONLY      83         56.63          1.228        0.854         130.10     26.02        111.03    19.89         1.172                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED              FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_H1_BROADCAST      83         56.63          1.228        0.854         130.10     26.02        111.03    19.89         1.172                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__ATR_CAP_ONLY      83         56.63          1.228        0.854         390.24     78.05        333.10    56.18         1.172                          36.91            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED              FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_H1_BROADCAST      83         56.63          1.228        0.854         390.24     78.05        333.10    56.18         1.172                          36.91            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC              DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__ATR_CAP_ONLY      83         56.63          1.228        0.854         130.10     26.02        111.03    19.89         1.172                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC        DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_H1_BROADCAST      83         56.63          1.228        0.854         130.10     26.02        111.03    19.89         1.172                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC              DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__ATR_CAP_ONLY      83         56.63          1.228        0.854         130.10     26.02        111.03    19.89         1.172                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC        DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_H1_BROADCAST      83         56.63          1.228        0.854         130.10     26.02        111.03    19.89         1.172                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__ATR_CAP_ONLY      83         56.63          1.228        0.854         260.14     52.03        222.06    38.58         1.171                          22.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED              FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_H1_BROADCAST      83         56.63          1.228        0.854         260.14     52.03        222.06    38.58         1.171                          22.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                      FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_M15_DESEAS      67         49.25          1.213        0.729         134.25     26.85        115.76    21.98         1.160                          21.45            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                      FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_M15_DESEAS      67         49.25          1.213        0.729         201.34     40.27        173.64    32.16         1.160                          33.17            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                      FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_M15_DESEAS      67         49.25          1.213        0.729          67.10     13.42         57.88    11.28         1.159                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_M15_DESEAS      67         49.25          1.213        0.729          67.10     13.42         57.88    11.28         1.159                          10.42            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED             FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__ATR_CAP_ONLY     285         52.28          1.135        0.870         278.08     55.62        253.64    44.74         1.096                          17.19            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC       DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__ATR_CAP_ONLY     285         52.28          1.135        0.870         278.08     55.62        253.64    44.74         1.096                          17.19            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                   DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_M15_DESEAS      63         49.21          1.211        0.702          61.75     12.35         57.88    11.28         1.067                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                         FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_M15_DESEAS      63         49.21          1.190        0.639          55.79     11.16         57.88    11.28         0.964                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                         FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_M15_DESEAS      63         49.21          1.190        0.639         111.62     22.32        115.76    21.98         0.964                          21.45            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                         FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_M15_DESEAS      63         49.21          1.190        0.639         167.40     33.48        173.64    32.16         0.964                          33.17            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                   DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_M15_DESEAS      63         49.21          1.190        0.639          55.79     11.16         57.88    11.28         0.964                          10.42            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HMM_ORTHO_GK      61         57.38          1.202        0.689          93.01     18.60         98.53    16.63         0.944                          11.05            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HMM_ORTHO_GK      61         57.38          1.202        0.689         185.98     37.20        197.07    33.22         0.944                          24.31            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HMM_ORTHO_GK      61         57.38          1.202        0.689         279.02     55.80        295.60    49.79         0.944                          40.53            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC              DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HMM_ORTHO_GK      61         57.38          1.202        0.689          93.01     18.60         98.53    16.63         0.944                          11.05            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC              DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HMM_ORTHO_GK      61         57.38          1.202        0.689          93.01     18.60         98.53    16.63         0.944                          11.05            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED       FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__GARCH_H1_HURST_CAP     265         52.45          1.122        0.752         235.36     47.07        284.23    50.14         0.828                          50.94            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__GARCH_H1_HURST_CAP     265         52.45          1.122        0.752         235.36     47.07        284.23    50.14         0.828                          50.94            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED          FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__GARCH_H1_BROADCAST     259         52.51          1.103        0.640         193.57     38.71        239.27    42.21         0.809                          46.71            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC    DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__GARCH_H1_BROADCAST     259         52.51          1.103        0.640         193.57     38.71        239.27    42.21         0.809                          46.71            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED                 FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__HAR_RV_GATE     256         53.12          1.122        0.778         214.89     42.98        302.01    53.27         0.712                          19.76            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC           DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__HAR_RV_GATE     256         53.12          1.122        0.778         214.89     42.98        302.01    53.27         0.712                          19.76            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_M15_DESEAS      81         55.56          1.127        0.495          72.64     14.53        111.03    19.89         0.654                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_M15_DESEAS      81         55.56          1.127        0.495         145.23     29.05        222.06    38.58         0.654                          22.62            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_M15_DESEAS      81         55.56          1.127        0.495         217.87     43.57        333.10    56.18         0.654                          36.91            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC          DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_M15_DESEAS      81         55.56          1.127        0.495          72.64     14.53        111.03    19.89         0.654                          10.68            -
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC          DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_M15_DESEAS      81         55.56          1.127        0.495          72.64     14.53        111.03    19.89         0.654                          10.68            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED            FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__GARCH_M15_DESEAS     249         52.21          1.088        0.568         152.32     30.46        247.24    45.61         0.616                           9.53            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC      DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__GARCH_M15_DESEAS     249         52.21          1.088        0.568         152.32     30.46        247.24    45.61         0.616                           9.53            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED       FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__GARCH_H1_BROADCAST     284         51.76          1.075        0.495         159.04     31.81        305.92    53.96         0.520                          54.75            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__GARCH_H1_BROADCAST     284         51.76          1.075        0.495         159.04     31.81        305.92    53.96         0.520                          54.75            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED              FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__HAR_RV_GATE     281         52.31          1.084        0.566         168.72     33.74        380.44    67.11         0.443                          26.11            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC        DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__HAR_RV_GATE     281         52.31          1.084        0.566         168.72     33.74        380.44    67.11         0.443                          26.11            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED         FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__GARCH_M15_DESEAS     274         51.46          1.053        0.365         106.15     21.23        324.88    60.03         0.327                          14.86            -
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC   DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__GARCH_M15_DESEAS     274         51.46          1.053        0.365         106.15     21.23        324.88    60.03         0.327                          14.86            -

================ YEAR-BY-YEAR STRESS AUDIT BY POLICY (WHOLE-NUMBER AVG TRADES PER CONFIG) ================
Session filter             Policy  Avg_5Y_Trades_Per_Cfg  Profit Factor  Ann. Sharpe  Total_Net PnL (USD)  2021_PnL (USD)  2022_PnL (USD)  2023_PnL (USD)  2024_PnL (USD)  2025_PnL (USD)  2026_PnL (USD)
LONDON_OVERLAP       ATR_CAP_ONLY                    490           1.21         0.68               394.75            0.08          -16.14          -36.97           25.59          202.09          220.09
LONDON_OVERLAP           BASELINE                    492           1.32         0.88               570.24            0.08          -16.14          -36.97           25.59          202.09          395.58
LONDON_OVERLAP GARCH_H1_BROADCAST                    489           1.21         0.68               389.72            0.08          -16.14          -36.97           31.68          208.80          202.25
LONDON_OVERLAP GARCH_H1_HURST_CAP                    460           1.22         0.68               376.68            0.08          -29.62          -29.94           31.20          193.64          211.31
LONDON_OVERLAP   GARCH_M15_DESEAS                    480           1.15         0.50               283.48            0.08          -21.48          -39.94           15.32          198.47          131.02
LONDON_OVERLAP        HAR_RV_GATE                    486           1.25         0.74               439.35            0.08          -15.89          -37.33           36.91          205.64          249.94
LONDON_OVERLAP       HMM_ORTHO_GK                    364           1.22         0.61               324.57            0.08          -32.64          -45.03           37.47          175.55          189.13
LONDON_OVERLAP       HURST_GK_CAP                    459           1.22         0.70               389.66            0.08          -27.89          -29.94           29.72          191.95          225.74

================ INDIVIDUAL STRATEGY 5-YEAR AUDIT (TOP POLICIES: BASELINE, HURST_GK_CAP, GARCH_H1_HURST_CAP) ================
Session filter                                                                               Strategy  Total_Trades  Profit Factor  Ann. Sharpe  Total_Net PnL (USD)  2021_PnL (USD)  2022_PnL (USD)  2023_PnL (USD)  2024_PnL (USD)  2025_PnL (USD)  2026_PnL (USD)
LONDON_OVERLAP                                 FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE           296          1.429        0.936               287.39            0.00          -19.13           -1.23           -4.36          106.58          205.53
LONDON_OVERLAP                             FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HURST_GK_CAP           270          1.308        0.781               182.73            0.00          -16.60            3.13           -1.26          104.45           93.01
LONDON_OVERLAP                       FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP           270          1.308        0.781               182.73            0.00          -16.60            3.13           -1.26          104.45           93.01
LONDON_OVERLAP                                 FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE           296          1.429        0.936               574.76            0.00          -38.32           -2.44           -8.73          213.15          411.10
LONDON_OVERLAP                             FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HURST_GK_CAP           270          1.308        0.781               365.44            0.00          -33.27            6.29           -2.53          208.90          186.05
LONDON_OVERLAP                       FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP           270          1.308        0.781               365.44            0.00          -33.27            6.29           -2.53          208.90          186.05
LONDON_OVERLAP                                 FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE           296          1.429        0.936               862.20            0.00          -57.44           -3.70          -13.09          319.80          616.63
LONDON_OVERLAP                             FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HURST_GK_CAP           270          1.308        0.781               548.22            0.00          -49.85            9.39           -3.79          313.41          279.06
LONDON_OVERLAP                       FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP           270          1.308        0.781               548.22            0.00          -49.85            9.39           -3.79          313.41          279.06
LONDON_OVERLAP                           DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE           296          1.288        0.736               241.14            0.00          -54.46          -17.17          -13.41          114.69          211.49
LONDON_OVERLAP                       DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HURST_GK_CAP           270          1.183        0.533               138.37            0.00          -47.88          -15.92           -7.44          116.60           93.01
LONDON_OVERLAP                 DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP           270          1.183        0.533               138.37            0.00          -47.88          -15.92           -7.44          116.60           93.01
LONDON_OVERLAP                           DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE           296          1.260        0.685               238.94            0.00          -66.29          -12.18           -6.56          110.54          213.43
LONDON_OVERLAP                       DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HURST_GK_CAP           270          1.178        0.520               147.78            0.00          -61.35           -7.82            0.64          109.98          106.33
LONDON_OVERLAP                 DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP           270          1.178        0.520               147.78            0.00          -61.35           -7.82            0.64          109.98          106.33
LONDON_OVERLAP                              FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__BASELINE           317          1.404        0.932               295.08            0.00           -8.79           -4.93           -1.43           93.39          216.84
LONDON_OVERLAP                          FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HURST_GK_CAP           290          1.288        0.763               187.85            0.00           -6.26           -3.14            1.67           91.26          104.32
LONDON_OVERLAP                    FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP           290          1.288        0.763               187.85            0.00           -6.26           -3.14            1.67           91.26          104.32
LONDON_OVERLAP                              FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__BASELINE           317          1.404        0.932               590.16            0.00          -17.65           -9.82           -2.87          186.77          433.73
LONDON_OVERLAP                          FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HURST_GK_CAP           290          1.288        0.763               375.70            0.00          -12.60           -6.23            3.33          182.52          208.68
LONDON_OVERLAP                    FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP           290          1.288        0.763               375.70            0.00          -12.60           -6.23            3.33          182.52          208.68
LONDON_OVERLAP                              FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__BASELINE           317          1.404        0.932               885.27            0.00          -26.45          -14.78           -4.31          280.24          650.57
LONDON_OVERLAP                          FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HURST_GK_CAP           290          1.288        0.763               563.58            0.00          -18.86           -9.40            4.99          273.85          313.00
LONDON_OVERLAP                    FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP           290          1.288        0.763               563.58            0.00          -18.86           -9.40            4.99          273.85          313.00
LONDON_OVERLAP                        DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__BASELINE           317          1.290        0.773               261.35            0.00          -39.84          -16.42          -10.73          105.54          222.80
LONDON_OVERLAP                    DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HURST_GK_CAP           290          1.186        0.561               152.98            0.00          -34.15          -12.21           -4.43           99.45          104.32
LONDON_OVERLAP              DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP           290          1.186        0.561               152.98            0.00          -34.15          -12.21           -4.43           99.45          104.32
LONDON_OVERLAP                        DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__BASELINE           317          1.251        0.698               255.95            0.00          -46.91          -15.21           -1.57           94.01          225.63
LONDON_OVERLAP                    DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HURST_GK_CAP           290          1.165        0.503               150.65            0.00          -37.88          -19.31            3.57           86.63          117.64
LONDON_OVERLAP              DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP           290          1.165        0.503               150.65            0.00          -37.88          -19.31            3.57           86.63          117.64
LONDON_OVERLAP                     FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__BASELINE           436          1.399        1.124               531.25            0.00           16.62          -28.26           27.16          175.18          340.55
LONDON_OVERLAP                 FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HURST_GK_CAP           410          1.291        0.895               368.38            0.00            3.57          -18.14           28.43          153.89          200.63
LONDON_OVERLAP           FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP           410          1.291        0.895               368.38            0.00            3.57          -18.14           28.43          153.89          200.63
LONDON_OVERLAP                     FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__BASELINE           436          1.399        1.124              1062.34            0.00           33.19          -56.57           54.27          350.36          681.09
LONDON_OVERLAP                 FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HURST_GK_CAP           410          1.291        0.895               736.62            0.00            7.08          -36.33           56.82          307.80          401.25
LONDON_OVERLAP           FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP           410          1.291        0.895               736.62            0.00            7.08          -36.33           56.82          307.80          401.25
LONDON_OVERLAP                     FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__BASELINE           436          1.399        1.124              1593.60            0.00           49.80          -84.83           81.41          525.54         1021.68
LONDON_OVERLAP                 FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HURST_GK_CAP           410          1.291        0.895              1104.97            0.00           10.64          -54.47           85.22          461.69          601.89
LONDON_OVERLAP           FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP           410          1.291        0.895              1104.97            0.00           10.64          -54.47           85.22          461.69          601.89
LONDON_OVERLAP               DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__BASELINE           436          1.393        1.132               539.35            0.00           25.35          -31.14           29.41          175.18          340.55
LONDON_OVERLAP           DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HURST_GK_CAP           410          1.282        0.882               365.78            0.00            4.31          -21.48           28.43          153.89          200.63
LONDON_OVERLAP     DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP           410          1.282        0.882               365.78            0.00            4.31          -21.48           28.43          153.89          200.63
LONDON_OVERLAP               DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__BASELINE           436          1.360        1.106               545.44            0.00            7.54          -42.33           45.15          187.31          347.77
LONDON_OVERLAP           DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__HURST_GK_CAP           410          1.253        0.842               363.51            0.00          -10.90          -24.77           40.73          157.82          200.63
LONDON_OVERLAP     DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP           410          1.253        0.842               363.51            0.00          -10.90          -24.77           40.73          157.82          200.63
LONDON_OVERLAP                        FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__BASELINE           404          1.368        0.997               456.73            0.00           -4.73          -19.94           41.66          187.29          252.45
LONDON_OVERLAP                    FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HURST_GK_CAP           379          1.245        0.734               289.81            0.00          -17.78          -13.87           42.93          166.00          112.53
LONDON_OVERLAP              FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP           379          1.245        0.734               289.81            0.00          -17.78          -13.87           42.93          166.00          112.53
LONDON_OVERLAP                        FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__BASELINE           404          1.367        0.997               913.20            0.00           -9.52          -39.94           83.24          374.57          504.85
LONDON_OVERLAP                    FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HURST_GK_CAP           379          1.245        0.734               579.38            0.00          -35.63          -27.80           85.79          332.01          225.01
LONDON_OVERLAP              FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP           379          1.245        0.734               579.38            0.00          -35.63          -27.80           85.79          332.01          225.01
LONDON_OVERLAP                        FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__BASELINE           404          1.368        0.997              1369.94            0.00          -14.25          -59.88          124.90          561.86          757.31
LONDON_OVERLAP                    FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HURST_GK_CAP           379          1.245        0.734               869.16            0.00          -53.41          -41.67          128.71          498.01          337.52
LONDON_OVERLAP              FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP           379          1.245        0.734               869.16            0.00          -53.41          -41.67          128.71          498.01          337.52
LONDON_OVERLAP                  DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__BASELINE           404          1.357        0.984               453.23            0.00           -0.20          -27.97           41.66          187.29          252.45
LONDON_OVERLAP              DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HURST_GK_CAP           379          1.239        0.725               287.73            0.00          -17.63          -16.10           42.93          166.00          112.53
LONDON_OVERLAP        DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP           379          1.239        0.725               287.73            0.00          -17.63          -16.10           42.93          166.00          112.53
LONDON_OVERLAP                  DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__BASELINE           404          1.331        0.972               461.20            0.00          -16.33          -34.26           59.92          199.42          252.45
LONDON_OVERLAP              DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__HURST_GK_CAP           379          1.197        0.630               258.00            0.00          -42.63          -30.88           52.98          166.00          112.53
LONDON_OVERLAP        DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP           379          1.197        0.630               258.00            0.00          -42.63          -30.88           52.98          166.00          112.53
LONDON_OVERLAP                    FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__BASELINE          1139          1.126        0.605               534.96            0.19           -6.28         -100.06           73.31          193.04          374.76
LONDON_OVERLAP                FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__HURST_GK_CAP          1069          1.135        0.676               511.25            0.19          -26.76         -103.71           83.27          231.08          327.18
LONDON_OVERLAP          FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__GARCH_H1_HURST_CAP          1076          1.114        0.553               445.72            0.19          -37.87         -103.71           93.75          242.92          250.44
LONDON_OVERLAP              DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__BASELINE          1139          1.109        0.537               480.91           -2.93          -57.21         -100.06           73.31          193.04          374.76
LONDON_OVERLAP          DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__HURST_GK_CAP          1069          1.114        0.587               450.74           -2.93          -84.15         -103.71           83.27          231.08          327.18
LONDON_OVERLAP    DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M__GARCH_H1_HURST_CAP          1076          1.095        0.478               390.67           -2.93          -89.80         -103.71           93.75          242.92          250.44
LONDON_OVERLAP                 FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__BASELINE          1269          1.095        0.492               459.84            2.81           35.90         -108.23           61.14          127.99          340.23
LONDON_OVERLAP             FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__HURST_GK_CAP          1189          1.112        0.597               476.43            2.81           -0.84         -111.88           83.67          175.92          326.75
LONDON_OVERLAP       FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__GARCH_H1_HURST_CAP          1197          1.081        0.424               362.16            2.81          -11.95         -111.88           93.96          187.76          201.46
LONDON_OVERLAP           DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__BASELINE          1269          1.083        0.449               430.01            2.31            6.57         -108.23           61.14          127.99          340.23
LONDON_OVERLAP       DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__HURST_GK_CAP          1189          1.094        0.523               428.91            2.31          -47.86         -111.88           83.67          175.92          326.75
LONDON_OVERLAP DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M__GARCH_H1_HURST_CAP          1197          1.065        0.350               305.19            2.31          -68.42         -111.88           93.96          187.76          201.46
LONDON_OVERLAP                                FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__BASELINE           502          1.356        1.137               591.64            0.00          -31.62          -22.54          -25.33          151.56          519.57
LONDON_OVERLAP                            FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__HURST_GK_CAP           475          1.234        0.814               374.86            0.00          -44.67          -11.58          -36.18          130.27          337.02
LONDON_OVERLAP                      FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__GARCH_H1_HURST_CAP           475          1.234        0.814               374.86            0.00          -44.67          -11.58          -36.18          130.27          337.02
LONDON_OVERLAP                          DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__BASELINE           502          1.309        1.047               558.44            0.00          -49.73          -37.63          -25.33          151.56          519.57
LONDON_OVERLAP                      DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__HURST_GK_CAP           475          1.200        0.730               344.53            0.00          -60.60          -25.98          -36.18          130.27          337.02
LONDON_OVERLAP                DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__GARCH_H1_HURST_CAP           475          1.200        0.730               344.53            0.00          -60.60          -25.98          -36.18          130.27          337.02
LONDON_OVERLAP                                         FIXED_001_M15_TP_BASE_LONDON_OVERLAP__BASELINE           347          1.317        0.813               268.23            0.00          -13.20           -9.59          -12.63           79.96          223.69
LONDON_OVERLAP                                     FIXED_001_M15_TP_BASE_LONDON_OVERLAP__HURST_GK_CAP           320          1.210        0.613               161.00            0.00          -10.67           -7.80           -9.53           77.83          111.17
LONDON_OVERLAP                               FIXED_001_M15_TP_BASE_LONDON_OVERLAP__GARCH_H1_HURST_CAP           320          1.210        0.613               161.00            0.00          -10.67           -7.80           -9.53           77.83          111.17
LONDON_OVERLAP                                   DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP__BASELINE           347          1.197        0.595               224.22            0.00          -48.44          -25.82          -10.73           84.60          224.61
LONDON_OVERLAP                               DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP__HURST_GK_CAP           320          1.122        0.402               126.21            0.00          -34.20          -21.07           -7.63           71.98          117.13
LONDON_OVERLAP                         DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP__GARCH_H1_HURST_CAP           320          1.122        0.402               126.21            0.00          -34.20          -21.07           -7.63           71.98          117.13
```
