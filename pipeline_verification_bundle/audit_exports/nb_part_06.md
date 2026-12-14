# Strategy_Tester2.ipynb — Audit Export (Part 6/10)

## Cell 6 [Code | exec=4]

```python
# ==============================================================================
# CELL 3B: ECONOMETRIC VOLATILITY & EXHAUSTION BENCHMARK (ZERO XGBOOST, ZERO CPCV)
#          1. Deseasonalized M5 GJR-GARCH(1,1)
#          2. H1 GJR-GARCH(1,1) Broadcast to M5 (XAUUSD_H1_DATA.csv)
#          3. Causal Rolling HAR-RV (1h / 1d / 1w)
#          4. Garman-Klass Tail Cap + Hurst Exhaustion Cap (No Blow-Off Entries)
#          5. H1 GJR-GARCH + Hurst Exhaustion Cap (Combined Champion Candidate)
#          6. Orthogonal HMM + Garman-Klass Gate
#          Head-to-Head vs BASELINE & ATR_CAP_ONLY on 48M Dev & 12M Holdout
# ==============================================================================
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ------------------------------------------------------------------------------
# 1. DYNAMIC BINDING TO CELL 1/2/3A (ZERO HARDCODING)
# ------------------------------------------------------------------------------
assert "bt" in globals() and isinstance(bt, pd.DataFrame), "Run Cells 1, 2, and 3A first."
assert "run_ml_policy_backtest" in globals() and callable(globals()["run_ml_policy_backtest"]), "Run Cell 3A first."
assert "ATR_CAP_ALLOW_MASK" in globals(), "Run Cell 3A first."

FORCE_RECOMPUTE_ECON = False
REPORTS_DIR = Path(globals().get("REPORT_DIR", Path.cwd() / "reports"))
DEV_END_IDX = int(globals()["RESEARCH_END_IDX"])
_HIGH_FREQ_THRESHOLD = int(globals().get("HIGH_FREQ_MIN_HOLDOUT_TRADES", 200))
_SRC_TZ = globals().get("SOURCE_TIMEZONE", "UTC")
_SES_TZ = globals().get("SESSION_TIMEZONE", "UTC")
_H1_CONV = globals().get("H1_TIMESTAMP_CONVENTION", "bar_open")

if "SELECTED_STRATEGIES" in globals() and len(SELECTED_STRATEGIES) > 0:
    _RUN_STRATEGIES = SELECTED_STRATEGIES
else:
    _manifest_path = REPORTS_DIR / "M5_ML_SELECTED_STRATEGIES_MANIFEST.csv"
    assert _manifest_path.exists(), "Run Cell 3A first to generate strategy manifest."
    _RUN_STRATEGIES = pd.read_csv(_manifest_path).to_dict(orient="records")

_c2_holdout_path = REPORTS_DIR / "M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_SUMMARY.csv"
_c2_holdout_ref = pd.read_csv(_c2_holdout_path).set_index("Strategy") if _c2_holdout_path.exists() else pd.DataFrame()
_active_mask_full = np.logical_or.reduce([np.asarray(m, dtype=bool) for m in SESSION_MASKS.values()])

# ------------------------------------------------------------------------------
# 2. PURE-SCIPY CAUSAL GJR-GARCH(1,1) ENGINE
# ------------------------------------------------------------------------------
def _gjr_garch_filter(r: np.ndarray, omega: float, alpha: float, gamma: float, beta: float, init_var: float) -> np.ndarray:
    n_obs = len(r)
    var_next = np.empty(n_obs, dtype=np.float64)
    v = max(float(init_var), 1e-8)
    for t in range(n_obs):
        rt = r[t]
        shock = rt * rt if np.isfinite(rt) else v
        v = omega + (alpha + (gamma if (np.isfinite(rt) and rt < 0.0) else 0.0)) * shock + beta * v
        if v < 1e-8: v = 1e-8
        elif v > 1e6: v = 1e6
        var_next[t] = v
    return var_next

def _fit_gjr_garch_qmle(r_train: np.ndarray) -> tuple[float, float, float, float, float]:
    r = r_train[np.isfinite(r_train)]
    if len(r) < 120:
        v0 = max(float(np.nanvar(r)) if len(r) > 2 else 1.0, 1e-6)
        return max(v0 * 0.05, 1e-8), 0.06, 0.03, 0.88, v0
    r = r - float(np.mean(r))
    v0 = max(float(np.var(r)), 1e-6)

    def nll(params):
        alpha, gamma, beta = params
        pers = alpha + 0.5 * gamma + beta
        if pers >= 0.995 or alpha < 0.0 or gamma < 0.0 or beta < 0.0:
            return 1e12
        omega = max(v0 * (1.0 - pers), 1e-8)
        n = len(r)
        v = v0
        acc = 0.0
        for t in range(n):
            rt = r[t]
            acc += np.log(v) + (rt * rt) / v
            v = omega + (alpha + (gamma if rt < 0.0 else 0.0)) * (rt * rt) + beta * v
            if v < 1e-8: v = 1e-8
        return 0.5 * acc

    res = minimize(
        nll, x0=np.array([0.06, 0.03, 0.86]), method="L-BFGS-B",
        bounds=[(1e-4, 0.40), (0.0, 0.40), (0.30, 0.985)],
        options={"maxiter": 50, "ftol": 1e-4},
    )
    if res.success and np.isfinite(res.fun):
        alpha, gamma, beta = [float(x) for x in res.x]
        pers = alpha + 0.5 * gamma + beta
        if pers < 0.995:
            return max(v0 * (1.0 - pers), 1e-8), alpha, gamma, beta, v0
    return max(v0 * 0.05, 1e-8), 0.06, 0.03, 0.86, v0

def run_rolling_gjr_garch(ret_series: pd.Series, warmup: int, train_win: int, refit_step: int, med_norm_win: int) -> tuple[np.ndarray, np.ndarray]:
    r_arr = ret_series.to_numpy(dtype=np.float64)
    n = len(r_arr)
    sigma_hat = np.full(n, np.nan, dtype=np.float64)
    prev_var = None
    for fit_end in range(warmup, n, refit_step):
        fit_start = max(0, fit_end - train_win)
        pred_end = min(fit_end + refit_step, n)
        omega, alpha, gamma, beta, v0 = _fit_gjr_garch_qmle(r_arr[fit_start:fit_end])
        init_v = v0 if prev_var is None else prev_var
        var_pred = _gjr_garch_filter(r_arr[fit_end:pred_end], omega, alpha, gamma, beta, init_v)
        sigma_hat[fit_end:pred_end] = np.sqrt(var_pred)
        prev_var = float(var_pred[-1]) if len(var_pred) else v0
    sig_s = pd.Series(sigma_hat, index=ret_series.index)
    sig_med = sig_s.rolling(med_norm_win, min_periods=max(24, med_norm_win // 12)).median().shift(1)
    shock_ratio = (sig_s / sig_med.replace(0.0, np.nan)).to_numpy(dtype=np.float64)
    return sigma_hat, shock_ratio

# ------------------------------------------------------------------------------
# 3. DESEASONALIZED M5 GJR-GARCH, H1 GJR-GARCH BROADCAST & CAUSAL HAR-RV
# ------------------------------------------------------------------------------
def compute_m5_deseasonalized_garch(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    close = df["Close"].astype(float).replace(0.0, np.nan)
    log_ret = np.log((close / close.shift(1)).clip(lower=1e-9)) * 100.0
    dt_utc = pd.to_datetime(df["dt"], utc=True)
    slot_id = (dt_utc.dt.hour * 12 + dt_utc.dt.minute // 5).astype(int)
    abs_ret = log_ret.abs()
    slot_scale = abs_ret.groupby(slot_id).transform(lambda s: s.rolling(20, min_periods=5).median().shift(1))
    global_fallback = abs_ret.rolling(5760, min_periods=288).median().shift(1)
    scale = slot_scale.fillna(global_fallback).replace(0.0, np.nan)
    deseas_ret = (log_ret / scale).clip(-15.0, 15.0)
    return run_rolling_gjr_garch(deseas_ret, warmup=3_000, train_win=6_000, refit_step=6_000, med_norm_win=5_760)

def load_and_compute_h1_garch_for_m5(df_m5: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, str]:
    h1_candidates = [
        Path(globals().get("H1_PATH", "data/raw/XAUUSD_H1_DATA.csv")),
        Path.cwd().parent / globals().get("H1_PATH", "data/raw/XAUUSD_H1_DATA.csv"),
        Path(globals().get("H1_CSV_FALLBACK_PATH", r"C:\GoldRegime_X\data\raw\XAUUSD_H1_DATA.csv")),
    ]
    h1_file = next((p for p in dict.fromkeys(h1_candidates) if p.exists()), None)
    if h1_file is not None:
        with open(h1_file, "r", encoding="utf-8", errors="ignore") as f:
            hdr = f.readline()
        sep = ";" if ";" in hdr else ","
        h1_raw = pd.read_csv(h1_file, sep=sep)
        h1_raw.columns = [c.strip().capitalize() for c in h1_raw.columns]
        dcol = next((c for c in h1_raw.columns if c.lower() in ("date", "time", "datetime", "timestamp")), None)
        if dcol is None:
            raise ValueError(f"No Date/Time column found in {h1_file}: {list(h1_raw.columns)}")
        ts = pd.to_datetime(h1_raw[dcol], format="%Y.%m.%d %H:%M", errors="coerce")
        if ts.isna().mean() > 0.5:
            ts = pd.to_datetime(h1_raw[dcol], errors="coerce")
        h1_raw["dt"] = ts.dt.tz_localize(_SRC_TZ, ambiguous="NaT", nonexistent="NaT").dt.tz_convert(_SES_TZ)
        h1_raw["Close"] = pd.to_numeric(h1_raw["Close"], errors="coerce")
        h1_df = h1_raw.dropna(subset=["dt", "Close"]).sort_values("dt").drop_duplicates("dt", keep="last").reset_index(drop=True)
        min_m5_dt = pd.to_datetime(df_m5["dt"].min(), utc=True) - pd.DateOffset(months=6)
        h1_df = h1_df[h1_df["dt"] >= min_m5_dt].reset_index(drop=True)
        h1_src = f"loaded from {h1_file}"
        h1_conv = _H1_CONV
    else:
        tmp = df_m5[["dt", "Close"]].copy()
        tmp["dt"] = pd.to_datetime(tmp["dt"], utc=True)
        h1_df = tmp.set_index("dt").resample("60min").agg({"Close": "last"}).dropna().reset_index()
        h1_src = "resampled from M5 (XAUUSD_H1_DATA.csv not found)"
        h1_conv = "bar_open"

    h1_close = h1_df["Close"].astype(float).replace(0.0, np.nan)
    h1_ret = np.log((h1_close / h1_close.shift(1)).clip(lower=1e-9)) * 100.0
    h1_sig, h1_ratio = run_rolling_gjr_garch(h1_ret, warmup=500, train_win=2_000, refit_step=750, med_norm_win=480)

    h1_aligned = pd.DataFrame({
        "dt_available": h1_df["dt"] + (pd.Timedelta(minutes=60) if h1_conv == "bar_open" else pd.Timedelta(0)),
        "garch_h1_sigma": h1_sig,
        "garch_h1_shock_ratio": h1_ratio,
    }).sort_values("dt_available")

    m5_keys = pd.DataFrame({
        "_orig_idx": np.arange(len(df_m5)),
        "signal_dt": pd.to_datetime(df_m5["signal_dt"], utc=True),
    }).sort_values("signal_dt")

    merged = pd.merge_asof(m5_keys, h1_aligned, left_on="signal_dt", right_on="dt_available", direction="backward").sort_values("_orig_idx")
    return merged["garch_h1_sigma"].to_numpy(dtype=np.float64), merged["garch_h1_shock_ratio"].to_numpy(dtype=np.float64), f"{h1_src} ({len(h1_df):,} H1 bars)"

def compute_causal_har_rv(df: pd.DataFrame, active_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    close = df["Close"].astype(float).replace(0.0, np.nan)
    r2 = (np.log((close / close.shift(1)).clip(lower=1e-9)) * 100.0) ** 2
    rv_1h = np.sqrt(r2.rolling(12, min_periods=6).sum().clip(lower=0.0))
    rv_1d = np.sqrt((r2.rolling(288, min_periods=72).mean() * 12.0).clip(lower=0.0))
    rv_1w = np.sqrt((r2.rolling(1440, min_periods=288).mean() * 12.0).clip(lower=0.0))
    rv_target_fwd1h = rv_1h.shift(-12)

    X_all = np.column_stack([np.ones(len(df)), rv_1h.to_numpy(float), rv_1d.to_numpy(float), rv_1w.to_numpy(float)])
    y_all = rv_target_fwd1h.to_numpy(dtype=np.float64)
    har_hat = np.full(len(df), np.nan, dtype=np.float64)
    warmup, train_win, refit_step, purge = 3_000, 12_000, 4_000, 12

    for fit_end in range(warmup, len(df), refit_step):
        fit_start = max(0, fit_end - train_win)
        tr_end_purged = max(fit_start, fit_end - purge)
        pred_end = min(fit_end + refit_step, len(df))
        X_tr, y_tr = X_all[fit_start:tr_end_purged], y_all[fit_start:tr_end_purged]
        m_tr = np.isfinite(y_tr) & np.all(np.isfinite(X_tr), axis=1) & active_mask[fit_start:tr_end_purged]
        if m_tr.sum() >= 100:
            beta, *_ = np.linalg.lstsq(X_tr[m_tr], y_tr[m_tr], rcond=None)
            beta[1:] = np.clip(beta[1:], 0.0, 2.0)
            beta[0] = max(float(beta[0]), 0.0)
        else:
            beta = np.array([0.0, 0.5, 0.3, 0.2], dtype=np.float64)
        X_pr = X_all[fit_end:pred_end]
        ok_pr = np.all(np.isfinite(X_pr), axis=1)
        preds = np.full(len(X_pr), np.nan, dtype=np.float64)
        preds[ok_pr] = X_pr[ok_pr] @ beta
        har_hat[fit_end:pred_end] = preds

    har_s = pd.Series(har_hat, index=df.index)
    har_med_20d = har_s.rolling(5_760, min_periods=288).median().shift(1)
    return har_hat, (har_s / har_med_20d.replace(0.0, np.nan)).to_numpy(dtype=np.float64)

# ------------------------------------------------------------------------------
# 4. CAUSALITY AUDIT + COMPUTE ALL ECONOMETRIC SERIES
# ------------------------------------------------------------------------------
_econ_cols = ["garch_m5_shock_ratio", "garch_h1_shock_ratio", "har_rv_shock_ratio"]
_econ_cached = (not FORCE_RECOMPUTE_ECON) and all(c in bt.columns for c in _econ_cols)

if _econ_cached:
    print("[CACHE HIT] Econometric volatility models already attached to `bt`. Skipping recompute.")
else:
    print("Running automated zero-lookahead causality audit for M5 Deseasonalized GJR-GARCH & HAR-RV...")
    _test_n, _cutoff = min(len(bt), 10_000), 7_500
    _sl_orig = bt.iloc[:_test_n].copy()
    _sl_mut = _sl_orig.copy()
    for _c in ["Open", "High", "Low", "Close"]:
        _sl_mut.iloc[_cutoff + 1:, _sl_mut.columns.get_loc(_c)] *= 1000.0

    _, _gm5_o = compute_m5_deseasonalized_garch(_sl_orig)
    _, _gm5_m = compute_m5_deseasonalized_garch(_sl_mut)
    assert np.allclose(_gm5_o[:_cutoff + 1], _gm5_m[:_cutoff + 1], atol=1e-10, equal_nan=True), "[FAIL] Lookahead in M5 GJR-GARCH!"

    _, _har_o = compute_causal_har_rv(_sl_orig, _active_mask_full[:_test_n])
    _, _har_m = compute_causal_har_rv(_sl_mut, _active_mask_full[:_test_n])
    assert np.allclose(_har_o[:_cutoff + 1], _har_m[:_cutoff + 1], atol=1e-10, equal_nan=True), "[FAIL] Lookahead in HAR-RV!"
    print("[PASS] Future-mutation causality test passed for M5 Deseasonalized GJR-GARCH(1,1) & HAR-RV.\n")

    print("Computing Deseasonalized M5 GJR-GARCH(1,1)...")
    bt["garch_m5_sigma"], bt["garch_m5_shock_ratio"] = compute_m5_deseasonalized_garch(bt)

    print("Computing H1 GJR-GARCH(1,1) broadcast to M5 (+60m zero-lookahead shift)...")
    bt["garch_h1_sigma"], bt["garch_h1_shock_ratio"], _h1_info = load_and_compute_h1_garch_for_m5(bt)
    print(f"  [H1 GARCH] Source: {_h1_info}")

    print("Computing Causal Rolling HAR-RV (1h / 1d / 1w)...")
    bt["har_rv_hat"], bt["har_rv_shock_ratio"] = compute_causal_har_rv(bt, _active_mask_full)

# ------------------------------------------------------------------------------
# 5. STRICT 48M DEV-ONLY THRESHOLD CALIBRATION (TAIL CAPS + HURST EXHAUSTION CAP)
# ------------------------------------------------------------------------------
_dev_active = _active_mask_full[:DEV_END_IDX]
TAIL_CAP_QUANTILES = [97.0, 98.0, 98.5, 99.0, 99.5]
HURST_EXHAUSTION_CAPS = [100.0, 92.0, 88.0, 84.0, 80.0]  # Upper cap: blocks parabolic blow-off entries

def _eval_mask_on_dev(allow_mask: np.ndarray) -> tuple[float, float, float]:
    ret_dds, dds, rets = [], [], []
    for spec in _RUN_STRATEGIES:
        base_n = max(len(_dev_trade_cache[spec["Strategy"]]), 1)
        t_dev = run_ml_policy_backtest(spec=spec, simulation_start_idx=0, simulation_end_idx=DEV_END_IDX, ml_allow_mask=allow_mask)
        s = _summarize(t_dev, spec["Strategy"])
        ret_dds.append(s["Net PnL (USD)"] / max(s["Max DD (USD)"], 1.0))
        dds.append(s["%Max DD"])
        rets.append(100.0 * s["Trades"] / base_n)
    return float(np.mean(ret_dds)), float(np.mean(dds)), float(np.mean(rets))

def _calibrate_tail_cap_dev(col_name: str) -> tuple[float, float, np.ndarray]:
    vals_dev = bt[col_name].iloc[:DEV_END_IDX].loc[_dev_active].dropna().to_numpy(dtype=float)
    best_q, best_thr, best_score = 99.0, float(np.nanpercentile(vals_dev, 99.0)), -1e9
    for q in TAIL_CAP_QUANTILES:
        thr = float(np.nanpercentile(vals_dev, q))
        mask = (bt[col_name].fillna(1.0) <= thr).to_numpy(dtype=bool)
        r_dd, mdd, keep_pct = _eval_mask_on_dev(mask)
        if keep_pct >= 94.0 and r_dd > best_score:
            best_score, best_q, best_thr = r_dd, q, thr
    return best_q, round(best_thr, 4), (bt[col_name].fillna(1.0) <= best_thr).to_numpy(dtype=bool)

print("\nCalibrating econometric tail-risk & Hurst exhaustion caps strictly on 48M Dev...")
q_gm5, thr_gm5, GARCH_M5_MASK = _calibrate_tail_cap_dev("garch_m5_shock_ratio")
q_gh1, thr_gh1, GARCH_H1_MASK = _calibrate_tail_cap_dev("garch_h1_shock_ratio")
q_har, thr_har, HAR_RV_MASK   = _calibrate_tail_cap_dev("har_rv_shock_ratio")
q_gk,  thr_gk,  GK_CAP_MASK   = _calibrate_tail_cap_dev("gk_vol_ratio")

# Calibrate Hurst Exhaustion Upper Cap strictly on 48M Dev (blocks climactic blow-off pullbacks)
_hurst_dev_vals = bt["hurst_proxy"].iloc[:DEV_END_IDX].loc[_dev_active].dropna().to_numpy(dtype=float)
best_hq, best_h_thr, best_h_score = 100.0, 1.0, -1e9
for hq in HURST_EXHAUSTION_CAPS:
    h_thr = 1.0 if hq >= 100.0 else float(np.nanpercentile(_hurst_dev_vals, hq))
    mask = (bt["hurst_proxy"].fillna(0.5) <= h_thr).to_numpy(dtype=bool)
    r_dd, mdd, keep_pct = _eval_mask_on_dev(mask)
    if keep_pct >= 78.0 and r_dd > best_h_score:
        best_h_score, best_hq, best_h_thr = r_dd, hq, h_thr

HURST_EXHAUSTION_MASK = (bt["hurst_proxy"].fillna(0.5) <= best_h_thr).to_numpy(dtype=bool)
HURST_GK_MASK = GK_CAP_MASK & HURST_EXHAUSTION_MASK
GARCH_H1_HURST_MASK = GARCH_H1_MASK & HURST_EXHAUSTION_MASK

# Calibrate Orthogonal HMM chop-block threshold strictly on 48M Dev
best_hmm_thr, best_hmm_score = 1.01, -1e9
for p_thr in [1.01, 0.95, 0.90, 0.85]:
    mask = GK_CAP_MASK & (bt["hmm_prob_chop"].fillna(0.0) < p_thr).to_numpy(dtype=bool)
    r_dd, mdd, keep_pct = _eval_mask_on_dev(mask)
    if keep_pct >= 88.0 and r_dd > best_hmm_score:
        best_hmm_score, best_hmm_thr = r_dd, p_thr
HMM_ORTHO_GK_MASK = GK_CAP_MASK & (bt["hmm_prob_chop"].fillna(0.0) < best_hmm_thr).to_numpy(dtype=bool)

_cal_rows = [
    {"Policy": "ATR_CAP_ONLY",        "Feature": "atr_rel_ratio",          "Dev_Quantile": "REF_3.50",                    "Calibrated_Threshold": float(HARD_ATR_REL_CAP)},
    {"Policy": "GARCH_M5_DESEAS",     "Feature": "garch_m5_shock_ratio",   "Dev_Quantile": f"P{q_gm5}",                   "Calibrated_Threshold": thr_gm5},
    {"Policy": "GARCH_H1_BROADCAST",  "Feature": "garch_h1_shock_ratio",   "Dev_Quantile": f"P{q_gh1}",                   "Calibrated_Threshold": thr_gh1},
    {"Policy": "HAR_RV_GATE",         "Feature": "har_rv_shock_ratio",     "Dev_Quantile": f"P{q_har}",                   "Calibrated_Threshold": thr_har},
    {"Policy": "HURST_GK_CAP",        "Feature": "gk_vol_ratio + hurst",   "Dev_Quantile": f"GK<=P{q_gk}, H<=P{best_hq}", "Calibrated_Threshold": f"GK<={thr_gk}, H<={round(best_h_thr, 4)}"},
    {"Policy": "GARCH_H1_HURST_CAP",  "Feature": "garch_h1 + hurst_cap",   "Dev_Quantile": f"H1<=P{q_gh1}, H<=P{best_hq}","Calibrated_Threshold": f"H1<={thr_gh1}, H<={round(best_h_thr, 4)}"},
    {"Policy": "HMM_ORTHO_GK",        "Feature": "gk_vol_ratio + P(CHOP)", "Dev_Quantile": f"GK<=P{q_gk}",                "Calibrated_Threshold": f"GK<={thr_gk}, P(CHOP)<{best_hmm_thr}"},
]
_cal_df = pd.DataFrame(_cal_rows)
_cal_df.to_csv(REPORTS_DIR / "M5_ECON_VOL_CALIBRATION_DEV.csv", index=False)
print("\n=== STRICT 48M DEV-ONLY CALIBRATED THRESHOLDS (FROZEN FOR 12M HOLDOUT) ===")
print(_cal_df.to_string(index=False))

# ------------------------------------------------------------------------------
# 6. 8-WAY HEAD-TO-HEAD BENCHMARK: 48M DEV, UNTOUCHED 12M HOLDOUT & YEARLY STRESS
# ------------------------------------------------------------------------------
ECON_POLICIES = [
    ("BASELINE",           None),
    ("ATR_CAP_ONLY",       ATR_CAP_ALLOW_MASK),
    ("GARCH_M5_DESEAS",    GARCH_M5_MASK),
    ("GARCH_H1_BROADCAST", GARCH_H1_MASK),
    ("HAR_RV_GATE",        HAR_RV_MASK),
    ("HURST_GK_CAP",       HURST_GK_MASK),
    ("GARCH_H1_HURST_CAP", GARCH_H1_HURST_MASK),
    ("HMM_ORTHO_GK",       HMM_ORTHO_GK_MASK),
]

dev_summary_rows, holdout_summary_rows, holdout_trade_logs, full_5y_trade_logs, yearly_stress_rows = [], [], [], [], []
_EXPORT_5Y_LOG_POLICIES = {"BASELINE", "HURST_GK_CAP", "GARCH_H1_HURST_CAP"}
_all_years = sorted(pd.to_datetime(bt["dt"], utc=True).dt.year.unique().tolist())

for spec in _RUN_STRATEGIES:
    sname = spec["Strategy"]
    ses_mode = spec["session_mode"]
    freq_tier = spec.get("Freq_Tier", "UNKNOWN")

    for pol_name, allow_m in ECON_POLICIES:
        full_pol_lbl = f"{sname}__{pol_name}"

        t_dev = run_ml_policy_backtest(spec=spec, simulation_start_idx=0, simulation_end_idx=DEV_END_IDX, ml_allow_mask=allow_m)
        sd = _summarize(t_dev, full_pol_lbl)
        dev_summary_rows.append({
            "Session filter": ses_mode, "Freq_Tier": freq_tier, "Policy": pol_name, "Strategy": full_pol_lbl,
            "Trades": int(sd["Trades"]), "Win Rate (%)": sd["Win Rate (%)"], "Profit Factor": sd["Profit Factor"],
            "Ann. Sharpe": sd["Ann. Sharpe"], "Net PnL (USD)": sd["Net PnL (USD)"], "%Max DD": sd["%Max DD"],
            "Worst Trade Intra-DD (% Acct)": sd["Worst Trade Intra-DD (% Acct)"],
        })

        t_oos = run_ml_policy_backtest(spec=spec, simulation_start_idx=DEV_END_IDX, simulation_end_idx=len(bt), ml_allow_mask=allow_m)
        s = _summarize(t_oos, full_pol_lbl)

        parity_status = "-"
        _c2_lbl = spec.get("cell2_holdout_label")
        if pol_name == "BASELINE" and _c2_lbl in _c2_holdout_ref.index:
            _ref_tr = int(_c2_holdout_ref.loc[_c2_lbl, "Trades"])
            _ref_pnl = float(_c2_holdout_ref.loc[_c2_lbl, "Net PnL (USD)"])
            parity_status = "PARITY_OK" if ((s["Trades"] == _ref_tr) and (abs(s["Net PnL (USD)"] - _ref_pnl) <= 0.05)) else f"DIFF(C2:{_ref_tr}T/${_ref_pnl:.2f})"

        holdout_summary_rows.append({
            "Session filter": ses_mode, "Freq_Tier": freq_tier, "Sizing_Mode": spec.get("Sizing_Mode", "FIXED"),
            "Strategy": full_pol_lbl, "Policy": pol_name,
            "Meets_Min_Trades": "YES" if s["Trades"] >= _HIGH_FREQ_THRESHOLD else "NO",
            "Trades": int(s["Trades"]), "Win Rate (%)": s["Win Rate (%)"], "Profit Factor": s["Profit Factor"],
            "Net PnL (USD)": s["Net PnL (USD)"], "%Net PnL": s["%Net PnL"],
            "Max DD (USD)": s["Max DD (USD)"], "%Max DD": s["%Max DD"],
            "Ret_DD_Ratio": round(s["Net PnL (USD)"] / max(s["Max DD (USD)"], 1.0), 3),
            "Worst Trade Intra-DD (% Acct)": s["Worst Trade Intra-DD (% Acct)"],
            "Ann. Sharpe": s["Ann. Sharpe"],
            "Sharpe (trade-level, nonannualized)": s["Sharpe (trade-level, nonannualized)"],
            "Cell2_Parity": parity_status,
        })
        if not t_oos.empty:
            _lg = t_oos.copy(); _lg.attrs = {}
            _lg.insert(0, "run_label", full_pol_lbl); _lg.insert(1, "run_type", "ECON_VOL_12M_HOLDOUT")
            _lg["session_filter"] = ses_mode; _lg["run_sl_atr"] = spec["sl_atr_mult"]; _lg["run_tp_atr"] = spec["tp_atr_mult"]
            holdout_trade_logs.append(_lg)

        t_5y = run_ml_policy_backtest(spec=spec, simulation_start_idx=0, simulation_end_idx=len(bt), ml_allow_mask=allow_m)
        if not t_5y.empty:
            if pol_name in _EXPORT_5Y_LOG_POLICIES:
                _lg5 = t_5y.copy(); _lg5.attrs = {}
                _lg5.insert(0, "run_label", full_pol_lbl); _lg5.insert(1, "run_type", "ECON_VOL_FULL_5Y")
                _lg5["session_filter"] = ses_mode; _lg5["run_sl_atr"] = spec["sl_atr_mult"]; _lg5["run_tp_atr"] = spec["tp_atr_mult"]
                full_5y_trade_logs.append(_lg5)
            _dts = pd.to_datetime(t_5y["dt"], utc=True)
            _s5y = _summarize(t_5y, full_pol_lbl)
            _yr_row = {
                "Session filter": ses_mode, "Freq_Tier": freq_tier, "Policy": pol_name, "Strategy": full_pol_lbl,
                "Total_Trades": int(len(t_5y)), "Profit Factor": _s5y["Profit Factor"], "Ann. Sharpe": _s5y["Ann. Sharpe"],
                "Total_Net PnL (USD)": round(float(t_5y["account_net_pnl"].sum()), 2),
            }
            for _y in _all_years:
                _sub = t_5y.loc[_dts.dt.year == _y]
                _yr_row[f"{_y}_Trades"] = len(_sub)
                _yr_row[f"{_y}_PnL (USD)"] = round(float(_sub["account_net_pnl"].sum()), 2) if not _sub.empty else 0.0
            yearly_stress_rows.append(_yr_row)

# ------------------------------------------------------------------------------
# 7. EXPORT & PRINT HEAD-TO-HEAD BENCHMARK LEADERBOARDS
# ------------------------------------------------------------------------------
dev_df = pd.DataFrame(dev_summary_rows)
summary_df = pd.DataFrame(holdout_summary_rows)
summary_df.to_csv(REPORTS_DIR / "M5_ECON_VOL_HOLDOUT_SUMMARY.csv", index=False)

if holdout_trade_logs:
    all_oos_logs = pd.concat(holdout_trade_logs, ignore_index=True, sort=False)
    all_oos_logs.to_csv(REPORTS_DIR / "M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv", index=False)
    print(f"\n[EXPORT] Saved 12M Holdout Summary & Trade Log ({len(all_oos_logs):,} rows) -> {REPORTS_DIR}")
if full_5y_trade_logs:
    all_5y_logs = pd.concat(full_5y_trade_logs, ignore_index=True, sort=False)
    all_5y_logs.to_csv(REPORTS_DIR / "M5_ECON_VOL_FULL_5Y_TRADE_LOG.csv", index=False)
    print(f"[EXPORT] Saved Full 5-Year Gated Trade Log ({len(all_5y_logs):,} rows, policies={sorted(_EXPORT_5Y_LOG_POLICIES)}) -> {REPORTS_DIR}")

_agg_cols = dict(
    Configs=("Strategy", "nunique"),
    Avg_Trades_Per_Cfg=("Trades", "mean"),
    Avg_WinRate=("Win Rate (%)", "mean"),
    Avg_PF=("Profit Factor", "mean"),
    Avg_Ann_Sharpe=("Ann. Sharpe", "mean"),
    Avg_NetPnL_USD=("Net PnL (USD)", "mean"),
    Avg_MaxDD_Pct=("%Max DD", "mean"),
    Worst_MaxDD_Pct=("%Max DD", "max"),
    Avg_WorstIntraDD_Pct=("Worst Trade Intra-DD (% Acct)", "mean"),
)

print("\n================ 48M DEV HEAD-TO-HEAD: ECONOMETRIC VOLATILITY & EXHAUSTION GATES ================")
_dev_agg = dev_df.groupby(["Session filter", "Freq_Tier", "Policy"], as_index=False).agg(**_agg_cols).round(3)
_dev_agg["Avg_Trades_Per_Cfg"] = _dev_agg["Avg_Trades_Per_Cfg"].round(0).astype(int)
print(_dev_agg.to_string(index=False))

print("\n================ UNTOUCHED 12M HOLDOUT HEAD-TO-HEAD: ECONOMETRIC VOLATILITY & EXHAUSTION GATES ================")
_oos_agg = summary_df.groupby(["Session filter", "Freq_Tier", "Policy"], as_index=False).agg(
    **_agg_cols, Avg_Ret_DD=("Ret_DD_Ratio", "mean")
).sort_values(["Session filter", "Avg_Ret_DD"], ascending=[True, False]).round(3)
_oos_agg["Avg_Trades_Per_Cfg"] = _oos_agg["Avg_Trades_Per_Cfg"].round(0).astype(int)
print(_oos_agg.to_string(index=False))

print("\n================ DETAILED 12M HOLDOUT TABLE (ALL STRATEGIES x 8 POLICIES — EXACT WHOLE TRADES) ================")
print(summary_df[[
    "Session filter", "Freq_Tier", "Strategy", "Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe",
    "Net PnL (USD)", "%Net PnL", "Max DD (USD)", "%Max DD", "Ret_DD_Ratio",
    "Worst Trade Intra-DD (% Acct)", "Cell2_Parity"
]].to_string(index=False))

if yearly_stress_rows:
    yr_df = pd.DataFrame(yearly_stress_rows)
    yr_df.to_csv(REPORTS_DIR / "M5_ECON_VOL_YEARLY_STRESS_AUDIT.csv", index=False)
    print("\n================ YEAR-BY-YEAR STRESS AUDIT BY POLICY (WHOLE-NUMBER AVG TRADES PER CONFIG) ================")
    _yr_cols = [c for c in yr_df.columns if c.endswith("_PnL (USD)")]
    _yr_agg = yr_df.groupby(["Session filter", "Policy"], as_index=False)[["Total_Trades", "Profit Factor", "Ann. Sharpe", "Total_Net PnL (USD)"] + _yr_cols].mean().round(2)
    _yr_agg["Total_Trades"] = _yr_agg["Total_Trades"].round(0).astype(int)
    _yr_agg = _yr_agg.rename(columns={"Total_Trades": "Avg_5Y_Trades_Per_Cfg"})
    print(_yr_agg.to_string(index=False))

    print("\n================ INDIVIDUAL STRATEGY 5-YEAR AUDIT (TOP POLICIES: BASELINE, HURST_GK_CAP, GARCH_H1_HURST_CAP) ================")
    _top_yr = yr_df[yr_df["Policy"].isin(["BASELINE", "HURST_GK_CAP", "GARCH_H1_HURST_CAP"])]
    print(_top_yr[["Session filter", "Strategy", "Total_Trades", "Profit Factor", "Ann. Sharpe", "Total_Net PnL (USD)"] + _yr_cols].to_string(index=False))
```

### Cell 6 Output

```text
Running automated zero-lookahead causality audit for M5 Deseasonalized GJR-GARCH & HAR-RV...
[PASS] Future-mutation causality test passed for M5 Deseasonalized GJR-GARCH(1,1) & HAR-RV.

Computing Deseasonalized M5 GJR-GARCH(1,1)...
Computing H1 GJR-GARCH(1,1) broadcast to M5 (+60m zero-lookahead shift)...
  [H1 GARCH] Source: loaded from c:\GoldRegime_X\data\raw\XAUUSD_H1_DATA.csv (32,379 H1 bars)
Computing Causal Rolling HAR-RV (1h / 1d / 1w)...

Calibrating econometric tail-risk & Hurst exhaustion caps strictly on 48M Dev...

=== STRICT 48M DEV-ONLY CALIBRATED THRESHOLDS (FROZEN FOR 12M HOLDOUT) ===
            Policy                Feature        Dev_Quantile     Calibrated_Threshold
      ATR_CAP_ONLY          atr_rel_ratio            REF_3.50                      3.5
   GARCH_M5_DESEAS   garch_m5_shock_ratio               P98.5                   2.1547
GARCH_H1_BROADCAST   garch_h1_shock_ratio               P98.0                   2.2441
       HAR_RV_GATE     har_rv_shock_ratio               P99.5                   2.8607
      HURST_GK_CAP   gk_vol_ratio + hurst GK<=P99.0, H<=P92.0    GK<=3.7064, H<=0.6074
GARCH_H1_HURST_CAP   garch_h1 + hurst_cap H1<=P98.0, H<=P92.0    H1<=2.2441, H<=0.6074
      HMM_ORTHO_GK gk_vol_ratio + P(CHOP)           GK<=P99.0 GK<=3.7064, P(CHOP)<0.85

[EXPORT] Saved 12M Holdout Summary & Trade Log (62,178 rows) -> c:\GoldRegime_X\pipeline_verification_bundle\reports
[EXPORT] Saved Full 5-Year Gated Trade Log (70,188 rows, policies=['BASELINE', 'GARCH_H1_HURST_CAP', 'HURST_GK_CAP']) -> c:\GoldRegime_X\pipeline_verification_bundle\reports

================ 48M DEV HEAD-TO-HEAD: ECONOMETRIC VOLATILITY & EXHAUSTION GATES ================
     Session filter         Freq_Tier             Policy  Configs  Avg_Trades_Per_Cfg  Avg_WinRate  Avg_PF  Avg_Ann_Sharpe  Avg_NetPnL_USD  Avg_MaxDD_Pct  Worst_MaxDD_Pct  Avg_WorstIntraDD_Pct
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       ATR_CAP_ONLY       22                 438       56.143   1.207           0.712         353.733         18.763            34.50                 3.731
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR           BASELINE       22                 453       55.709   1.213           0.728         365.608         18.621            34.89                 4.173
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR GARCH_H1_BROADCAST       22                 443       55.704   1.227           0.775         391.977         18.809            32.74                 3.708
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR GARCH_H1_HURST_CAP       22                 422       55.942   1.236           0.771         381.568         18.437            34.46                 3.785
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR    GARCH_M5_DESEAS       22                 438       55.417   1.206           0.688         338.805         18.978            33.08                 4.299
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR        HAR_RV_GATE       22                 439       55.364   1.167           0.569         270.642         20.528            41.83                 4.144
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       HMM_ORTHO_GK       22                 413       56.241   1.229           0.751         365.401         18.359            34.46                 4.055
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       HURST_GK_CAP       22                 408       56.382   1.223           0.715         343.897         18.650            37.91                 4.048
          LONDON_NY LOW_FREQ_<200_TYR       ATR_CAP_ONLY        7                 475       54.816   1.167           0.671         300.016         18.591            26.96                 3.079
          LONDON_NY LOW_FREQ_<200_TYR           BASELINE        7                 494       54.427   1.160           0.663         301.324         18.489            27.16                 3.513
          LONDON_NY LOW_FREQ_<200_TYR GARCH_H1_BROADCAST        7                 481       54.299   1.177           0.710         315.933         18.970            26.40                 3.157
          LONDON_NY LOW_FREQ_<200_TYR GARCH_H1_HURST_CAP        7                 456       54.429   1.174           0.683         301.954         18.437            26.18                 3.196
          LONDON_NY LOW_FREQ_<200_TYR    GARCH_M5_DESEAS        7                 475       54.133   1.141           0.573         254.650         19.689            28.83                 3.614
          LONDON_NY LOW_FREQ_<200_TYR        HAR_RV_GATE        7                 478       54.074   1.119           0.477         208.014         20.661            31.20                 3.533
          LONDON_NY LOW_FREQ_<200_TYR       HMM_ORTHO_GK        7                 449       54.730   1.170           0.663         289.200         19.127            27.46                 3.443
          LONDON_NY LOW_FREQ_<200_TYR       HURST_GK_CAP        7                 440       54.974   1.164           0.640         279.619         18.720            27.03                 3.447
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR       ATR_CAP_ONLY        7                 415       54.424   1.129           0.473         208.539         22.231            30.12                 3.630
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR           BASELINE        7                 429       54.244   1.136           0.501         220.896         21.876            29.81                 3.909
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR GARCH_H1_BROADCAST        7                 425       54.063   1.139           0.514         221.360         22.929            29.87                 3.607
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR GARCH_H1_HURST_CAP        7                 403       54.153   1.119           0.427         185.389         22.739            30.96                 3.773
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR    GARCH_M5_DESEAS        7                 420       53.903   1.094           0.353         154.657         23.897            32.99                 4.043
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR        HAR_RV_GATE        7                 415       53.816   1.081           0.310         133.820         24.753            34.58                 4.059
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR       HMM_ORTHO_GK        7                 392       54.223   1.133           0.473         204.120         22.366            30.59                 3.999
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR       HURST_GK_CAP        7                 385       54.064   1.086           0.320         143.690         24.464            32.53                 4.169

================ UNTOUCHED 12M HOLDOUT HEAD-TO-HEAD: ECONOMETRIC VOLATILITY & EXHAUSTION GATES ================
     Session filter         Freq_Tier             Policy  Configs  Avg_Trades_Per_Cfg  Avg_WinRate  Avg_PF  Avg_Ann_Sharpe  Avg_NetPnL_USD  Avg_MaxDD_Pct  Worst_MaxDD_Pct  Avg_WorstIntraDD_Pct  Avg_Ret_DD
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR GARCH_H1_HURST_CAP       22                 220       55.222   1.623           2.566        1044.264         25.596            49.95                 9.825       4.790
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       HMM_ORTHO_GK       22                 193       54.035   1.550           2.213         898.768         38.358            80.93                15.954       4.262
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       HURST_GK_CAP       22                 222       55.095   1.555           2.344         981.062         30.935            70.17                13.650       4.255
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR GARCH_H1_BROADCAST       22                 231       54.021   1.513           2.255         943.785         41.905            82.90                25.495       3.775
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR        HAR_RV_GATE       22                 232       54.057   1.515           2.259         947.430         35.807            87.89                13.957       3.566
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       ATR_CAP_ONLY       22                 233       54.036   1.494           2.195         933.889         39.136            87.89                16.251       3.520
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR           BASELINE       22                 227       53.046   1.390           1.733         788.201         51.767           100.00                33.846       2.942
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR    GARCH_M5_DESEAS       22                 222       53.149   1.363           1.681         648.495         36.705            87.79                14.941       2.542
          LONDON_NY LOW_FREQ_<200_TYR GARCH_H1_HURST_CAP        7                 231       56.777   1.537           2.647         813.154         21.694            42.68                 8.731       3.807
          LONDON_NY LOW_FREQ_<200_TYR       HMM_ORTHO_GK        7                 202       55.076   1.471           2.216         681.107         32.934            65.30                13.256       3.684
          LONDON_NY LOW_FREQ_<200_TYR       HURST_GK_CAP        7                 234       56.474   1.479           2.403         770.009         26.544            52.60                11.577       3.682
          LONDON_NY LOW_FREQ_<200_TYR        HAR_RV_GATE        7                 242       55.519   1.471           2.423         760.783         27.084            53.68                 9.864       3.358
          LONDON_NY LOW_FREQ_<200_TYR       ATR_CAP_ONLY        7                 244       55.471   1.434           2.267         735.296         32.934            65.30                13.256       3.216
          LONDON_NY LOW_FREQ_<200_TYR GARCH_H1_BROADCAST        7                 242       55.519   1.417           2.150         698.417         40.436            80.46                29.726       3.041
          LONDON_NY LOW_FREQ_<200_TYR           BASELINE        7                 249       55.713   1.410           2.110         747.794         44.954            89.07                30.479       2.927
          LONDON_NY LOW_FREQ_<200_TYR    GARCH_M5_DESEAS        7                 231       53.884   1.304           1.674         492.911         26.866            53.55                10.460       2.187
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR       HMM_ORTHO_GK        7                 150       53.656   1.649           2.239         718.679         22.107            42.72                 9.414       4.725
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR GARCH_H1_HURST_CAP        7                 176       54.809   1.584           2.237         746.913         22.189            42.72                 9.414       3.393
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR       HURST_GK_CAP        7                 176       54.809   1.584           2.237         746.913         22.189            42.72                 9.414       3.393
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR        HAR_RV_GATE        7                 182       54.451   1.593           2.296         767.399         22.453            42.72                 9.414       3.224
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR       ATR_CAP_ONLY        7                 183       54.150   1.560           2.216         742.903         22.429            42.72                 9.414       3.140
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR GARCH_H1_BROADCAST        7                 184       53.859   1.461           1.873         655.489         38.223            74.24                28.011       2.791
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR           BASELINE        7                 187       54.021   1.499           2.013         723.956         45.939            89.35                30.013       2.715
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR    GARCH_M5_DESEAS        7                 175       52.701   1.346           1.493         460.216         24.761            42.72                 9.414       1.950

================ DETAILED 12M HOLDOUT TABLE (ALL STRATEGIES x 8 POLICIES — EXACT WHOLE TRADES) ================
     Session filter         Freq_Tier                                                                            Strategy  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Net PnL  Max DD (USD)  %Max DD  Ret_DD_Ratio  Worst Trade Intra-DD (% Acct) Cell2_Parity
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                                     FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__BASELINE     164         56.10           1.68         2.44         530.87    106.17        103.27    19.25         5.141                          11.61    PARITY_OK
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                                 FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__ATR_CAP_ONLY     160         56.25           1.72         2.51         516.34    103.27         86.30    16.47         5.983                           5.47            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                              FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__GARCH_M5_DESEAS     152         55.26           1.58         2.10         402.21     80.44         81.99    15.77         4.906                           4.48            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                           FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_BROADCAST     158         56.33           1.79         2.69         544.74    108.95         86.30    16.57         6.312                           4.00            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                                  FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__HAR_RV_GATE     160         56.25           1.72         2.51         516.34    103.27         86.30    16.47         5.983                           5.47            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                                 FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__HURST_GK_CAP     150         58.00           1.84         2.72         547.22    109.44         79.74    12.45         6.863                           5.37            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                           FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_HURST_CAP     148         58.11           1.93         2.90         575.63    115.13         79.74    11.86         7.219                           4.00            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                                 FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__HMM_ORTHO_GK     140         56.43           1.76         2.44         484.58     96.92         86.30    16.47         5.615                           5.64            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                                     FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__BASELINE     164         56.10           1.68         2.44        1061.73    212.35        206.54    36.82         5.141                          24.72    PARITY_OK
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                                 FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__ATR_CAP_ONLY     160         56.25           1.72         2.51        1032.67    206.53        172.61    31.49         5.983                           9.63            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                              FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__GARCH_M5_DESEAS     152         55.26           1.58         2.10         804.41    160.88        163.99    30.37         4.905                           8.50            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                           FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_BROADCAST     158         56.33           1.79         2.69        1089.48    217.90        172.61    31.87         6.312                           8.65            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                                  FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__HAR_RV_GATE     160         56.25           1.72         2.51        1032.67    206.53        172.61    31.49         5.983                           9.63            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                                 FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__HURST_GK_CAP     150         58.00           1.84         2.72        1094.44    218.89        159.48    22.54         6.863                           9.33            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                           FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_HURST_CAP     148         58.11           1.93         2.90        1151.25    230.25        159.48    22.81         7.219                           7.70            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                                 FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__HMM_ORTHO_GK     140         56.43           1.76         2.44         969.16    193.83        172.61    31.49         5.615                          10.18            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                                     FIXED_003_DUAL_HYBRID_H1_TREND_TSL150__BASELINE     164         56.10           1.68         2.44        1592.60    318.52        309.81    52.91         5.141                          39.65    PARITY_OK
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                                 FIXED_003_DUAL_HYBRID_H1_TREND_TSL150__ATR_CAP_ONLY     160         56.25           1.72         2.51        1549.01    309.80        258.91    45.25         5.983                          14.41            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                              FIXED_003_DUAL_HYBRID_H1_TREND_TSL150__GARCH_M5_DESEAS     152         55.26           1.58         2.10        1206.62    241.32        245.98    43.93         4.905                          14.38            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                           FIXED_003_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_BROADCAST     158         56.33           1.79         2.69        1634.22    326.84        258.91    46.04         6.312                          14.82            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                                  FIXED_003_DUAL_HYBRID_H1_TREND_TSL150__HAR_RV_GATE     160         56.25           1.72         2.51        1549.01    309.80        258.91    45.25         5.983                          14.41            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                                 FIXED_003_DUAL_HYBRID_H1_TREND_TSL150__HURST_GK_CAP     150         58.00           1.84         2.72        1641.66    328.33        239.22    32.38         6.863                          12.36            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                           FIXED_003_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_HURST_CAP     148         58.11           1.93         2.90        1726.88    345.38        239.22    32.95         7.219                          12.24            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                                 FIXED_003_DUAL_HYBRID_H1_TREND_TSL150__HMM_ORTHO_GK     140         56.43           1.76         2.44        1453.73    290.75        258.91    45.25         5.615                          14.41            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                    DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__BASELINE     153         53.59           1.45         1.68         343.00     68.60        116.58    22.25         2.942                          12.01    PARITY_OK
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__ATR_CAP_ONLY     150         54.00           1.54         1.94         383.42     76.68         99.42    18.97         3.857                           5.62            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR             DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__GARCH_M5_DESEAS     143         53.15           1.43         1.60         292.04     58.41         95.11    18.29         3.071                           4.61            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR          DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__GARCH_H1_BROADCAST     148         54.05           1.62         2.16         422.37     84.47         99.42    19.09         4.248                           4.25            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                 DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__HAR_RV_GATE     150         54.00           1.54         1.94         383.42     76.68         99.42    18.97         3.857                           5.62            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__HURST_GK_CAP     141         55.32           1.64         2.14         416.90     83.38         75.05    14.29         5.555                           5.52            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR          DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__GARCH_H1_HURST_CAP     139         55.40           1.71         2.33         445.30     89.06         74.88    14.38         5.947                           4.25            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__HMM_ORTHO_GK     131         54.20           1.59         1.95         373.58     74.72         99.42    18.97         3.758                           5.81            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                          FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__BASELINE     153         53.59           1.46         1.72         350.88     70.18        116.58    22.25         3.010                          12.01    PARITY_OK
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                      FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__ATR_CAP_ONLY     150         54.00           1.55         1.97         387.59     77.52         99.42    18.97         3.899                           5.62            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                   FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__GARCH_M5_DESEAS     143         53.15           1.43         1.60         292.04     58.41         95.11    18.29         3.071                           4.61            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__GARCH_H1_BROADCAST     148         54.05           1.62         2.15         416.00     83.20         99.42    19.09         4.184                           4.25            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                       FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__HAR_RV_GATE     150         54.00           1.55         1.97         387.59     77.52         99.42    18.97         3.899                           5.62            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                      FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__HURST_GK_CAP     141         55.32           1.63         2.12         410.53     82.11         75.05    14.29         5.470                           5.52            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__GARCH_H1_HURST_CAP     139         55.40           1.71         2.31         438.93     87.79         74.88    14.38         5.862                           4.25            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                      FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__HMM_ORTHO_GK     131         54.20           1.60         1.98         377.75     75.55         99.42    18.97         3.800                           5.81            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                                 FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150__BASELINE     295         51.86           1.31         1.75         476.92     95.38        179.03    32.53         2.664                          13.05    PARITY_OK
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                             FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150__ATR_CAP_ONLY     291         51.55           1.29         1.68         442.64     88.53        190.71    34.65         2.321                          10.85            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                          FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150__GARCH_M5_DESEAS     281         51.25           1.22         1.32         325.20     65.04        190.71    34.64         1.705                          10.84            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                       FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150__GARCH_H1_BROADCAST     288         51.74           1.36         2.01         516.56    103.31        145.19    26.54         3.558                           6.36            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                              FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150__HAR_RV_GATE     291         51.55           1.29         1.68         442.64     88.53        190.71    34.65         2.321                          10.85            -
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                             FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150__HURST_GK_CAP     278         52.16           1.31         1.74         451.98     90.40        152.27    27.67         2.968                           9.94            -
... [325 middle output lines omitted; full data in reports_part_*.md] ...
DUAL_SESSION_HYBRID                  FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150__GARCH_H1_HURST_CAP           720           1.40         1.44               993.61           -8.39           69.73           67.22           38.22            3.08          823.74
DUAL_SESSION_HYBRID                            FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150__BASELINE           778           1.32         1.21              1810.50          -16.77          127.15          157.56           89.19           20.38         1433.01
DUAL_SESSION_HYBRID                        FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150__HURST_GK_CAP           708           1.38         1.33              1854.01           -4.82          160.48          122.27           64.38          -91.14         1602.85
DUAL_SESSION_HYBRID                  FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150__GARCH_H1_HURST_CAP           720           1.40         1.44              1987.23          -16.77          139.46          134.45           76.45            6.16         1647.48
DUAL_SESSION_HYBRID                            FIXED_003_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150__BASELINE           778           1.32         1.21              2715.76          -25.16          190.72          236.33          133.79           30.56         2149.51
DUAL_SESSION_HYBRID                        FIXED_003_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150__HURST_GK_CAP           708           1.38         1.33              2781.01           -7.23          240.71          183.40           96.56         -136.72         2404.27
DUAL_SESSION_HYBRID                  FIXED_003_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150__GARCH_H1_HURST_CAP           720           1.40         1.44              2980.84          -25.16          209.19          201.67          114.67            9.25         2471.22
DUAL_SESSION_HYBRID                 FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M__BASELINE           695           1.24         0.87               595.75           -5.05           51.77           88.68           -7.34           10.41          457.28
DUAL_SESSION_HYBRID             FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M__HURST_GK_CAP           631           1.30         1.02               656.87           -2.87           42.15           79.41            1.56          -42.94          579.56
DUAL_SESSION_HYBRID       FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M__GARCH_H1_HURST_CAP           641           1.33         1.11               710.34           -5.05           48.32           77.13          -17.65            5.71          601.88
DUAL_SESSION_HYBRID           DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M__BASELINE           695           1.21         0.80               595.23           -7.92           54.24          104.30          -17.46           -2.34          464.41
DUAL_SESSION_HYBRID       DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M__HURST_GK_CAP           631           1.24         0.86               597.84           -5.74           32.88           96.38          -36.76          -52.82          563.90
DUAL_SESSION_HYBRID DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M__GARCH_H1_HURST_CAP           641           1.26         0.94               653.58           -7.92           37.49           88.70          -51.46            5.71          581.06
          LONDON_NY                                        DYN_2.0PCT_DD15_SL2.0_TP2.5_LDN_NY__BASELINE           794           1.29         1.24               971.01           -9.54          140.85          119.28           55.08           28.84          636.50
          LONDON_NY                                    DYN_2.0PCT_DD15_SL2.0_TP2.5_LDN_NY__HURST_GK_CAP           721           1.33         1.35               997.28           -3.56          129.18          121.99           81.14           15.95          652.57
          LONDON_NY                              DYN_2.0PCT_DD15_SL2.0_TP2.5_LDN_NY__GARCH_H1_HURST_CAP           735           1.33         1.38               983.42           -9.54          138.67          104.82            2.02           57.79          689.65
          LONDON_NY                                       FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150__BASELINE           795           1.30         1.21               779.20           -7.76           95.74           54.98           38.48           46.62          551.14
          LONDON_NY                                   FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150__HURST_GK_CAP           721           1.34         1.32               776.46           -1.78          103.35           61.11           31.00           23.94          558.84
          LONDON_NY                             FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150__GARCH_H1_HURST_CAP           736           1.37         1.42               826.65           -7.76           98.10           49.94           27.47           62.79          596.11
          LONDON_NY                                       FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150__BASELINE           795           1.30         1.21              1558.40          -15.51          191.48          109.95           76.96           93.23         1102.29
          LONDON_NY                                   FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150__HURST_GK_CAP           721           1.34         1.32              1552.92           -3.56          206.70          122.23           62.01           47.88         1117.67
          LONDON_NY                             FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150__GARCH_H1_HURST_CAP           736           1.37         1.42              1653.30          -15.51          196.20           99.89           54.94          125.58         1192.21
          LONDON_NY                                       FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150__BASELINE           795           1.30         1.21              2337.59          -23.27          287.22          164.93          115.44          139.85         1653.43
          LONDON_NY                                   FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150__HURST_GK_CAP           721           1.34         1.32              2329.38           -5.34          310.04          183.34           93.01           71.81         1676.51
          LONDON_NY                             FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150__GARCH_H1_HURST_CAP           736           1.37         1.42              2479.95          -23.27          294.31          149.83           82.40          188.37         1788.32
          LONDON_NY                                              FIXED_001_SL2.0_TP2.5_LDN_NY__BASELINE           794           1.30         1.18               759.32           -7.76           97.98           57.02           30.65           52.64          528.78
          LONDON_NY                                          FIXED_001_SL2.0_TP2.5_LDN_NY__HURST_GK_CAP           721           1.34         1.31               775.34           -1.78          107.41           63.16           26.32           29.96          550.27
          LONDON_NY                                    FIXED_001_SL2.0_TP2.5_LDN_NY__GARCH_H1_HURST_CAP           735           1.36         1.41               822.81           -7.76          101.66           51.99           20.57           68.81          587.54
          LONDON_NY                                      FIXED_001_SL2.0_TP2.5_LDN_NY_NEWS60M__BASELINE           617           1.27         0.94               562.75           -7.76           51.37           59.99          -25.94          108.70          376.40
          LONDON_NY                                  FIXED_001_SL2.0_TP2.5_LDN_NY_NEWS60M__HURST_GK_CAP           561           1.28         0.97               530.23           -1.78           39.67           75.31          -34.92           67.59          384.36
          LONDON_NY                            FIXED_001_SL2.0_TP2.5_LDN_NY_NEWS60M__GARCH_H1_HURST_CAP           568           1.33         1.14               606.43           -7.76           56.46           58.53          -28.87          106.44          421.63
          LONDON_NY                               FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150_FLAT15M__BASELINE           611           1.24         0.84               480.50           -5.05           47.52           59.95          -39.96           98.82          319.23
          LONDON_NY                           FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150_FLAT15M__HURST_GK_CAP           555           1.26         0.90               484.58           -2.87           24.77           75.28          -43.36           53.86          376.90
          LONDON_NY                     FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150_FLAT15M__GARCH_H1_HURST_CAP           563           1.32         1.09               569.77           -5.05           45.05           58.50          -35.62           92.72          414.17
LONDON_PLUS_OVERLAP                                DYN_2.0PCT_DD15_SL2.0_TP4.0_OVERLAP_TSL150__BASELINE           663           1.33         1.18               864.21           -3.56          102.84          128.95          -26.69           32.90          629.77
LONDON_PLUS_OVERLAP                            DYN_2.0PCT_DD15_SL2.0_TP4.0_OVERLAP_TSL150__HURST_GK_CAP           604           1.30         1.03               674.42           -3.56           52.47           98.38          -57.98           12.41          572.70
LONDON_PLUS_OVERLAP                      DYN_2.0PCT_DD15_SL2.0_TP4.0_OVERLAP_TSL150__GARCH_H1_HURST_CAP           623           1.30         1.04               693.77           -3.56           68.59          107.27          -69.06           27.78          562.74
LONDON_PLUS_OVERLAP                                             FIXED_001_SL2.0_TP4.0_OVERLAP__BASELINE           660           1.33         1.07               698.96           -1.78           97.39           51.18          -33.34          102.06          483.45
LONDON_PLUS_OVERLAP                                         FIXED_001_SL2.0_TP4.0_OVERLAP__HURST_GK_CAP           601           1.37         1.14               702.54           -1.78           79.42           52.50          -36.91           74.97          534.34
LONDON_PLUS_OVERLAP                                   FIXED_001_SL2.0_TP4.0_OVERLAP__GARCH_H1_HURST_CAP           620           1.38         1.17               731.86           -1.78           82.33           48.68          -39.44          107.73          534.34
LONDON_PLUS_OVERLAP                                      FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150__BASELINE           663           1.34         1.12               717.25           -1.78           84.37           59.01           -2.92           37.19          541.38
LONDON_PLUS_OVERLAP                                  FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150__HURST_GK_CAP           604           1.36         1.15               688.78           -1.78           68.55           60.33          -11.64           21.42          551.91
LONDON_PLUS_OVERLAP                            FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150__GARCH_H1_HURST_CAP           623           1.37         1.18               710.36           -1.78           71.96           56.51          -11.09           42.86          551.91
LONDON_PLUS_OVERLAP                                      FIXED_002_SL2.0_TP4.0_OVERLAP_TSL150__BASELINE           663           1.34         1.12              1434.51           -3.56          168.75          118.02           -5.83           74.37         1082.76
LONDON_PLUS_OVERLAP                                  FIXED_002_SL2.0_TP4.0_OVERLAP_TSL150__HURST_GK_CAP           604           1.36         1.15              1377.57           -3.56          137.10          120.66          -23.29           42.85         1103.81
LONDON_PLUS_OVERLAP                            FIXED_002_SL2.0_TP4.0_OVERLAP_TSL150__GARCH_H1_HURST_CAP           623           1.37         1.18              1420.72           -3.56          143.93          113.02          -22.19           85.71         1103.81
LONDON_PLUS_OVERLAP                                      FIXED_003_SL2.0_TP4.0_OVERLAP_TSL150__BASELINE           663           1.34         1.12              2151.76           -5.34          253.12          177.03           -8.75          111.56         1624.14
LONDON_PLUS_OVERLAP                                  FIXED_003_SL2.0_TP4.0_OVERLAP_TSL150__HURST_GK_CAP           604           1.36         1.15              2066.35           -5.34          205.65          180.98          -34.93           64.27         1655.72
LONDON_PLUS_OVERLAP                            FIXED_003_SL2.0_TP4.0_OVERLAP_TSL150__GARCH_H1_HURST_CAP           623           1.37         1.18              2131.08           -5.34          215.89          169.52          -33.28          128.57         1655.72
LONDON_PLUS_OVERLAP                              FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_NEWS60M__BASELINE           504           1.27         0.78               458.11           -1.78           26.02           59.40          -75.87           96.16          354.17
LONDON_PLUS_OVERLAP                          FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_NEWS60M__HURST_GK_CAP           459           1.25         0.73               399.51           -1.78           -1.41           69.91          -80.35           61.96          351.17
LONDON_PLUS_OVERLAP                    FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_NEWS60M__GARCH_H1_HURST_CAP           473           1.28         0.81               447.75           -1.78           21.13           60.48          -66.65           83.40          351.17
LONDON_PLUS_OVERLAP                              FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_FLAT15M__BASELINE           497           1.22         0.66               376.71           -2.87           24.95           63.33          -87.30           88.68          289.91
LONDON_PLUS_OVERLAP                          FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_FLAT15M__HURST_GK_CAP           453           1.23         0.65               354.11           -2.87          -11.71           73.84          -93.93           50.64          338.15
LONDON_PLUS_OVERLAP                    FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_FLAT15M__GARCH_H1_HURST_CAP           467           1.26         0.75               409.68           -2.87           13.83           64.41          -75.90           72.07          338.15
```

---
