# Strategy_Tester2.ipynb — Audit Export (Part 5/10)

## Cell 5 [Code | exec=3]

```python
# ==============================================================================
# CELL 3A: ORTHOGONAL PERSISTENCE (HURST / VR) + GARMAN-KLASS 3-STATE HMM
#          + CSV-DRIVEN EXECUTION ENGINE & 48M DEV REGIME DIAGNOSTICS
# ==============================================================================
import inspect
import re
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

try:
    from hmmlearn.hmm import GaussianHMM
except ImportError as exc:
    raise ImportError(
        "hmmlearn is required for Cell 3A. Install via: pip install hmmlearn"
    ) from exc

# ------------------------------------------------------------------------------
# 1. ENVIRONMENT & CELL 1/2 BINDING (NO HARDCODED STRATEGY PARAMETERS)
# ------------------------------------------------------------------------------
assert "bt" in globals() and isinstance(bt, pd.DataFrame), "Run Cells 1 and 2 first."
assert "_summarize" in globals() and callable(globals()["_summarize"]), "Run Cells 1 and 2 first."
assert "SESSION_MASKS" in globals() and isinstance(SESSION_MASKS, dict) and len(SESSION_MASKS) > 0, "Run Cell 1 first."

if "DUAL_SESSION_HYBRID" not in SESSION_MASKS:
    SESSION_MASKS["DUAL_SESSION_HYBRID"] = SESSION_MASKS["LONDON_NY"]
IN_OVERLAP_MASK = SESSION_MASKS["LONDON_PLUS_OVERLAP"]

FORCE_REFIT_HMM = False                # Set True after data updates to force HMM refit
INCLUDE_DYNAMIC_RISK_STRATEGIES = True # Include both FIXED and DYN strategies from Cell 2 CSVs

REPORTS_DIR = Path(globals().get("REPORT_DIR", Path.cwd() / "reports"))
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

DEV_END_IDX = int(globals()["RESEARCH_END_IDX"])
_PRIMARY_IND = globals().get("PRIMARY_INDICATOR_MODE", "ATR_REL_VOL_ADX")
_MAX_HOLD = int(globals().get("MAX_HOLD", 12))
_HIGH_FREQ_THRESHOLD = int(globals().get("HIGH_FREQ_MIN_HOLDOUT_TRADES", 200))

_C2_SIG_DEFAULTS = {}
if "_run_policy_backtest" in globals() and callable(globals()["_run_policy_backtest"]):
    for _pname, _param in inspect.signature(globals()["_run_policy_backtest"]).parameters.items():
        if _param.default is not inspect.Parameter.empty:
            _C2_SIG_DEFAULTS[_pname] = _param.default

if "EVENT_TIMES_UTC" not in globals():
    _ev_csv = REPORTS_DIR / "M5_SCHEDULED_EVENT_CALENDAR_UTC.csv"
    if _ev_csv.exists():
        _ev_df = pd.read_csv(_ev_csv)
        _ev_col = "event_utc" if "event_utc" in _ev_df.columns else _ev_df.columns[0]
        EVENT_TIMES_UTC = np.sort(
            pd.to_datetime(_ev_df[_ev_col], utc=True).dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
        )

# Orthogonal 3-State HMM Hyperparameters (fit strictly on active Cell 1 session bars)
HMM_WARMUP_ACTIVE = 1_500
HMM_TRAIN_ACTIVE  = 6_000
HMM_REFIT_ACTIVE  = 2_000
HMM_N_STATES = 3
HMM_RANDOM_STATE = 42
HARD_ATR_REL_CAP = 3.50  # Established reference benchmark for ATR_CAP_ONLY

def _clean_opt_float(val):
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return None if not np.isfinite(f) else f

def _clean_opt_int(val):
    f = _clean_opt_float(val)
    return None if f is None else int(round(f))

def _clean_bool(val, default=False):
    if val is None or pd.isna(val):
        return bool(default)
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes"}
    return bool(val)

print(f"[CONFIG] REPORTS_DIR = {REPORTS_DIR.resolve()}")
print(f"[CONFIG] DEV_END_IDX = {DEV_END_IDX:,} / {len(bt):,} bars | Indicator = {_PRIMARY_IND} | MAX_HOLD = {_MAX_HOLD}")
print("[CONFIG] Orthogonal HMM Inputs: Garman-Klass Vol Ratio + Lo-MacKinlay Variance Ratio (Hurst) + Efficiency Ratio")

# ------------------------------------------------------------------------------
# 2. CAUSAL ORTHOGONAL FEATURE BUILDER (PERSISTENCE + GARMAN-KLASS RANGE VOL)
# ------------------------------------------------------------------------------
def _wilder_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

def compute_causal_hmm_features(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal stationary features separating directional persistence from range volatility."""
    open_ = df["Open"].astype(float).replace(0.0, np.nan)
    high  = df["High"].astype(float).replace(0.0, np.nan)
    low   = df["Low"].astype(float).replace(0.0, np.nan)
    close = df["Close"].astype(float).replace(0.0, np.nan)

    # 1. Wilder ATR relative ratio (retained for ATR_CAP_ONLY reference benchmark)
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr14 = _wilder_ema(tr, 14)
    natr14 = (atr14 / close).astype(float)
    natr_med_20d = natr14.rolling(5760, min_periods=288).median().shift(1)
    atr_rel_ratio = (natr14 / natr_med_20d.replace(0.0, np.nan)).astype(float)

    # 2. Garman-Klass (1980) Range Volatility Ratio (~5x lower estimation variance than close-to-close)
    log_hl = np.log((high / low).clip(lower=1e-9))
    log_co = np.log((close / open_).clip(lower=1e-9))
    gk_var = (0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)).clip(lower=0.0)
    gk_vol14 = np.sqrt(_wilder_ema(gk_var, 14).clip(lower=0.0))
    gk_med_20d = gk_vol14.rolling(5760, min_periods=288).median().shift(1)
    gk_vol_ratio = (gk_vol14 / gk_med_20d.replace(0.0, np.nan)).astype(float)

    # 3. Lo-MacKinlay Variance Ratio VR(q=4) & Rolling Hurst Exponent Proxy (48-bar = 4h window)
    #    H > 0.50 => trending/persistent; H < 0.50 => mean-reverting/choppy
    log_ret1 = np.log((close / prev_close).clip(lower=1e-9))
    log_ret4 = np.log((close / close.shift(4)).clip(lower=1e-9))
    var1 = log_ret1.rolling(48, min_periods=24).var()
    var4 = log_ret4.rolling(48, min_periods=24).var()
    vr_ratio = (var4 / (4.0 * var1).replace(0.0, np.nan)).clip(lower=0.05, upper=4.0).astype(float)
    hurst_proxy = (0.5 + np.log(vr_ratio) / (2.0 * np.log(4.0))).clip(0.10, 0.90).astype(float)

    # 4. 1-Hour Kaufman Efficiency Ratio
    net_change = (close - close.shift(12)).abs()
    gross_path = close.diff().abs().rolling(12, min_periods=12).sum()
    efficiency_ratio = (net_change / gross_path.replace(0.0, np.nan)).clip(0.0, 1.0).astype(float)

    return pd.DataFrame(
        {
            "natr14": natr14,
            "atr_rel_ratio": atr_rel_ratio,
            "gk_vol14": gk_vol14,
            "gk_vol_ratio": gk_vol_ratio,
            "vr_ratio": vr_ratio,
            "hurst_proxy": hurst_proxy,
            "efficiency_ratio": efficiency_ratio,
            "_atr14_hmm": atr14,
        },
        index=df.index,
    )

# ------------------------------------------------------------------------------
# 3. ORTHOGONAL SESSION-CONDITIONED WALK-FORWARD HMM + CAUSAL FORWARD FILTER
# ------------------------------------------------------------------------------
HMM_INPUT_COLS = ["gk_vol_ratio", "hurst_proxy", "efficiency_ratio"]

def _fit_robust_scaler(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(X_train, axis=0)
    q75 = np.nanpercentile(X_train, 75, axis=0)
    q25 = np.nanpercentile(X_train, 25, axis=0)
    iqr = np.where((q75 - q25) > 1e-9, (q75 - q25), 1.0)
    return med, iqr

def _transform_robust(X: np.ndarray, med: np.ndarray, iqr: np.ndarray) -> np.ndarray:
    filled = np.where(np.isnan(X), med, X)
    return np.clip((filled - med) / iqr, -10.0, 10.0)

def _canonical_state_order(model: GaussianHMM, X_train_raw: np.ndarray, X_train_scaled: np.ndarray) -> list[int]:
    """Orthogonal state labeling: 2=HIGH_VOL_SHOCK (max gk_vol_ratio), 1=CLEAN_TREND (max hurst), 0=CHOP_MEANREV."""
    raw_states = model.predict(X_train_scaled)
    mean_vol = np.full(HMM_N_STATES, -1e9)
    mean_pers = np.full(HMM_N_STATES, -1e9)

    for s in range(HMM_N_STATES):
        mask = raw_states == s
        if mask.sum() > 0:
            mean_vol[s] = np.nanmean(X_train_raw[mask, 0])   # col 0 = gk_vol_ratio
            mean_pers[s] = np.nanmean(X_train_raw[mask, 1])  # col 1 = hurst_proxy

    shock_state = int(np.argmax(mean_vol))
    rem = [s for s in range(HMM_N_STATES) if s != shock_state]
    if mean_pers[rem[0]] <= mean_pers[rem[1]]:
        chop_state, trend_state = rem[0], rem[1]
    else:
        chop_state, trend_state = rem[1], rem[0]
    return [chop_state, trend_state, shock_state]

def _causal_forward_filter(
    model: GaussianHMM,
    X_scaled: np.ndarray,
    init_prob: np.ndarray | None = None,
) -> np.ndarray:
    n_obs = X_scaled.shape[0]
    n_states = model.n_components
    log_lik = model._compute_log_likelihood(X_scaled)
    transmat = model.transmat_

    probs = np.empty((n_obs, n_states), dtype=np.float64)
    alpha = model.startprob_.copy() if init_prob is None else init_prob.copy()

    for t in range(n_obs):
        if t > 0 or init_prob is not None:
            alpha = alpha @ transmat
        ll = log_lik[t]
        ll = ll - np.max(ll)
        unnorm = alpha * np.exp(ll)
        denom = unnorm.sum()
        alpha = np.full(n_states, 1.0 / n_states) if (denom <= 1e-300 or not np.isfinite(denom)) else (unnorm / denom)
        probs[t] = alpha
    return probs

def run_session_walkforward_hmm(feat_df: pd.DataFrame, active_mask: np.ndarray) -> pd.DataFrame:
    X_all = feat_df[HMM_INPUT_COLS].to_numpy(dtype=np.float64)
    n_bars = len(X_all)

    active_idx = np.flatnonzero(active_mask)
    X_act = X_all[active_idx]
    n_act = len(X_act)

    act_probs = np.full((n_act, HMM_N_STATES), np.nan, dtype=np.float64)
    refit_count = 0
    prev_canonical_prob = None

    for fit_end in range(HMM_WARMUP_ACTIVE, n_act, HMM_REFIT_ACTIVE):
        fit_start = max(0, fit_end - HMM_TRAIN_ACTIVE)
        pred_end = min(fit_end + HMM_REFIT_ACTIVE, n_act)

        X_train_raw = X_act[fit_start:fit_end]
        med, iqr = _fit_robust_scaler(X_train_raw)
        X_train_scaled = _transform_robust(X_train_raw, med, iqr)

        model = GaussianHMM(
            n_components=HMM_N_STATES,
            covariance_type="diag",
            n_iter=60,
            tol=1e-3,
            random_state=HMM_RANDOM_STATE,
        )
        try:
            model.fit(X_train_scaled)
            order = _canonical_state_order(model, X_train_raw, X_train_scaled)

            init_raw = None
            if prev_canonical_prob is not None:
                init_raw = np.zeros(HMM_N_STATES, dtype=np.float64)
                for canon_idx, raw_idx in enumerate(order):
                    init_raw[raw_idx] = prev_canonical_prob[canon_idx]

            X_pred_scaled = _transform_robust(X_act[fit_end:pred_end], med, iqr)
            raw_probs = _causal_forward_filter(model, X_pred_scaled, init_prob=init_raw)
            ordered_probs = raw_probs[:, order]
            act_probs[fit_end:pred_end] = ordered_probs
            prev_canonical_prob = ordered_probs[-1].copy()
            refit_count += 1
        except Exception as e:
            print(f"[WARN] HMM refit failed at active bar {fit_end}: {e}. Carrying forward prior.")
            if prev_canonical_prob is not None:
                act_probs[fit_end:pred_end] = prev_canonical_prob

    full_probs = np.full((n_bars, HMM_N_STATES), np.nan, dtype=np.float64)
    full_probs[active_idx] = act_probs

    p_chop, p_trend, p_shock = full_probs[:, 0], full_probs[:, 1], full_probs[:, 2]
    state = np.where(np.isnan(p_chop), -1, np.argmax(np.nan_to_num(full_probs, nan=-1.0), axis=1))
    entropy = -np.sum(full_probs * np.log(np.clip(full_probs, 1e-12, 1.0)), axis=1) / np.log(HMM_N_STATES)

    print(f"[HMM] Completed {refit_count} orthogonal session refits across {n_act:,} active bars (of {n_bars:,} total).")
    return pd.DataFrame(
        {
            "hmm_prob_chop": p_chop,
            "hmm_prob_trend": p_trend,
            "hmm_prob_shock": p_shock,
            "hmm_state": state.astype(int),
            "hmm_entropy": entropy,
        },
        index=feat_df.index,
    )

# ------------------------------------------------------------------------------
# 4. CAUSALITY AUDIT + FULL ORTHOGONAL HMM RUN
# ------------------------------------------------------------------------------
_hmm_cols = ["hmm_prob_chop", "hmm_prob_trend", "hmm_prob_shock", "hmm_state", "hmm_entropy"]
_active_mask_full = np.logical_or.reduce([np.asarray(m, dtype=bool) for m in SESSION_MASKS.values()])
_hmm_cache_tag = "ORTHO_GK_HURST_SESSION_UNION_" + "_".join(sorted(SESSION_MASKS.keys()))
_already_computed = (
    (not FORCE_REFIT_HMM)
    and (bt.attrs.get("hmm_mode") == _hmm_cache_tag)
    and all(c in bt.columns for c in _hmm_cols + ["gk_vol_ratio", "hurst_proxy", "vr_ratio", "atr_rel_ratio"])
)

if _already_computed:
    print("[CACHE HIT] Orthogonal Hurst+GK HMM already attached to `bt`. Skipping refit.")
else:
    print("Running automated zero-lookahead causality audit for Orthogonal HMM...")
    _test_n = min(len(bt), 12_000)
    _test_slice = bt.iloc[:_test_n].copy()
    _test_active = _active_mask_full[:_test_n]
    _cutoff = 9_000

    _feat_orig = compute_causal_hmm_features(_test_slice)
    _hmm_orig = run_session_walkforward_hmm(_feat_orig, _test_active)

    _mut_slice = _test_slice.copy()
    for _c in ["Open", "High", "Low", "Close"]:
        _mut_slice.iloc[_cutoff + 1:, _mut_slice.columns.get_loc(_c)] *= 1000.0

    _feat_mut = compute_causal_hmm_features(_mut_slice)
    _hmm_mut = run_session_walkforward_hmm(_feat_mut, _test_active)

    _p_cols = ["hmm_prob_chop", "hmm_prob_trend", "hmm_prob_shock"]
    assert np.allclose(
        _hmm_orig.iloc[:_cutoff + 1][_p_cols].to_numpy(),
        _hmm_mut.iloc[:_cutoff + 1][_p_cols].to_numpy(),
        atol=1e-12,
        equal_nan=True,
    ), "[FAIL] Lookahead detected in Orthogonal HMM pipeline!"
    print("[PASS] Future-mutation causality test passed (bit-for-bit identical up to cutoff).\n")

    hmm_feat_df = compute_causal_hmm_features(bt)
    hmm_out_df = run_session_walkforward_hmm(hmm_feat_df, _active_mask_full)

    for col in hmm_feat_df.columns:
        bt[col] = hmm_feat_df[col]
    for col in hmm_out_df.columns:
        bt[col] = hmm_out_df[col]
    bt.attrs["hmm_mode"] = _hmm_cache_tag

    _cache_path = REPORTS_DIR / "M5_HMM_FEATURES_CACHE.csv"
    bt[["natr14", "atr_rel_ratio", "gk_vol14", "gk_vol_ratio", "vr_ratio", "hurst_proxy", "efficiency_ratio"] + _hmm_cols].to_csv(_cache_path)
    print(f"[CACHE] Saved orthogonal HMM + Hurst/GK columns to {_cache_path}")

_state_names = {0: "0_CHOP_MEANREV", 1: "1_CLEAN_TREND", 2: "2_HIGH_VOL_SHOCK"}
for _ses_name, _ses_arr in SESSION_MASKS.items():
    for _split_lbl, _s0, _s1 in [("DEV (48M)", 0, DEV_END_IDX), ("HOLDOUT (12M)", DEV_END_IDX, len(bt))]:
        _m = _ses_arr[_s0:_s1] & (bt["hmm_state"].iloc[_s0:_s1].to_numpy() >= 0)
        _sub = bt.iloc[_s0:_s1].loc[_m]
        if not _sub.empty:
            _vc = _sub["hmm_state"].map(_state_names).value_counts(normalize=True).sort_index() * 100.0
            print(f"  [{_split_lbl} | {_ses_name}] Occupancy: " + " | ".join(f"{k}={v:.1f}%" for k, v in _vc.items()))

# Print state feature centroids on active bars to verify orthogonal separation
_act_hmm = bt.loc[_active_mask_full & (bt["hmm_state"] >= 0)]
print("\n--- Orthogonal HMM State Centroids (Active Session Bars) ---")
print(_act_hmm.groupby("hmm_state")[["gk_vol_ratio", "hurst_proxy", "vr_ratio", "efficiency_ratio", "atr_rel_ratio"]].mean().round(4).to_string())

# ------------------------------------------------------------------------------
# 5. CSV-DRIVEN EXECUTION ENGINE (100% PARITY WITH CELL 1/2, ZERO HARDCODING)
# ------------------------------------------------------------------------------
def run_ml_policy_backtest(
    spec: dict,
    simulation_start_idx: int = 0,
    simulation_end_idx: int | None = None,
    ml_allow_mask=None,
    ml_size_mult=None,
):
    """Exact replica of Cell 2's `_run_policy_backtest` driven 100% by CSV-extracted `spec`."""
    session_mode = str(spec["session_mode"])
    indicator_mode = spec.get("indicator_mode") or _PRIMARY_IND
    sl_atr_mult = float(spec["sl_atr_mult"])
    tp_atr_mult = float(spec["tp_atr_mult"])
    late_ny_tp_atr_mult = _clean_opt_float(spec.get("late_ny_tp_atr_mult"))
    max_hold_bars = int(spec.get("max_hold_bars", _MAX_HOLD))
    be_trigger_r = _clean_opt_float(spec.get("be_trigger_r", _C2_SIG_DEFAULTS.get("be_trigger_r", 1.0)))
    be_lock_r = _clean_opt_float(spec.get("be_lock_r", _C2_SIG_DEFAULTS.get("be_lock_r", 0.15)))
    trail_atr_mult = _clean_opt_float(spec.get("trail_atr_mult"))
    cooldown_bars = int(spec.get("cooldown_bars", _C2_SIG_DEFAULTS.get("cooldown_bars", 3)))
    use_m15_filter = _clean_bool(spec.get("use_m15_filter", _C2_SIG_DEFAULTS.get("use_m15_filter", True)), True)
    use_asian_filter = _clean_bool(spec.get("use_asian_filter", _C2_SIG_DEFAULTS.get("use_asian_filter", True)), True)
    use_triple_barrier = _clean_bool(spec.get("use_triple_barrier", _C2_SIG_DEFAULTS.get("use_triple_barrier", True)), True)
    flatten_daily_close_et = _clean_bool(spec.get("flatten_daily_close_et", _C2_SIG_DEFAULTS.get("flatten_daily_close_et", True)), True)
    use_m15_sweep_complement = _clean_bool(spec.get("use_m15_sweep_complement", False), False)
    m15_sweep_only = _clean_bool(spec.get("m15_sweep_only", False), False)
    use_h1_filter = _clean_bool(spec.get("use_h1_filter", False), False)
    use_orb_complement = _clean_bool(spec.get("use_orb_complement", False), False)
    orb_only = _clean_bool(spec.get("orb_only", False), False)
    adaptive_low_atr_tp_mult = _clean_opt_float(spec.get("adaptive_low_atr_tp_mult"))
    adaptive_atr_threshold = float(spec.get("adaptive_atr_threshold", 3.50))

    event_post_pause_minutes = _clean_opt_float(spec.get("event_post_pause_minutes"))
    _pre_clean = _clean_opt_float(spec.get("event_pre_pause_minutes"))
    event_pre_pause_minutes = 0.0 if _pre_clean is None else _pre_clean
    flatten_before_events = _clean_bool(spec.get("flatten_before_events", False), False)
    _lead_clean = _clean_opt_float(spec.get("event_flatten_lead_minutes"))
    event_flatten_lead_minutes = float(_C2_SIG_DEFAULTS.get("event_flatten_lead_minutes", 5.0)) if _lead_clean is None else _lead_clean

    risk_per_trade_pct = _clean_opt_float(spec.get("risk_per_trade_pct"))
    dd_throttle_pct = _clean_opt_float(spec.get("dd_throttle_pct", _C2_SIG_DEFAULTS.get("dd_throttle_pct", 15.0)))
    dd_throttle_factor = float(spec.get("dd_throttle_factor", _C2_SIG_DEFAULTS.get("dd_throttle_factor", 0.5)))
    max_lots = float(spec.get("max_lots", _C2_SIG_DEFAULTS.get("max_lots", 5.0)))

    l_sig = long_signal_base.copy()
    s_sig = short_signal_base.copy()
    if indicator_mode not in INDICATOR_FILTERS:
        raise ValueError(f"Unknown indicator_mode={indicator_mode!r}")
    _il, _is = INDICATOR_FILTERS[indicator_mode]
    if _il is not None:
        l_sig &= _il
        s_sig &= _is
    if session_mode not in SESSION_MASKS:
        raise ValueError(f"Unknown session_mode={session_mode!r}; available={list(SESSION_MASKS)}")
    _session_mask = SESSION_MASKS[session_mode]
    l_sig &= _session_mask
    s_sig &= _session_mask
    if use_m15_filter:
        l_sig &= (M15_REG == 1)
        s_sig &= (M15_REG == -1)
    if use_h1_filter and "H1_REG" in globals():
        l_sig &= (H1_REG == 1)
        s_sig &= (H1_REG == -1)
    if use_asian_filter:
        l_sig &= ASIAN_L
        s_sig &= ASIAN_S

    sig = np.where(l_sig, 1, np.where(s_sig, -1, 0))
    if (m15_sweep_only or use_m15_sweep_complement) and "M15_SWEEP_L" in globals():
        _sw_l = M15_SWEEP_L.copy() & _session_mask
        _sw_s = M15_SWEEP_S.copy() & _session_mask
        _sw_sig = np.where(_sw_l, 1, np.where(_sw_s, -1, 0))
        sig = _sw_sig if m15_sweep_only else np.where(sig != 0, sig, _sw_sig)
    if (orb_only or use_orb_complement) and "ORB_L" in globals():
        _ol = ORB_L.copy()
        _os = ORB_S.copy()
        if use_h1_filter and "H1_REG" in globals():
            _ol &= (H1_REG == 1)
            _os &= (H1_REG == -1)
        _osig = np.where(_ol, 1, np.where(_os, -1, 0))
        sig = _osig if orb_only else np.where(sig != 0, sig, _osig)
    sig[IS_MARKET_LOCKED] = 0
    if flatten_daily_close_et:
        sig[(ET_MIN >= DAILY_CLOSE_BLOCK_ET_MIN) & (ET_MIN < 18 * 60)] = 0
    if event_post_pause_minutes is not None and "EVENT_TIMES_UTC" in globals() and len(EVENT_TIMES_UTC):
        _sig_times = pd.to_datetime(SIGNAL_DTS, utc=True).tz_localize(None).to_numpy(dtype="datetime64[ns]")
        _event_pos = np.searchsorted(EVENT_TIMES_UTC, _sig_times, side="left")
        _event_prev = np.maximum(_event_pos - 1, 0)
        _event_next = np.minimum(_event_pos, len(EVENT_TIMES_UTC) - 1)
        _pre_sec = int(round(event_pre_pause_minutes * 60))
        _post_sec = int(round(event_post_pause_minutes * 60))
        _before = (
            (_event_pos < len(EVENT_TIMES_UTC))
            & ((EVENT_TIMES_UTC[_event_next] - _sig_times).astype("timedelta64[s]").astype(np.int64) >= 0)
            & ((EVENT_TIMES_UTC[_event_next] - _sig_times).astype("timedelta64[s]").astype(np.int64) <= _pre_sec)
        )
        _after = (
            (_sig_times >= EVENT_TIMES_UTC[0])
            & ((_sig_times - EVENT_TIMES_UTC[_event_prev]).astype("timedelta64[s]").astype(np.int64) >= 0)
            & ((_sig_times - EVENT_TIMES_UTC[_event_prev]).astype("timedelta64[s]").astype(np.int64) <= _post_sec)
        )
        sig[_before | _after] = 0

    if ml_allow_mask is not None:
        sig = np.where(ml_allow_mask, sig, 0)

    n_bars = len(sig)
    simulation_start_idx = max(0, int(simulation_start_idx))
    simulation_end_idx = n_bars if simulation_end_idx is None else min(n_bars, int(simulation_end_idx))
    candidate_indices = np.flatnonzero(
        (sig != 0) & (np.arange(n_bars) >= simulation_start_idx) & (np.arange(n_bars) < simulation_end_idx)
    )

    records = []
    next_free_idx = 0
    censored_tail_signals = 0
    account_balance = INITIAL_ACCOUNT_BALANCE_USD
    run_peak_equity = INITIAL_ACCOUNT_BALANCE_USD
    leverage_tier = None

    for idx in candidate_indices:
        if idx < next_free_idx:
            continue
        if account_balance > run_peak_equity:
            run_peak_equity = account_balance
        entry_idx = idx + 1
        if IS_MARKET_LOCKED[entry_idx] or (flatten_daily_close_et and DAILY_CLOSE_BLOCK_ET_MIN <= ET_MIN[entry_idx] < 18 * 60):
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

        sl_dist = sl_atr_mult * atr_val
        mult = float(ml_size_mult[idx]) if ml_size_mult is not None else 1.0
        if risk_per_trade_pct is not None:
            _dd_now = (100.0 * (run_peak_equity - account_balance) / run_peak_equity) if run_peak_equity > 0 else 0.0
            _eff_risk_pct = risk_per_trade_pct * (dd_throttle_factor if (dd_throttle_pct is not None and _dd_now >= dd_throttle_pct) else 1.0) * mult
            _unit_risk = (sl_dist + spread_cost) * BROKER_CONTRACT_SIZE_OZ_PER_LOT
            _raw_lots = (account_balance * (_eff_risk_pct / 100.0)) / _unit_risk if _unit_risk > 0 else FIXED_LOT_SIZE
            lots = max(BROKER_MIN_LOT, min(max_lots, BROKER_MAX_LOT, float(np.floor(_raw_lots / BROKER_LOT_STEP) * BROKER_LOT_STEP)))
            lots = round(lots, 2)
            qty_oz = lots * BROKER_CONTRACT_SIZE_OZ_PER_LOT
        else:
            _base_lot = _clean_opt_float(spec.get("fixed_lot_size"))
            _base_lot = FIXED_LOT_SIZE if _base_lot is None else _base_lot
            lots = round(_base_lot * mult, 4)
            qty_oz = lots * BROKER_CONTRACT_SIZE_OZ_PER_LOT

        effective_leverage, leverage_tier = _valetax_effective_leverage(account_balance, DTS[entry_idx], leverage_tier)
        if effective_leverage <= 0:
            continue
        margin_used = entry_price * qty_oz / effective_leverage

        _eff_tp_mult = (float(late_ny_tp_atr_mult) if (late_ny_tp_atr_mult is not None and not IN_OVERLAP_MASK[idx]) else float(tp_atr_mult))
        if adaptive_low_atr_tp_mult is not None and atr_val < adaptive_atr_threshold:
            _eff_tp_mult = min(_eff_tp_mult, float(adaptive_low_atr_tp_mult))
        if use_triple_barrier:
            tp_dist = _eff_tp_mult * atr_val
            initial_stop_price = (entry_price - sl_dist) if direction == 1 else (entry_price + sl_dist)
            tp_price = (entry_price + tp_dist) if direction == 1 else (entry_price - tp_dist)
            curr_sl = initial_stop_price
            be_trigger_dist = min(be_trigger_r * sl_dist, 0.80 * tp_dist) if be_trigger_r is not None else None
        else:
            initial_stop_price = np.nan
            tp_price = None
            curr_sl = None
            be_trigger_dist = (be_trigger_r * sl_dist) if be_trigger_r is not None else None

        be_active = False
        tsl_active = False
        best_fav_px = entry_price
        margin_call_observed = False
        max_adverse_move_usd = 0.0
        trade_peak_equity = account_balance
        exit_idx = entry_idx + max_hold_bars - 1
        exit_price = CLOSES[exit_idx]
        exit_reason = "TIME"

        for step in range(max_hold_bars):
            bar = entry_idx + step
            bar_high, bar_low = HIGHS[bar], LOWS[bar]
            if IS_HOLIDAY[bar]:
                exit_idx, exit_price, exit_reason = bar, OPENS[bar], "HOLIDAY_FLAT"
                break
            if (ET_DOW[bar] in (5, 6)) or (ET_DOW[bar] == 4 and ET_MIN[bar] >= WEEKEND_FLATTEN_ET_MIN):
                exit_idx, exit_price, exit_reason = bar, OPENS[bar], "WEEKEND_FLAT"
                break
            if flatten_daily_close_et and (DAILY_CLOSE_FLATTEN_ET_MIN <= ET_MIN[bar] < 18 * 60):
                exit_idx, exit_price, exit_reason = bar, OPENS[bar], "DAILY_CLOSE_FLAT"
                break
            if flatten_before_events and "EVENT_TIMES_UTC" in globals() and len(EVENT_TIMES_UTC):
                _bar_time = np.datetime64(pd.Timestamp(DTS[bar]).to_datetime64(), "ns")
                _next_event_idx = np.searchsorted(EVENT_TIMES_UTC, _bar_time, side="left")
                if _next_event_idx < len(EVENT_TIMES_UTC):
                    _mins_to_event = (EVENT_TIMES_UTC[_next_event_idx] - _bar_time).astype("timedelta64[s]").astype(int) / 60.0
                    if 0 <= _mins_to_event <= event_flatten_lead_minutes:
                        exit_idx, exit_price, exit_reason = bar, OPENS[bar], "NEWS_FLAT"
                        break

            if direction == 1:
                hit_sl = curr_sl is not None and bar_low <= curr_sl
                hit_tp = use_triple_barrier and bar_high >= tp_price
            else:
                hit_sl = curr_sl is not None and bar_high >= curr_sl
                hit_tp = use_triple_barrier and bar_low <= tp_price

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

            close_mark = max(0.0, account_balance + qty_oz * (direction * (CLOSES[bar] - entry_price) - spread_cost))
            trade_peak_equity = max(trade_peak_equity, close_mark)

            if direction == 1:
                best_fav_px = max(best_fav_px, bar_high)
                favorable = best_fav_px - entry_price
            else:
                best_fav_px = min(best_fav_px, bar_low)
                favorable = entry_price - best_fav_px
            if be_trigger_dist is not None and not be_active and favorable >= be_trigger_dist:
                _lock_r = 0.0 if be_lock_r is None else be_lock_r
                _be_px = entry_price + _lock_r * sl_dist if direction == 1 else entry_price - _lock_r * sl_dist
                curr_sl = _be_px if curr_sl is None else (max(curr_sl, _be_px) if direction == 1 else min(curr_sl, _be_px))
                be_active = True
            if trail_atr_mult is not None and be_active and favorable >= sl_dist:
                _td = trail_atr_mult * atr_val
                _cand = best_fav_px - _td if direction == 1 else best_fav_px + _td
                if curr_sl is None or (direction == 1 and _cand > curr_sl) or (direction == -1 and _cand < curr_sl):
                    curr_sl = _cand
                    tsl_active = True

        if not use_triple_barrier and exit_reason == "TIME" and exit_idx == entry_idx + max_hold_bars - 1:
            exit_idx = entry_idx + max_hold_bars
            exit_price = OPENS[exit_idx]

        gross_pnl = direction * (exit_price - entry_price) * qty_oz
        commission_cost = BROKER_COMMISSION_USD_PER_LOT * lots
        slippage_cost = (BROKER_ENTRY_SLIPPAGE_POINTS + BROKER_EXIT_SLIPPAGE_POINTS) * BROKER_TICK_SIZE * qty_oz
        net_pnl = gross_pnl - spread_cost * qty_oz - commission_cost - slippage_cost
        balance_before = account_balance
        account_net_pnl = max(-balance_before, net_pnl)
        if net_pnl < -balance_before:
            exit_reason = "INSOLVENCY_STOP"
        account_balance = max(0.0, balance_before + account_net_pnl)
        run_peak_equity = max(run_peak_equity, trade_peak_equity, account_balance)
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
            "initial_stop_price": initial_stop_price,
            "target_price": tp_price if tp_price is not None else np.nan,
            "be_trigger_r": be_trigger_r, "be_lock_r": be_lock_r, "trail_atr_mult": trail_atr_mult,
            "be_activated": bool(be_active), "tsl_activated": bool(tsl_active),
            "stop_price_at_exit": exit_price if exit_reason in {"BE", "TSL", "SL", "MARGIN_STOP_OUT", "INSOLVENCY_STOP"} else np.nan,
            "bars_held": int(exit_idx - entry_idx + 1), "exit_reason": exit_reason,
            "spread_usd": spread_cost, "commission_usd": commission_cost,
            "slippage_usd": slippage_cost, "gross_pnl": gross_pnl, "net_pnl": net_pnl,
            "lots": round(lots, 4), "qty_oz": qty_oz, "risk_mult": round(mult, 4),
            "margin_used_usd": margin_used, "effective_leverage": effective_leverage,
            "leverage_tier": leverage_tier, "margin_call_observed": margin_call_observed,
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
    win_len = simulation_end_idx - simulation_start_idx
    equity_values = np.full(win_len, INITIAL_ACCOUNT_BALANCE_USD, dtype=float)
    realized_balance = INITIAL_ACCOUNT_BALANCE_USD
    prev_rel_exit = -1
    for tr in trades.itertuples(index=False):
        rel_entry = int(tr.entry_idx) - simulation_start_idx
        rel_exit = int(tr.exit_idx) - simulation_start_idx
        equity_values[prev_rel_exit + 1:rel_entry] = realized_balance
        for bar_rel in range(rel_entry, rel_exit):
            bar_abs = bar_rel + simulation_start_idx
            floating = tr.dir * (CLOSES[bar_abs] - tr.entry_price) * tr.qty_oz - tr.spread_usd * tr.qty_oz
            equity_values[bar_rel] = max(0.0, tr.account_balance_before + floating)
        equity_values[rel_exit] = max(0.0, tr.account_balance_after)
        realized_balance = max(0.0, tr.account_balance_after)
        prev_rel_exit = rel_exit
    equity_values[prev_rel_exit + 1:] = realized_balance

    equity_curve = pd.DataFrame({
        "bar_idx": np.arange(simulation_start_idx, simulation_end_idx),
        "dt": DTS[simulation_start_idx:simulation_end_idx],
        "equity_usd": equity_values,
    })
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

# ------------------------------------------------------------------------------
# 6. 100% CSV-DRIVEN STRATEGY LOADER & 48M DEV ORTHOGONAL REGIME DIAGNOSTICS
# ------------------------------------------------------------------------------
def load_specs_from_cell2_csvs(reports_dir: Path, include_dynamic: bool = True) -> list[dict]:
    summary_path = reports_dir / "M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_SUMMARY.csv"
    tradelog_path = reports_dir / "M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv"
    assert summary_path.exists(), f"Missing {summary_path}. Run Cell 2 first."
    assert tradelog_path.exists(), f"Missing {tradelog_path}. Run Cell 2 first."

    meta_df = pd.read_csv(summary_path)
    tlog_df = pd.read_csv(tradelog_path, low_memory=False)
    tlog_groups = {str(k): g for k, g in tlog_df.groupby("run_label", sort=False)} if "run_label" in tlog_df.columns else {}

    _default_pre_pause = int(_C2_SIG_DEFAULTS.get("event_pre_pause_minutes", 15))
    _default_flat_lead = int(_C2_SIG_DEFAULTS.get("event_flatten_lead_minutes", 5))
    _news_csv = reports_dir / "M5_WALK_FORWARD_NEWS_POLICY_SUMMARY.csv"
    if _news_csv.exists():
        _ndf = pd.read_csv(_news_csv)
        if "Pre-event entry pause (min)" in _ndf.columns:
            _ep60 = _ndf[_ndf["News policy"].astype(str).str.contains("ENTRY_PAUSE_60M", na=False)] if "News policy" in _ndf.columns else _ndf
            _pos_pre = _ep60["Pre-event entry pause (min)"].dropna()
            _pos_pre = _pos_pre[_pos_pre > 0]
            if not _pos_pre.empty:
                _default_pre_pause = int(round(float(_pos_pre.iloc[0])))
        if "Flatten lead (min)" in _ndf.columns and _ndf["Flatten lead (min)"].notna().any():
            _default_flat_lead = int(round(float(_ndf["Flatten lead (min)"].dropna().iloc[0])))

    specs = []
    for _, r in meta_df.iterrows():
        lbl = str(r["Strategy"])
        g = tlog_groups.get(lbl, pd.DataFrame())

        ses = str(r["Session filter"]) if "Session filter" in r and pd.notna(r["Session filter"]) else str(g["session_filter"].iloc[0])
        sl = float(r["Frozen SL_ATR"]) if "Frozen SL_ATR" in r and pd.notna(r["Frozen SL_ATR"]) else float(g["run_sl_atr"].iloc[0])
        tp = float(r["Frozen TP_ATR"]) if "Frozen TP_ATR" in r and pd.notna(r["Frozen TP_ATR"]) else float(g["run_tp_atr"].iloc[0])
        late_ny_tp = _clean_opt_float(r["Late_NY_TP_ATR"]) if "Late_NY_TP_ATR" in r else (2.5 if "DUAL_HYBRID" in lbl else None)

        be_trig = _clean_opt_float(g["be_trigger_r"].dropna().iloc[0]) if ("be_trigger_r" in g.columns and g["be_trigger_r"].notna().any()) else _clean_opt_float(_C2_SIG_DEFAULTS.get("be_trigger_r", 1.0))
        be_lock = _clean_opt_float(g["be_lock_r"].dropna().iloc[0]) if ("be_lock_r" in g.columns and g["be_lock_r"].notna().any()) else _clean_opt_float(_C2_SIG_DEFAULTS.get("be_lock_r", 0.15))
        trail = _clean_opt_float(g["trail_atr_mult"].dropna().iloc[0]) if ("trail_atr_mult" in g.columns and g["trail_atr_mult"].notna().any()) else None

        is_dyn = (("lots" in g.columns and g["lots"].nunique(dropna=True) > 1) or bool(re.search(r"DYN_(\d+(?:\.\d+)?)PCT", lbl)))
        if is_dyn and not include_dynamic:
            continue
        _dyn_m = re.search(r"DYN_(\d+(?:\.\d+)?)PCT", lbl)
        _dd_m = re.search(r"DD(\d+(?:\.\d+)?)", lbl)
        risk_pct = float(_dyn_m.group(1)) if _dyn_m else None
        _fx_m = re.search(r"FIXED_(\d{3})", lbl)
        if risk_pct is not None:
            fixed_lot = None
        elif _fx_m:
            fixed_lot = round(int(_fx_m.group(1)) / 100.0, 2)
        elif "lots" in g.columns and g["lots"].notna().any():
            fixed_lot = round(float(g["lots"].dropna().iloc[0]), 2)
        else:
            fixed_lot = FIXED_LOT_SIZE
        dd_throt = float(_dd_m.group(1)) if _dd_m else _clean_opt_float(_C2_SIG_DEFAULTS.get("dd_throttle_pct", 15.0))

        _fp_m = re.search(r"FP_NEWS(\d+)M", lbl)
        _news_m = re.search(r"(?<!FP_)NEWS(\d+)M", lbl)
        _flat_m = re.search(r"FLAT(\d+)M", lbl)
        has_flat_exits = ("exit_reason" in g.columns and (g["exit_reason"] == "NEWS_FLAT").any())
        if _fp_m is not None:
            _win = int(_fp_m.group(1))
            # Add 1-bar (5m) M5 granularity safety buffer so exits/entries never touch inclusive +/-10m boundary
            pre_pause = _win + 10
            post_pause = _win + 5
            flatten_ev = True
            flat_lead = _win + 5
        else:
            flatten_ev = (_flat_m is not None) or has_flat_exits
            flat_lead = int(_flat_m.group(1)) if _flat_m else _default_flat_lead
            if _news_m is not None:
                post_pause = int(_news_m.group(1))
                pre_pause = _default_pre_pause
            elif flatten_ev:
                post_pause = 60
                pre_pause = flat_lead + 5
            else:
                post_pause = None
                pre_pause = 0

        short_name = re.sub(r"^HOLDOUT_\d+M_", "", lbl)
        use_h1 = ("H1_TREND" in lbl)
        use_orb = ("_ORB_" in lbl)
        _adap_m = re.search(r"ADAP_TP(\d+(?:\.\d+)?)", lbl)
        adap_tp = float(_adap_m.group(1)) if _adap_m else None
        _hold_m = re.search(r"HOLD(\d+)", lbl)
        hold_bars = int(_hold_m.group(1)) if _hold_m else _MAX_HOLD
        specs.append({
            "Strategy": short_name,
            "cell2_holdout_label": lbl,
            "Sizing_Mode": "DYNAMIC" if risk_pct is not None else "FIXED",
            "session_mode": ses,
            "indicator_mode": _PRIMARY_IND,
            "sl_atr_mult": sl,
            "tp_atr_mult": tp,
            "late_ny_tp_atr_mult": late_ny_tp,
            "max_hold_bars": hold_bars,
            "use_h1_filter": use_h1,
            "use_orb_complement": use_orb,
            "orb_only": False,
            "adaptive_low_atr_tp_mult": adap_tp,
            "adaptive_atr_threshold": 3.50,
            "be_trigger_r": be_trig,
            "be_lock_r": be_lock,
            "trail_atr_mult": trail,
            "cooldown_bars": int(_C2_SIG_DEFAULTS.get("cooldown_bars", 3)),
            "event_pre_pause_minutes": pre_pause,
            "event_post_pause_minutes": post_pause,
            "flatten_before_events": flatten_ev,
            "event_flatten_lead_minutes": flat_lead,
            "fixed_lot_size": fixed_lot,
            "risk_per_trade_pct": risk_pct,
            "dd_throttle_pct": dd_throt,
            "dd_throttle_factor": float(_C2_SIG_DEFAULTS.get("dd_throttle_factor", 0.5)),
            "max_lots": float(_C2_SIG_DEFAULTS.get("max_lots", 5.0)),
            "use_m15_filter": True,
            "use_asian_filter": True,
            "use_triple_barrier": True,
            "flatten_daily_close_et": True,
            "m15_sweep_only": ("M15_SWEEP_ONLY" in lbl),
            "use_m15_sweep_complement": (("_SWEEP" in lbl) and ("M15_SWEEP_ONLY" not in lbl)),
        })
    return specs

_candidate_specs = load_specs_from_cell2_csvs(REPORTS_DIR, include_dynamic=INCLUDE_DYNAMIC_RISK_STRATEGIES)
assert len(_candidate_specs) > 0, "No strategies discovered from Cell 2 CSVs."

ATR_CAP_ALLOW_MASK = (bt["atr_rel_ratio"].fillna(1.0) <= HARD_ATR_REL_CAP).to_numpy(dtype=bool)

_dev_end_ts = pd.Timestamp(bt["dt"].iloc[DEV_END_IDX - 1])
_dev_24m_cut = _dev_end_ts - pd.DateOffset(months=24)
_dev_years = max((_dev_end_ts - pd.Timestamp(bt["dt"].iloc[0])).total_seconds() / (365.25 * 86400.0), 1e-6)

_dev_rank_rows = []
_dev_trade_cache = {}
for spec in _candidate_specs:
    _t_dev = run_ml_policy_backtest(spec=spec, simulation_start_idx=0, simulation_end_idx=DEV_END_IDX)
    _s = _summarize(_t_dev, spec["Strategy"])
    _ret_dd = round(_s["Net PnL (USD)"] / max(_s["Max DD (USD)"], 1.0), 3)
    _t_per_yr_48m = round(_s["Trades"] / _dev_years, 1)
    _n_last24m = int((pd.to_datetime(_t_dev["dt"], utc=True) >= _dev_24m_cut).sum()) if not _t_dev.empty else 0
    _t_per_yr_24m = round(_n_last24m / 2.0, 1)
    _freq_tier = f"HIGH_FREQ_>={_HIGH_FREQ_THRESHOLD}_TYR" if _t_per_yr_24m >= _HIGH_FREQ_THRESHOLD else f"LOW_FREQ_<{_HIGH_FREQ_THRESHOLD}_TYR"
    spec["Freq_Tier"] = _freq_tier
    spec["Dev_48M_T/Yr"] = _t_per_yr_48m
    spec["Dev_Last24M_T/Yr"] = _t_per_yr_24m
    _dev_trade_cache[spec["Strategy"]] = _t_dev
    _dev_rank_rows.append({
        **spec,
        "Session filter": spec["session_mode"],
        "Trades": _s["Trades"],
        "Win Rate (%)": _s["Win Rate (%)"],
        "Profit Factor": _s["Profit Factor"],
        "Ann. Sharpe": _s["Ann. Sharpe"],
        "Net PnL (USD)": _s["Net PnL (USD)"],
        "Max DD (USD)": _s["Max DD (USD)"],
        "%Max DD": _s["%Max DD"],
        "Dev_Ret_DD": _ret_dd,
    })

_dev_rank_df = pd.DataFrame(_dev_rank_rows).sort_values(
    ["Session filter", "Freq_Tier", "Dev_Ret_DD", "Profit Factor"],
    ascending=[True, True, False, False],
).reset_index(drop=True)

SELECTED_STRATEGIES = []
for _rec in _dev_rank_df.to_dict(orient="records"):
    _rec["trail_atr_mult"] = _clean_opt_float(_rec.get("trail_atr_mult"))
    _rec["late_ny_tp_atr_mult"] = _clean_opt_float(_rec.get("late_ny_tp_atr_mult"))
    _rec["be_trigger_r"] = _clean_opt_float(_rec.get("be_trigger_r"))
    _rec["be_lock_r"] = _clean_opt_float(_rec.get("be_lock_r"))
    _rec["fixed_lot_size"] = _clean_opt_float(_rec.get("fixed_lot_size"))
    _rec["risk_per_trade_pct"] = _clean_opt_float(_rec.get("risk_per_trade_pct"))
    _rec["dd_throttle_pct"] = _clean_opt_float(_rec.get("dd_throttle_pct"))
    _rec["event_post_pause_minutes"] = _clean_opt_int(_rec.get("event_post_pause_minutes"))
    _pre_v = _clean_opt_int(_rec.get("event_pre_pause_minutes"))
    _rec["event_pre_pause_minutes"] = 0 if _pre_v is None else _pre_v
    _lead_v = _clean_opt_int(_rec.get("event_flatten_lead_minutes"))
    _rec["event_flatten_lead_minutes"] = 5 if _lead_v is None else _lead_v
    _rec["flatten_before_events"] = _clean_bool(_rec.get("flatten_before_events", False), False)
    _rec["use_h1_filter"] = _clean_bool(_rec.get("use_h1_filter", False), False)
    _rec["use_orb_complement"] = _clean_bool(_rec.get("use_orb_complement", False), False)
    _rec["orb_only"] = _clean_bool(_rec.get("orb_only", False), False)
    _rec["adaptive_low_atr_tp_mult"] = _clean_opt_float(_rec.get("adaptive_low_atr_tp_mult"))
    _rec["adaptive_atr_threshold"] = float(_rec.get("adaptive_atr_threshold", 3.50))
    _rec["max_hold_bars"] = int(_rec.get("max_hold_bars", _MAX_HOLD))
    SELECTED_STRATEGIES.append(_rec)

_manifest_path = REPORTS_DIR / "M5_ML_SELECTED_STRATEGIES_MANIFEST.csv"
pd.DataFrame(SELECTED_STRATEGIES).to_csv(_manifest_path, index=False)

print("\n=== CSV-SYNCED CANDIDATE DISCOVERY: ALL LONDON_NY & LONDON_PLUS_OVERLAP ON 48M DEV ===")
print(_dev_rank_df[[
    "Session filter", "Freq_Tier", "Sizing_Mode", "Strategy", "Trades", "Dev_48M_T/Yr", "Dev_Last24M_T/Yr",
    "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "Max DD (USD)", "%Max DD", "Dev_Ret_DD"
]].to_string(index=False))
print(f"[MANIFEST] Saved {len(SELECTED_STRATEGIES)} CSV-synced strategies -> {_manifest_path}")

regime_diag_rows = []
for spec in SELECTED_STRATEGIES:
    sname = spec["Strategy"]
    t_base = _dev_trade_cache[sname].copy()
    t_base["hmm_state"] = bt["hmm_state"].iloc[t_base["signal_idx"].astype(int)].to_numpy() if not t_base.empty else pd.Series(dtype=int)
    for st_id, st_name in _state_names.items():
        sub = t_base[t_base["hmm_state"] == st_id]
        pnl = sub["account_net_pnl"].to_numpy() if len(sub) else np.array([])
        w, l = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
        pf = round(w / l, 3) if l > 1e-9 else (99.0 if w > 0 else 0.0)
        _r_std = float(np.std(pnl, ddof=1)) if len(pnl) > 1 else 0.0
        _r_sh = round(float(np.mean(pnl) / _r_std * np.sqrt(len(pnl) / max(_dev_years, 0.25))), 2) if _r_std > 1e-12 else 0.0
        regime_diag_rows.append({
            "Session filter": spec["session_mode"],
            "Freq_Tier": spec["Freq_Tier"],
            "Strategy": sname,
            "Regime": st_name,
            "Trades": len(sub),
            "Win Rate (%)": round(100.0 * (pnl > 0).mean(), 2) if len(sub) else 0.0,
            "Profit Factor": pf,
            "Ann. Sharpe": _r_sh,
            "Net PnL (USD)": round(float(pnl.sum()), 2) if len(sub) else 0.0,
            "Max Intra-DD (USD)": round(float(sub["intratrade_max_dd_usd"].max()), 2) if len(sub) else 0.0,
        })

diag_df = pd.DataFrame(regime_diag_rows)
diag_df.to_csv(REPORTS_DIR / "M5_ML_HMM_REGIME_DIAGNOSTICS.csv", index=False)
print("\n--- Orthogonal Hurst+GK Per-Regime Trade Breakdown (48M Dev) ---")
print(diag_df.to_string(index=False))
```

### Cell 5 Output

```text
[CONFIG] REPORTS_DIR = C:\GoldRegime_X\pipeline_verification_bundle\reports
[CONFIG] DEV_END_IDX = 288,741 / 359,173 bars | Indicator = ATR_REL_VOL_ADX | MAX_HOLD = 12
[CONFIG] Orthogonal HMM Inputs: Garman-Klass Vol Ratio + Lo-MacKinlay Variance Ratio (Hurst) + Efficiency Ratio
Running automated zero-lookahead causality audit for Orthogonal HMM...
[HMM] Completed 3 orthogonal session refits across 6,374 active bars (of 12,000 total).
[HMM] Completed 3 orthogonal session refits across 6,374 active bars (of 12,000 total).
[PASS] Future-mutation causality test passed (bit-for-bit identical up to cutoff).

[HMM] Completed 96 orthogonal session refits across 193,088 active bars (of 359,173 total).
[CACHE] Saved orthogonal HMM + Hurst/GK columns to c:\GoldRegime_X\pipeline_verification_bundle\reports\M5_HMM_FEATURES_CACHE.csv
  [DEV (48M) | LONDON_NY] Occupancy: 0_CHOP_MEANREV=41.6% | 1_CLEAN_TREND=29.9% | 2_HIGH_VOL_SHOCK=28.6%
  [HOLDOUT (12M) | LONDON_NY] Occupancy: 0_CHOP_MEANREV=45.8% | 1_CLEAN_TREND=30.0% | 2_HIGH_VOL_SHOCK=24.2%
  [DEV (48M) | LONDON_PLUS_OVERLAP] Occupancy: 0_CHOP_MEANREV=40.9% | 1_CLEAN_TREND=28.6% | 2_HIGH_VOL_SHOCK=30.5%
  [HOLDOUT (12M) | LONDON_PLUS_OVERLAP] Occupancy: 0_CHOP_MEANREV=46.1% | 1_CLEAN_TREND=29.6% | 2_HIGH_VOL_SHOCK=24.3%
  [DEV (48M) | DUAL_SESSION_HYBRID] Occupancy: 0_CHOP_MEANREV=41.6% | 1_CLEAN_TREND=29.9% | 2_HIGH_VOL_SHOCK=28.6%
  [HOLDOUT (12M) | DUAL_SESSION_HYBRID] Occupancy: 0_CHOP_MEANREV=45.8% | 1_CLEAN_TREND=30.0% | 2_HIGH_VOL_SHOCK=24.2%

--- Orthogonal HMM State Centroids (Active Session Bars) ---
           gk_vol_ratio  hurst_proxy  vr_ratio  efficiency_ratio  atr_rel_ratio
hmm_state                                                                      
0                1.1067       0.4447    0.8971            0.2753         1.1060
1                1.1826       0.4599    0.9333            0.2820         1.1737
2                1.9346       0.4584    0.9376            0.2992         1.8773

=== CSV-SYNCED CANDIDATE DISCOVERY: ALL LONDON_NY & LONDON_PLUS_OVERLAP ON 48M DEV ===
     Session filter         Freq_Tier Sizing_Mode                                                        Strategy  Trades  Dev_48M_T/Yr  Dev_Last24M_T/Yr  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  Max DD (USD)  %Max DD  Dev_Ret_DD
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED                           FIXED_001_DUAL_HYBRID_H1_TREND_TSL150     318          79.6              94.5         59.43           1.42         1.16         285.88         72.42     8.47       3.948
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED                           FIXED_002_DUAL_HYBRID_H1_TREND_TSL150     318          79.6              94.5         59.43           1.42         1.16         571.75        144.84    11.96       3.947
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED                           FIXED_003_DUAL_HYBRID_H1_TREND_TSL150     318          79.6              94.5         59.43           1.42         1.16         857.63        217.26    13.87       3.947
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR     DYNAMIC          DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M     273          68.3              85.0         60.44           1.34         0.95         259.93         66.56     8.80       3.905
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED                FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M     273          68.3              85.0         60.44           1.42         1.07         232.18         66.56     8.33       3.488
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED                       FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150     535         133.8             159.0         55.70           1.21         0.81         269.82         88.26    12.31       3.057
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED                       FIXED_002_DUAL_HYBRID_ORB_H1_TREND_TSL150     535         133.8             159.0         55.70           1.21         0.81         539.64        176.53    18.90       3.057
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED                       FIXED_003_DUAL_HYBRID_ORB_H1_TREND_TSL150     535         133.8             159.0         55.70           1.21         0.81         809.46        264.79    23.01       3.057
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED            FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M     470         117.6             146.0         56.17           1.21         0.77         233.27        100.08    14.67       2.331
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR     DYNAMIC             DYN_2.0PCT_DD15_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M     462         115.6             140.5         54.76           1.14         0.57         196.52        104.80    15.10       1.875
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED                   FIXED_001_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M     462         115.6             140.5         54.76           1.16         0.59         165.84        102.52    13.39       1.618
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED                   FIXED_002_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M     462         115.6             140.5         54.76           1.16         0.59         331.67        205.04    19.87       1.618
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED                   FIXED_003_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M     462         115.6             140.5         54.76           1.16         0.59         497.51        307.56    25.05       1.618
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR     DYNAMIC      DYN_2.0PCT_DD15_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M     470         117.6             146.0         56.17           1.16         0.62         227.60        154.83    21.18       1.470
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED                              FIXED_001_DUAL_HYBRID_40_25_TSL150     530         132.6             155.0         54.72           1.15         0.61         190.23        142.83    17.21       1.332
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED                              FIXED_002_DUAL_HYBRID_40_25_TSL150     530         132.6             155.0         54.72           1.15         0.61         380.46        285.67    24.62       1.332
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED                              FIXED_003_DUAL_HYBRID_40_25_TSL150     530         132.6             155.0         54.72           1.15         0.61         570.68        428.50    28.75       1.332
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED                  FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150     523         130.8             152.0         52.77           1.13         0.56         191.44        191.91    21.73       0.998
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED                  FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150     523         130.8             152.0         52.77           1.13         0.56         382.88        383.83    30.30       0.998
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED                  FIXED_003_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150     523         130.8             152.0         52.77           1.13         0.56         574.32        575.74    34.89       0.998
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED       FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M     457         114.3             138.5         52.74           1.12         0.47         141.16        145.29    18.53       0.972
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR     DYNAMIC DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M     457         114.3             138.5         52.74           1.09         0.37         133.51        145.29    18.72       0.919
          LONDON_NY LOW_FREQ_<200_TYR     DYNAMIC                              DYN_2.0PCT_DD15_SL2.0_TP2.5_LDN_NY     533         133.3             156.0         54.60           1.17         0.75         319.97        143.58    14.99       2.229
          LONDON_NY LOW_FREQ_<200_TYR       FIXED                             FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150     534         133.6             156.5         54.68           1.16         0.69         213.51        140.66    16.53       1.518
          LONDON_NY LOW_FREQ_<200_TYR       FIXED                             FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150     534         133.6             156.5         54.68           1.16         0.69         427.03        281.32    23.40       1.518
          LONDON_NY LOW_FREQ_<200_TYR       FIXED                             FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150     534         133.6             156.5         54.68           1.16         0.69         640.54        421.98    27.16       1.518
          LONDON_NY LOW_FREQ_<200_TYR       FIXED                                    FIXED_001_SL2.0_TP2.5_LDN_NY     533         133.3             156.0         54.60           1.17         0.70         215.99        143.58    16.76       1.504
          LONDON_NY LOW_FREQ_<200_TYR       FIXED                            FIXED_001_SL2.0_TP2.5_LDN_NY_NEWS60M     396          99.1             121.0         53.79           1.16         0.60         158.65        109.00    14.82       1.456
          LONDON_NY LOW_FREQ_<200_TYR       FIXED                     FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150_FLAT15M     391          97.8             120.0         53.96           1.14         0.52         133.58        108.98    15.76       1.226
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR     DYNAMIC                      DYN_2.0PCT_DD15_SL2.0_TP4.0_OVERLAP_TSL150     466         116.6             130.5         54.72           1.15         0.60         222.19        138.98    16.19       1.599
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR       FIXED                                   FIXED_001_SL2.0_TP4.0_OVERLAP     465         116.3             130.5         54.62           1.18         0.64         202.46        137.63    16.44       1.471
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR       FIXED                            FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150     466         116.6             130.5         54.72           1.15         0.57         163.62        138.98    17.38       1.177
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR       FIXED                            FIXED_002_SL2.0_TP4.0_OVERLAP_TSL150     466         116.6             130.5         54.72           1.15         0.57         327.24        277.96    25.29       1.177
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR       FIXED                            FIXED_003_SL2.0_TP4.0_OVERLAP_TSL150     466         116.6             130.5         54.72           1.15         0.57         490.86        416.95    29.81       1.177
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR       FIXED                    FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_NEWS60M     341          85.3              99.5         53.08           1.09         0.31          78.52        139.41    23.62       0.563
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR       FIXED                    FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_FLAT15M     335          83.8              98.0         53.13           1.08         0.25          61.38        144.47    24.40       0.425
[MANIFEST] Saved 36 CSV-synced strategies -> c:\GoldRegime_X\pipeline_verification_bundle\reports\M5_ML_SELECTED_STRATEGIES_MANIFEST.csv

--- Orthogonal Hurst+GK Per-Regime Trade Breakdown (48M Dev) ---
     Session filter         Freq_Tier                                                        Strategy           Regime  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  Max Intra-DD (USD)
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                           FIXED_001_DUAL_HYBRID_H1_TREND_TSL150   0_CHOP_MEANREV      59         50.85          1.268         0.37          33.12               11.30
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                           FIXED_001_DUAL_HYBRID_H1_TREND_TSL150    1_CLEAN_TREND      78         53.85          0.834        -0.32         -37.79               14.55
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                           FIXED_001_DUAL_HYBRID_H1_TREND_TSL150 2_HIGH_VOL_SHOCK     179         65.36          1.912         1.53         298.31               20.58
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                           FIXED_002_DUAL_HYBRID_H1_TREND_TSL150   0_CHOP_MEANREV      59         50.85          1.268         0.37          66.24               22.59
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                           FIXED_002_DUAL_HYBRID_H1_TREND_TSL150    1_CLEAN_TREND      78         53.85          0.834        -0.32         -75.58               29.10
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                           FIXED_002_DUAL_HYBRID_H1_TREND_TSL150 2_HIGH_VOL_SHOCK     179         65.36          1.912         1.53         596.61               41.16
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                           FIXED_003_DUAL_HYBRID_H1_TREND_TSL150   0_CHOP_MEANREV      59         50.85          1.268         0.37          99.36               33.89
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                           FIXED_003_DUAL_HYBRID_H1_TREND_TSL150    1_CLEAN_TREND      78         53.85          0.834        -0.32        -113.37               43.65
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                           FIXED_003_DUAL_HYBRID_H1_TREND_TSL150 2_HIGH_VOL_SHOCK     179         65.36          1.912         1.53         894.92               61.74
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR          DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M   0_CHOP_MEANREV      54         51.85          1.086         0.13          12.99               11.64
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR          DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M    1_CLEAN_TREND      63         49.21          0.743        -0.48         -66.02               14.47
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR          DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M 2_HIGH_VOL_SHOCK     154         68.83          1.915         1.52         320.88               19.24
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M   0_CHOP_MEANREV      54         51.85          1.286         0.37          30.42                9.04
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M    1_CLEAN_TREND      63         49.21          0.718        -0.52         -56.25               14.47
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M 2_HIGH_VOL_SHOCK     154         68.83          2.072         1.57         263.06               19.24
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                       FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150   0_CHOP_MEANREV     119         52.10          0.993        -0.01          -2.30               26.54
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                       FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150    1_CLEAN_TREND     114         53.51          1.131         0.26          38.87               14.55
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                       FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150 2_HIGH_VOL_SHOCK     299         58.19          1.363         0.98         237.91               22.42
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                       FIXED_002_DUAL_HYBRID_ORB_H1_TREND_TSL150   0_CHOP_MEANREV     119         52.10          0.993        -0.01          -4.60               53.07
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                       FIXED_002_DUAL_HYBRID_ORB_H1_TREND_TSL150    1_CLEAN_TREND     114         53.51          1.131         0.26          77.75               29.10
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                       FIXED_002_DUAL_HYBRID_ORB_H1_TREND_TSL150 2_HIGH_VOL_SHOCK     299         58.19          1.363         0.98         475.83               44.83
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                       FIXED_003_DUAL_HYBRID_ORB_H1_TREND_TSL150   0_CHOP_MEANREV     119         52.10          0.993        -0.01          -6.90               79.61
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                       FIXED_003_DUAL_HYBRID_ORB_H1_TREND_TSL150    1_CLEAN_TREND     114         53.51          1.131         0.26         116.62               43.65
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                       FIXED_003_DUAL_HYBRID_ORB_H1_TREND_TSL150 2_HIGH_VOL_SHOCK     299         58.19          1.363         0.98         713.74               67.25
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR            FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M   0_CHOP_MEANREV     106         52.83          1.069         0.13          20.98               26.54
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR            FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M    1_CLEAN_TREND      98         51.02          1.043         0.08          11.36               14.47
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR            FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M 2_HIGH_VOL_SHOCK     263         59.70          1.386         0.96         203.44               22.42
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR             DYN_2.0PCT_DD15_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M   0_CHOP_MEANREV      88         45.45          0.911        -0.18         -23.35               12.19
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR             DYN_2.0PCT_DD15_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M    1_CLEAN_TREND     101         52.48          0.823        -0.40         -64.78               14.47
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR             DYN_2.0PCT_DD15_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M 2_HIGH_VOL_SHOCK     271         59.04          1.393         1.06         292.56               19.24
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                   FIXED_001_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M   0_CHOP_MEANREV      88         45.45          0.925        -0.14         -15.34               11.61
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                   FIXED_001_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M    1_CLEAN_TREND     101         52.48          0.757        -0.56         -71.49               14.47
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                   FIXED_001_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M 2_HIGH_VOL_SHOCK     271         59.04          1.457         1.14         257.72               19.24
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                   FIXED_002_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M   0_CHOP_MEANREV      88         45.45          0.925        -0.14         -30.69               23.22
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                   FIXED_002_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M    1_CLEAN_TREND     101         52.48          0.757        -0.56        -142.98               28.94
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                   FIXED_002_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M 2_HIGH_VOL_SHOCK     271         59.04          1.457         1.14         515.43               38.48
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                   FIXED_003_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M   0_CHOP_MEANREV      88         45.45          0.925        -0.14         -46.03               34.83
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                   FIXED_003_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M    1_CLEAN_TREND     101         52.48          0.757        -0.56        -214.46               43.41
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                   FIXED_003_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M 2_HIGH_VOL_SHOCK     271         59.04          1.457         1.14         773.15               57.72
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR      DYN_2.0PCT_DD15_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M   0_CHOP_MEANREV     106         52.83          1.024         0.05           8.96               26.54
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR      DYN_2.0PCT_DD15_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M    1_CLEAN_TREND      98         51.02          0.971        -0.06         -10.41               14.47
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR      DYN_2.0PCT_DD15_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M 2_HIGH_VOL_SHOCK     263         59.70          1.333         0.89         231.88               22.42
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                              FIXED_001_DUAL_HYBRID_40_25_TSL150   0_CHOP_MEANREV      97         44.33          0.847        -0.33         -37.91               11.61
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                              FIXED_001_DUAL_HYBRID_40_25_TSL150    1_CLEAN_TREND     120         55.00          0.839        -0.39         -54.90               14.55
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                              FIXED_001_DUAL_HYBRID_40_25_TSL150 2_HIGH_VOL_SHOCK     311         58.20          1.420         1.14         290.79               20.58
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                              FIXED_002_DUAL_HYBRID_40_25_TSL150   0_CHOP_MEANREV      97         44.33          0.847        -0.33         -75.81               23.22
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                              FIXED_002_DUAL_HYBRID_40_25_TSL150    1_CLEAN_TREND     120         55.00          0.839        -0.39        -109.80               29.10
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                              FIXED_002_DUAL_HYBRID_40_25_TSL150 2_HIGH_VOL_SHOCK     311         58.20          1.420         1.14         581.58               41.16
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                              FIXED_003_DUAL_HYBRID_40_25_TSL150   0_CHOP_MEANREV      97         44.33          0.847        -0.33        -113.72               34.83
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                              FIXED_003_DUAL_HYBRID_40_25_TSL150    1_CLEAN_TREND     120         55.00          0.839        -0.39        -164.70               43.65
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                              FIXED_003_DUAL_HYBRID_40_25_TSL150 2_HIGH_VOL_SHOCK     311         58.20          1.420         1.14         872.37               61.74
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                  FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150   0_CHOP_MEANREV      96         44.79          0.760        -0.55         -70.34               14.67
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                  FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150    1_CLEAN_TREND     118         47.46          0.763        -0.61         -91.99               14.55
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                  FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150 2_HIGH_VOL_SHOCK     307         57.65          1.479         1.30         362.15               26.01
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                  FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150   0_CHOP_MEANREV      96         44.79          0.760        -0.55        -140.67               29.34
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                  FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150    1_CLEAN_TREND     118         47.46          0.763        -0.61        -183.98               29.10
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                  FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150 2_HIGH_VOL_SHOCK     307         57.65          1.479         1.30         724.30               52.02
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                  FIXED_003_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150   0_CHOP_MEANREV      96         44.79          0.760        -0.55        -211.01               44.01
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                  FIXED_003_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150    1_CLEAN_TREND     118         47.46          0.763        -0.61        -275.97               43.65
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR                  FIXED_003_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150 2_HIGH_VOL_SHOCK     307         57.65          1.479         1.30        1086.46               78.03
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M   0_CHOP_MEANREV      87         44.83          0.858        -0.28         -33.45               14.67
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M    1_CLEAN_TREND      99         44.44          0.716        -0.69         -94.05               14.47
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR       FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M 2_HIGH_VOL_SHOCK     269         58.74          1.443         1.14         273.71               26.01
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M   0_CHOP_MEANREV      87         44.83          0.853        -0.30         -42.27               14.67
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M    1_CLEAN_TREND      99         44.44          0.727        -0.69        -110.92               14.47
DUAL_SESSION_HYBRID LOW_FREQ_<200_TYR DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M 2_HIGH_VOL_SHOCK     269         58.74          1.372         1.04         294.62               26.01
          LONDON_NY LOW_FREQ_<200_TYR                              DYN_2.0PCT_DD15_SL2.0_TP2.5_LDN_NY   0_CHOP_MEANREV      99         45.45          0.971        -0.06          -9.92               14.89
          LONDON_NY LOW_FREQ_<200_TYR                              DYN_2.0PCT_DD15_SL2.0_TP2.5_LDN_NY    1_CLEAN_TREND     121         54.55          1.000         0.00           0.08               15.82
          LONDON_NY LOW_FREQ_<200_TYR                              DYN_2.0PCT_DD15_SL2.0_TP2.5_LDN_NY 2_HIGH_VOL_SHOCK     311         57.88          1.324         1.02         339.34               20.58
          LONDON_NY LOW_FREQ_<200_TYR                             FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150   0_CHOP_MEANREV      98         44.90          0.956        -0.09         -10.84               11.61
          LONDON_NY LOW_FREQ_<200_TYR                             FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150    1_CLEAN_TREND     121         54.55          0.819        -0.45         -62.04               14.55
          LONDON_NY LOW_FREQ_<200_TYR                             FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150 2_HIGH_VOL_SHOCK     313         58.15          1.417         1.19         294.15               20.58
          LONDON_NY LOW_FREQ_<200_TYR                             FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150   0_CHOP_MEANREV      98         44.90          0.956        -0.09         -21.67               23.22
          LONDON_NY LOW_FREQ_<200_TYR                             FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150    1_CLEAN_TREND     121         54.55          0.819        -0.45        -124.09               29.10
          LONDON_NY LOW_FREQ_<200_TYR                             FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150 2_HIGH_VOL_SHOCK     313         58.15          1.417         1.19         588.30               41.16
          LONDON_NY LOW_FREQ_<200_TYR                             FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150   0_CHOP_MEANREV      98         44.90          0.956        -0.09         -32.51               34.83
          LONDON_NY LOW_FREQ_<200_TYR                             FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150    1_CLEAN_TREND     121         54.55          0.819        -0.45        -186.13               43.65
          LONDON_NY LOW_FREQ_<200_TYR                             FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150 2_HIGH_VOL_SHOCK     313         58.15          1.417         1.19         882.45               61.74
          LONDON_NY LOW_FREQ_<200_TYR                                    FIXED_001_SL2.0_TP2.5_LDN_NY   0_CHOP_MEANREV      99         45.45          0.975        -0.05          -6.09               11.61
          LONDON_NY LOW_FREQ_<200_TYR                                    FIXED_001_SL2.0_TP2.5_LDN_NY    1_CLEAN_TREND     121         54.55          0.823        -0.44         -60.62               14.55
          LONDON_NY LOW_FREQ_<200_TYR                                    FIXED_001_SL2.0_TP2.5_LDN_NY 2_HIGH_VOL_SHOCK     311         57.88          1.411         1.16         290.46               20.58
          LONDON_NY LOW_FREQ_<200_TYR                            FIXED_001_SL2.0_TP2.5_LDN_NY_NEWS60M   0_CHOP_MEANREV      78         43.59          0.932        -0.13         -13.58               11.61
          LONDON_NY LOW_FREQ_<200_TYR                            FIXED_001_SL2.0_TP2.5_LDN_NY_NEWS60M    1_CLEAN_TREND      93         51.61          0.803        -0.43         -52.68               14.47
          LONDON_NY LOW_FREQ_<200_TYR                            FIXED_001_SL2.0_TP2.5_LDN_NY_NEWS60M 2_HIGH_VOL_SHOCK     223         58.74          1.478         1.11         232.67               18.86
          LONDON_NY LOW_FREQ_<200_TYR                     FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150_FLAT15M   0_CHOP_MEANREV      78         43.59          0.966        -0.06          -6.44               11.61
          LONDON_NY LOW_FREQ_<200_TYR                     FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150_FLAT15M    1_CLEAN_TREND      91         51.65          0.755        -0.54         -64.05               14.47
          LONDON_NY LOW_FREQ_<200_TYR                     FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150_FLAT15M 2_HIGH_VOL_SHOCK     220         59.09          1.447         1.03         209.12               18.86
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                      DYN_2.0PCT_DD15_SL2.0_TP4.0_OVERLAP_TSL150   0_CHOP_MEANREV      84         41.67          0.718        -0.62         -83.57               12.19
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                      DYN_2.0PCT_DD15_SL2.0_TP4.0_OVERLAP_TSL150    1_CLEAN_TREND     104         55.77          1.012         0.03           4.81               14.55
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                      DYN_2.0PCT_DD15_SL2.0_TP4.0_OVERLAP_TSL150 2_HIGH_VOL_SHOCK     277         58.48          1.368         1.04         304.51               19.16
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                                   FIXED_001_SL2.0_TP4.0_OVERLAP   0_CHOP_MEANREV      85         42.35          0.759        -0.48         -55.82               11.61
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                                   FIXED_001_SL2.0_TP4.0_OVERLAP    1_CLEAN_TREND     104         55.77          0.841        -0.34         -45.44               14.55
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                                   FIXED_001_SL2.0_TP4.0_OVERLAP 2_HIGH_VOL_SHOCK     275         58.18          1.510         1.18         305.49               19.16
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                            FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150   0_CHOP_MEANREV      84         41.67          0.693        -0.68         -71.17               11.61
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                            FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150    1_CLEAN_TREND     104         55.77          0.898        -0.22         -29.22               14.55
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                            FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150 2_HIGH_VOL_SHOCK     277         58.48          1.443         1.15         265.79               19.16
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                            FIXED_002_SL2.0_TP4.0_OVERLAP_TSL150   0_CHOP_MEANREV      84         41.67          0.693        -0.68        -142.34               23.22
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                            FIXED_002_SL2.0_TP4.0_OVERLAP_TSL150    1_CLEAN_TREND     104         55.77          0.898        -0.22         -58.44               29.10
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                            FIXED_002_SL2.0_TP4.0_OVERLAP_TSL150 2_HIGH_VOL_SHOCK     277         58.48          1.443         1.15         531.58               38.31
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                            FIXED_003_SL2.0_TP4.0_OVERLAP_TSL150   0_CHOP_MEANREV      84         41.67          0.693        -0.68        -213.51               34.83
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                            FIXED_003_SL2.0_TP4.0_OVERLAP_TSL150    1_CLEAN_TREND     104         55.77          0.898        -0.22         -87.66               43.65
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                            FIXED_003_SL2.0_TP4.0_OVERLAP_TSL150 2_HIGH_VOL_SHOCK     277         58.48          1.443         1.15         797.37               57.47
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                    FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_NEWS60M   0_CHOP_MEANREV      66         40.91          0.634        -0.75         -67.28               11.61
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                    FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_NEWS60M    1_CLEAN_TREND      77         51.95          0.867        -0.25         -28.64               14.47
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                    FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_NEWS60M 2_HIGH_VOL_SHOCK     197         57.87          1.398         0.86         176.22               18.86
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                    FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_FLAT15M   0_CHOP_MEANREV      66         40.91          0.646        -0.70         -62.04               11.61
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                    FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_FLAT15M    1_CLEAN_TREND      75         52.00          0.770        -0.45         -49.27               14.47
LONDON_PLUS_OVERLAP LOW_FREQ_<200_TYR                    FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_FLAT15M 2_HIGH_VOL_SHOCK     193         58.03          1.415         0.86         175.56               18.86
```

---
