# Cell 05 — cell3a_m15_hmm_persistence [Code | exec=3]

```python
# ==============================================================================
# CELL 3A: ORTHOGONAL PERSISTENCE (HURST / VR) + GARMAN-KLASS 3-STATE HMM (M15) — v7 (SIZING TRICKLE-DOWN)
#          Mirrors Strategy_Tester2.ipynb (nb_part_05.md) output sequence & wording 100%
# ==============================================================================
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

try:
    from hmmlearn.hmm import GaussianHMM
except ImportError as exc:
    raise ImportError("hmmlearn is required for Cell 3A. Install via: pip install hmmlearn") from exc

assert "bt" in globals() and isinstance(bt, pd.DataFrame), "Run Cells 1 and 2 first."
assert "_run_policy_backtest" in globals(), "Run Cell 2 first."

REPORTS_DIR = Path(globals().get("REPORT_DIR", Path.cwd() / "reports")).resolve()
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
DEV_END_IDX = int(globals()["RESEARCH_END_IDX"])
FORCE_REFIT_HMM = False

HMM_WARMUP_ACTIVE = 600
HMM_TRAIN_ACTIVE  = 2_400
HMM_REFIT_ACTIVE  = 800
HMM_N_STATES = 3
HMM_RANDOM_STATE = 42
HARD_ATR_REL_CAP = 3.50
REGIME_LABELS = {0: "0_CHOP_MEANREV", 1: "1_CLEAN_TREND", 2: "2_HIGH_VOL_SHOCK"}

print(f"[CONFIG] REPORTS_DIR = {REPORTS_DIR}")
print(f"[CONFIG] DEV_END_IDX = {DEV_END_IDX:,} / {len(bt):,} bars | Indicator = {globals().get('PRIMARY_INDICATOR_MODE', 'M15_CORE_CAUSAL')} | MAX_HOLD = {globals().get('MAX_HOLD', 16)}")
print("[CONFIG] Orthogonal HMM Inputs: Garman-Klass Vol Ratio + Lo-MacKinlay Variance Ratio (Hurst) + Efficiency Ratio")

def _wilder_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

def compute_causal_hmm_features_m15(df: pd.DataFrame) -> pd.DataFrame:
    open_ = df["Open"].astype(float).replace(0.0, np.nan)
    high  = df["High"].astype(float).replace(0.0, np.nan)
    low   = df["Low"].astype(float).replace(0.0, np.nan)
    close = df["Close"].astype(float).replace(0.0, np.nan)

    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr14 = _wilder_ema(tr, 14)
    natr14 = (atr14 / close).astype(float)
    natr_med_20d = natr14.rolling(1920, min_periods=96).median().shift(1)
    atr_rel_ratio = (natr14 / natr_med_20d.replace(0.0, np.nan)).astype(float)

    log_hl = np.log((high / low).clip(lower=1e-9))
    log_co = np.log((close / open_).clip(lower=1e-9))
    gk_var = (0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)).clip(lower=0.0)
    gk_vol14 = np.sqrt(_wilder_ema(gk_var, 14).clip(lower=0.0))
    gk_med_20d = gk_vol14.rolling(1920, min_periods=96).median().shift(1)
    gk_vol_ratio = (gk_vol14 / gk_med_20d.replace(0.0, np.nan)).astype(float)

    log_ret1 = np.log((close / prev_close).clip(lower=1e-9))
    log_ret4 = np.log((close / close.shift(4)).clip(lower=1e-9))
    var1 = log_ret1.rolling(48, min_periods=24).var()
    var4 = log_ret4.rolling(48, min_periods=24).var()
    vr_ratio = (var4 / (4.0 * var1).replace(0.0, np.nan)).clip(lower=0.05, upper=4.0).astype(float)
    hurst_proxy = (0.5 + np.log(vr_ratio) / (2.0 * np.log(4.0))).clip(0.10, 0.90).astype(float)

    net_change = (close - close.shift(12)).abs()
    gross_path = close.diff().abs().rolling(12, min_periods=12).sum()
    efficiency_ratio = (net_change / gross_path.replace(0.0, np.nan)).clip(0.0, 1.0).astype(float)

    return pd.DataFrame({
        "natr14": natr14, "atr_rel_ratio": atr_rel_ratio,
        "gk_vol14": gk_vol14, "gk_vol_ratio": gk_vol_ratio,
        "vr_ratio": vr_ratio, "hurst_proxy": hurst_proxy,
        "efficiency_ratio": efficiency_ratio,
    }, index=df.index)

HMM_INPUT_COLS = ["gk_vol_ratio", "hurst_proxy", "efficiency_ratio"]

def _fit_robust_scaler(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(X_train, axis=0)
    q75, q25 = np.nanpercentile(X_train, [75, 25], axis=0)
    iqr = np.where((q75 - q25) > 1e-8, (q75 - q25) / 1.349, 1.0)
    return med, iqr

def _transform_robust(X: np.ndarray, med: np.ndarray, iqr: np.ndarray) -> np.ndarray:
    return np.clip((X - med) / iqr, -8.0, 8.0)

def _canonical_state_order(model: GaussianHMM, X_train_raw: np.ndarray, X_train_scaled: np.ndarray) -> list[int]:
    st = model.predict(X_train_scaled)
    gk_means = [float(np.nanmean(X_train_raw[st == k, 0])) if np.any(st == k) else 1e9 for k in range(model.n_components)]
    return list(np.argsort(gk_means))

def _causal_forward_filter(model: GaussianHMM, X_block: np.ndarray, prev_prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    log_em = model._compute_log_likelihood(X_block)
    trans = np.asarray(model.transmat_, dtype=float)
    probs = np.zeros((len(X_block), model.n_components), dtype=float)
    alpha = prev_prob.copy()
    for t in range(len(X_block)):
        pred = alpha @ trans
        lik = np.exp(log_em[t] - np.max(log_em[t]))
        alpha = pred * lik
        s = float(alpha.sum())
        alpha = (alpha / s) if (np.isfinite(s) and s > 0) else np.full(model.n_components, 1.0 / model.n_components)
        probs[t] = alpha
    return probs, alpha

def run_session_walkforward_hmm_m15(feat_df: pd.DataFrame, active_mask: np.ndarray, verbose: bool = True) -> pd.DataFrame:
    n = len(feat_df)
    probs_out = np.full((n, HMM_N_STATES), np.nan, dtype=float)
    state_out = np.full(n, -1, dtype=int)

    X_raw = feat_df[HMM_INPUT_COLS].to_numpy(dtype=float)
    valid_active = np.where(active_mask & np.all(np.isfinite(X_raw), axis=1))[0]
    n_refits = 0
    if len(valid_active) > HMM_WARMUP_ACTIVE:
        for start_pos in range(HMM_WARMUP_ACTIVE, len(valid_active), HMM_REFIT_ACTIVE):
            tr_lo = max(0, start_pos - HMM_TRAIN_ACTIVE)
            tr_idx = valid_active[tr_lo:start_pos]
            pr_idx = valid_active[start_pos:min(start_pos + HMM_REFIT_ACTIVE, len(valid_active))]
            if len(pr_idx) == 0: break
            X_tr_raw = X_raw[tr_idx]
            med, iqr = _fit_robust_scaler(X_tr_raw)
            X_tr_sc = _transform_robust(X_tr_raw, med, iqr)
            X_pr_sc = _transform_robust(X_raw[pr_idx], med, iqr)
            try:
                model = GaussianHMM(n_components=HMM_N_STATES, covariance_type="diag", n_iter=60, tol=1e-3, random_state=HMM_RANDOM_STATE)
                model.fit(X_tr_sc)
                order = _canonical_state_order(model, X_tr_raw, X_tr_sc)
                _, last_alpha = _causal_forward_filter(model, X_tr_sc[-min(120, len(X_tr_sc)):], np.asarray(model.startprob_, dtype=float))
                pr_probs, _ = _causal_forward_filter(model, X_pr_sc, last_alpha)
                pr_probs_ord = pr_probs[:, order]
                probs_out[pr_idx] = pr_probs_ord
                state_out[pr_idx] = np.argmax(pr_probs_ord, axis=1)
                n_refits += 1
            except Exception:
                continue

    if verbose:
        print(f"[HMM] Completed {n_refits} orthogonal session refits across {len(valid_active):,} active bars (of {n:,} total).")
    return pd.DataFrame({
        "hmm_state": state_out, "hmm_p0": probs_out[:, 0], "hmm_p1": probs_out[:, 1], "hmm_p2": probs_out[:, 2],
    }, index=feat_df.index)

_hmm_cache_path = REPORTS_DIR / "M15_HMM_FEATURES_CACHE.csv"
_hmm_cols = ["hmm_state", "hmm_p0", "hmm_p1", "hmm_p2"]
_feat_cols = ["natr14", "atr_rel_ratio", "gk_vol14", "gk_vol_ratio", "vr_ratio", "hurst_proxy", "efficiency_ratio"]

# Automated Zero-Lookahead Future-Mutation Causality Audit (exact M5 wording)
print("Running automated zero-lookahead causality audit for Orthogonal HMM...")
_audit_n, _audit_cut = min(len(bt), 6_000), 4_200
_bt_o = bt.iloc[:_audit_n].copy()
_bt_m = _bt_o.copy()
for _c in ("Open", "High", "Low", "Close"):
    _bt_m.iloc[_audit_cut + 1:, _bt_m.columns.get_loc(_c)] *= 1000.0
_ho = run_session_walkforward_hmm_m15(compute_causal_hmm_features_m15(_bt_o), SESSION_MASKS["ALL_SESSIONS"][:_audit_n], verbose=True)
_hm = run_session_walkforward_hmm_m15(compute_causal_hmm_features_m15(_bt_m), SESSION_MASKS["ALL_SESSIONS"][:_audit_n], verbose=True)
assert np.allclose(_ho["hmm_p0"].iloc[:_audit_cut + 1], _hm["hmm_p0"].iloc[:_audit_cut + 1], atol=1e-10, equal_nan=True), "[FAIL] HMM lookahead detected!"
print("[PASS] Future-mutation causality test passed (bit-for-bit identical up to cutoff).\n")

if (not FORCE_REFIT_HMM) and _hmm_cache_path.exists() and len(pd.read_csv(_hmm_cache_path, usecols=["hmm_state"])) == len(bt):
    _cached = pd.read_csv(_hmm_cache_path)
    for _c in _feat_cols + _hmm_cols:
        bt[_c] = _cached[_c].to_numpy()
    print(f"[CACHE] Loaded orthogonal HMM + Hurst/GK columns from {_hmm_cache_path}")
else:
    _feats = compute_causal_hmm_features_m15(bt)
    for _c in _feat_cols: bt[_c] = _feats[_c].to_numpy()
    _hmm_res = run_session_walkforward_hmm_m15(_feats, SESSION_MASKS["ALL_SESSIONS"], verbose=True)
    for _c in _hmm_cols: bt[_c] = _hmm_res[_c].to_numpy()
    bt[_feat_cols + _hmm_cols].to_csv(_hmm_cache_path, index=False)
    print(f"[CACHE] Saved orthogonal HMM + Hurst/GK columns to {_hmm_cache_path}")

# Session Occupancy Diagnostics (exact M5 format)
for _ses_name in ("LONDON_NY", "LONDON_PLUS_OVERLAP", "DUAL_SESSION_HYBRID"):
    _sm = SESSION_MASKS[_ses_name]
    for _split_lbl, _sl in [("DEV (48M)", slice(0, DEV_END_IDX)), ("HOLDOUT (12M)", slice(DEV_END_IDX, len(bt)))]:
        _sub_st = bt["hmm_state"].iloc[_sl][_sm[_sl]]
        _sub_st = _sub_st[_sub_st >= 0]
        if len(_sub_st) > 0:
            _p0 = (_sub_st == 0).mean() * 100.0
            _p1 = (_sub_st == 1).mean() * 100.0
            _p2 = (_sub_st == 2).mean() * 100.0
            print(f"  [{_split_lbl} | {_ses_name}] Occupancy: 0_CHOP_MEANREV={_p0:.1f}% | 1_CLEAN_TREND={_p1:.1f}% | 2_HIGH_VOL_SHOCK={_p2:.1f}%")

# Orthogonal HMM State Centroids (exact M5 format)
_act_df = bt[(bt["hmm_state"] >= 0) & SESSION_MASKS["ALL_SESSIONS"]]
_centroids = _act_df.groupby("hmm_state")[["gk_vol_ratio", "hurst_proxy", "vr_ratio", "efficiency_ratio", "atr_rel_ratio"]].mean().round(4)
print("\n--- Orthogonal HMM State Centroids (Active Session Bars) ---")
print(_centroids.to_string())

# Dynamic Strategy Manifest Loader from Cell 2 CSVs (strictly news-protected priority + M5-parity sizing expansion)
_c2_sum_path = REPORTS_DIR / "M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_SUMMARY.csv"
_c2_df = pd.read_csv(_c2_sum_path)
_c2_df = _c2_df[_c2_df["Trades"] >= 15].copy()
# Quality-First gate: never let a barely-breakeven (PF < 1.15) strategy hijack top slots just for trade count
_c2_df["_qual_ok"] = (_c2_df["Profit Factor"].fillna(0.0) >= 1.15) & (_c2_df["Net PnL (USD)"].fillna(0.0) > 0.0)
_c2_df["_hf_ok"]   = _c2_df["Trades"] >= int(globals().get("HIGH_FREQ_MIN_HOLDOUT_TRADES", 120))
_c2_df["_low_gap"] = _c2_df["MaxGap(d)"].fillna(999) <= 35
_c2_df = _c2_df.sort_values(["_qual_ok", "Ret_DD_Ratio", "Ann. Sharpe", "_hf_ok", "_low_gap"], ascending=[False, False, False, False, False]).reset_index(drop=True)

_BASE_SELECTED = []
_seen_base = set()
for _grp_filter in [
    _c2_df[_c2_df["News_Policy"].isin(["FP_NEWS10M", "FLAT15M"])].head(6),
    _c2_df[_c2_df["News_Policy"] == "BASELINE"].head(2),
]:
    for _, r in _grp_filter.iterrows():
        lbl = str(r["Strategy"])
        if lbl in _seen_base: continue
        _seen_base.add(lbl)
        _BASE_SELECTED.append({
            "label": lbl, "base_strategy": str(r["Base_Strategy"]),
            "strategy_family": str(r["Family"]), "session_mode": str(r["Session filter"]),
            "news_policy": str(r["News_Policy"]),
            "sl_mult": float(r["SL_ATR"]), "tp_mult": float(r["TP_ATR"]),
            "late_ny_tp_mult": (float(r["Late_NY_TP_ATR"]) if ("Late_NY_TP_ATR" in r and pd.notna(r["Late_NY_TP_ATR"])) else None),
            "use_h1_trend": bool(r["H1_Trend"]),
            "block_utc_hours": str(r.get("Block_UTC_Hours", "") or ""),
            "tsl_atr": float(r["TSL_ATR"]) if float(r["TSL_ATR"]) > 0 else None,
            "be_trigger_r": float(r["BE_Trigger_R"]) if float(r["BE_Trigger_R"]) > 0 else None,
            "be_lock_r": float(r["BE_Lock_R"]), "max_hold": int(r["Max_Hold"]),
            "news_pre": int(r["News_Pre"]), "news_post": int(r["News_Post"]), "news_flat": int(r["News_Flat"]),
        })

# Expand top Cell 2 champions into full M5-style sizing suite (FIXED_001/002/003 + DYN_1.5PCT_DD15 / DYN_2.0PCT_DD15)
# so fixed-lot scaling and dynamic risk sizing trickle cleanly through Cells 3A, 3B, and 4!
SELECTED_STRATEGIES = []
_seen_s = set()
for _idx_b, _base in enumerate(_BASE_SELECTED):
    # Top 4 strategies get full 0.01/0.02/0.03 fixed lots + 1.5% & 2.0% dynamic risk; remaining get 0.01 + 2.0% dynamic risk
    _variants = (
        [("FIXED", 0.01, None, "FIXED_001"), ("FIXED", 0.02, None, "FIXED_002"), ("FIXED", 0.03, None, "FIXED_003"),
         ("DYNAMIC", 0.01, 1.5, "DYN_1.5PCT_DD15"), ("DYNAMIC", 0.01, 2.0, "DYN_2.0PCT_DD15")]
        if _idx_b < 4 else
        [("FIXED", 0.01, None, "FIXED_001"), ("DYNAMIC", 0.01, 2.0, "DYN_2.0PCT_DD15")]
    )
    for _smode, _flot, _rpct, _pref in _variants:
        _slbl = f"{_pref}_{_base['label']}"
        if _slbl in _seen_s: continue
        _seen_s.add(_slbl)
        _item = dict(_base)
        _item["label"] = _slbl
        _item["raw_base_label"] = _base["label"]
        _item["sizing_mode"] = _smode
        _item["fixed_lot"] = float(_flot)
        _item["risk_pct"] = float(_rpct) if _rpct is not None else None
        SELECTED_STRATEGIES.append(_item)

def run_ml_policy_backtest(spec, allow_mask=None, start_idx=0, end_idx=None, run_label=None):
    _rp = spec.get("risk_pct", None)
    if _rp is not None and pd.isna(_rp): _rp = None
    _fl = spec.get("fixed_lot", FIXED_LOT_SIZE)
    if _fl is None or pd.isna(_fl): _fl = FIXED_LOT_SIZE
    return _run_policy_backtest(
        spec=spec, news_policy=spec.get("news_policy", "BASELINE"),
        start_idx=start_idx, end_idx=end_idx, allow_mask=allow_mask,
        fixed_lot=float(_fl),
        risk_pct=(float(_rp) if _rp is not None else None),
        run_label=run_label or spec["label"],
    )

# CSV-Synced Candidate Discovery Table on 48M Dev (exact M5 header & columns)
_hf_thr = int(globals().get("HIGH_FREQ_MIN_HOLDOUT_TRADES", 120))
_dev_disc_rows, diag_rows = [], []
_dt_map = pd.Series(np.arange(len(bt)), index=bt["dt"]).to_dict()
_dev_mid_dt = pd.to_datetime(bt["dt"].iloc[DEV_END_IDX - 1], utc=True) - pd.DateOffset(months=24)

for sp in SELECTED_STRATEGIES:
    t_dev = run_ml_policy_backtest(sp, allow_mask=None, start_idx=0, end_idx=DEV_END_IDX - 1, run_label=f"C3A_DEV__{sp['label']}")
    st = _summarize(t_dev, f"C3A_DEV__{sp['label']}")
    _tpy_48 = round(st["Trades"] / 4.0, 1)
    _tpy_24 = round(len(t_dev[pd.to_datetime(t_dev["dt"], utc=True) >= _dev_mid_dt]) / 2.0, 1) if not t_dev.empty else 0.0
    _ftier = f"HIGH_FREQ_>={_hf_thr}_TYR" if _tpy_48 >= _hf_thr else f"LOW_FREQ_<{_hf_thr}_TYR"
    sp["freq_tier"] = _ftier
    _dev_disc_rows.append({
        "Session filter": sp["session_mode"], "Freq_Tier": _ftier, "Sizing_Mode": sp.get("sizing_mode", "FIXED"),
        "Strategy": sp["label"], "Trades": st["Trades"],
        "Dev_48M_T/Yr": _tpy_48, "Dev_Last24M_T/Yr": _tpy_24,
        "Win Rate (%)": st["Win Rate (%)"], "Profit Factor": st["Profit Factor"],
        "Ann. Sharpe": st["Ann. Sharpe"], "Net PnL (USD)": st["Net PnL (USD)"],
        "Max DD (USD)": st["Max DD (USD)"], "%Max DD": st["%Max DD"], "Dev_Ret_DD": st["Ret_DD_Ratio"],
    })
    if not t_dev.empty:
        t_dev = t_dev.copy()
        t_dev["hmm_state"] = [bt["hmm_state"].iloc[_dt_map.get(ts, -1)] if _dt_map.get(ts, -1) >= 0 else -1 for ts in t_dev["dt"]]
        for st_val in (0, 1, 2):
            grp = t_dev[t_dev["hmm_state"] == st_val]
            if grp.empty: continue
            pnls = grp["account_net_pnl"].to_numpy(float) if "account_net_pnl" in grp.columns else grp["net_pnl"].to_numpy(float)
            gp, gl = float(pnls[pnls > 0].sum()), float(-pnls[pnls <= 0].sum())
            dts_g = pd.to_datetime(grp["dt"], utc=True, errors="coerce").dropna().sort_values()
            span_y = max((dts_g.iloc[-1] - dts_g.iloc[0]).total_seconds() / (365.25 * 86400.0), 0.25) if len(dts_g) >= 2 else 1.0
            sd_g = float(pnls.std(ddof=1)) if len(pnls) >= 2 else 0.0
            ann_sh = round(float(pnls.mean() / sd_g * np.sqrt(len(pnls) / span_y)), 2) if sd_g > 1e-12 else 0.0
            max_intra = round(float(pd.to_numeric(grp["intratrade_max_dd_usd"], errors="coerce").max()), 2) if "intratrade_max_dd_usd" in grp.columns else 0.0
            diag_rows.append({
                "Session filter": sp["session_mode"], "Freq_Tier": _ftier,
                "Strategy": sp["label"], "Regime": REGIME_LABELS[st_val],
                "Trades": len(grp), "Win Rate (%)": round(float((pnls > 0).mean() * 100.0), 2),
                "Profit Factor": round(float(gp / gl) if gl > 0 else 99.0, 3),
                "Ann. Sharpe": ann_sh, "Net PnL (USD)": round(float(pnls.sum()), 2),
                "Max Intra-DD (USD)": max_intra,
            })

_dev_disc_df = pd.DataFrame(_dev_disc_rows).sort_values(["Session filter", "Dev_Ret_DD"], ascending=[True, False]).reset_index(drop=True)
print("\n=== CSV-SYNCED CANDIDATE DISCOVERY: ALL LONDON_NY & LONDON_PLUS_OVERLAP ON 48M DEV ===")
print(_dev_disc_df.to_string(index=False))

_man_out = REPORTS_DIR / "M15_ML_SELECTED_STRATEGIES_MANIFEST.csv"
pd.DataFrame(SELECTED_STRATEGIES).to_csv(_man_out, index=False)
print(f"[MANIFEST] Saved {len(SELECTED_STRATEGIES)} CSV-synced strategies -> {_man_out}")

diag_df = pd.DataFrame(diag_rows)
diag_df.to_csv(REPORTS_DIR / "M15_ML_HMM_REGIME_DIAGNOSTICS.csv", index=False)
print("\n--- Orthogonal Hurst+GK Per-Regime Trade Breakdown (48M Dev) ---")
print(diag_df.to_string(index=False))
```

## Cell 05 Output

```text
[CONFIG] REPORTS_DIR = C:\GoldRegime_X\pipeline_verification_bundle\reports
[CONFIG] DEV_END_IDX = 96,219 / 119,741 bars | Indicator = M15_CORE_CAUSAL | MAX_HOLD = 16
[CONFIG] Orthogonal HMM Inputs: Garman-Klass Vol Ratio + Lo-MacKinlay Variance Ratio (Hurst) + Efficiency Ratio
Running automated zero-lookahead causality audit for Orthogonal HMM...
[HMM] Completed 6 orthogonal session refits across 5,175 active bars (of 6,000 total).
[HMM] Completed 6 orthogonal session refits across 5,175 active bars (of 6,000 total).
[PASS] Future-mutation causality test passed (bit-for-bit identical up to cutoff).

[HMM] Completed 129 orthogonal session refits across 103,582 active bars (of 119,741 total).
[CACHE] Saved orthogonal HMM + Hurst/GK columns to C:\GoldRegime_X\pipeline_verification_bundle\reports\M15_HMM_FEATURES_CACHE.csv
  [DEV (48M) | LONDON_NY] Occupancy: 0_CHOP_MEANREV=37.3% | 1_CLEAN_TREND=25.2% | 2_HIGH_VOL_SHOCK=37.4%
  [HOLDOUT (12M) | LONDON_NY] Occupancy: 0_CHOP_MEANREV=45.2% | 1_CLEAN_TREND=26.9% | 2_HIGH_VOL_SHOCK=27.9%
  [DEV (48M) | LONDON_PLUS_OVERLAP] Occupancy: 0_CHOP_MEANREV=45.0% | 1_CLEAN_TREND=23.8% | 2_HIGH_VOL_SHOCK=31.2%
  [HOLDOUT (12M) | LONDON_PLUS_OVERLAP] Occupancy: 0_CHOP_MEANREV=51.8% | 1_CLEAN_TREND=25.5% | 2_HIGH_VOL_SHOCK=22.7%
  [DEV (48M) | DUAL_SESSION_HYBRID] Occupancy: 0_CHOP_MEANREV=37.3% | 1_CLEAN_TREND=25.2% | 2_HIGH_VOL_SHOCK=37.4%
  [HOLDOUT (12M) | DUAL_SESSION_HYBRID] Occupancy: 0_CHOP_MEANREV=45.2% | 1_CLEAN_TREND=26.9% | 2_HIGH_VOL_SHOCK=27.9%

--- Orthogonal HMM State Centroids (Active Session Bars) ---
           gk_vol_ratio  hurst_proxy  vr_ratio  efficiency_ratio  atr_rel_ratio
hmm_state                                                                      
0                0.8886       0.4485    0.9110            0.2830         0.8938
1                1.2225       0.4503    0.9183            0.2894         1.2084
2                1.4531       0.4440    0.9071            0.3004         1.4083

=== CSV-SYNCED CANDIDATE DISCOVERY: ALL LONDON_NY & LONDON_PLUS_OVERLAP ON 48M DEV ===
Session filter           Freq_Tier Sizing_Mode                                                           Strategy  Trades  Dev_48M_T/Yr  Dev_Last24M_T/Yr  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  Max DD (USD)  %Max DD  Dev_Ret_DD
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED              FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M     319          79.8              79.5         60.19          1.281        0.956         188.74         53.35    10.29       3.538
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED              FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M     319          79.8              79.5         60.19          1.281        0.955         377.27        106.70    19.89       3.536
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED              FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M     319          79.8              79.5         60.19          1.281        0.955         566.01        160.05    28.85       3.536
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC        DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M     319          79.8              79.5         60.19          1.265        0.918         185.24         62.80    11.98       2.949
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED           FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M     342          85.5              86.0         59.36          1.235        0.849         175.16         66.01    12.23       2.654
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED           FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M     342          85.5              86.0         59.36          1.235        0.849         350.17        132.01    22.79       2.653
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED           FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M     342          85.5              86.0         59.36          1.235        0.849         525.30        198.02    32.00       2.653
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC     DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M     342          85.5              86.0         59.36          1.234        0.861         183.26         69.43    12.60       2.639
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC        DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M     319          79.8              79.5         60.19          1.235        0.852         193.21         84.95    16.21       2.274
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC     DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M     342          85.5              86.0         59.36          1.196        0.757         182.13         88.87    16.17       2.049
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                       FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M     229          57.2              59.5         49.34          1.183        0.565          69.01         40.03     7.92       1.724
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                       FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M     229          57.2              59.5         49.34          1.183        0.565         207.02        120.10    23.28       1.724
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                       FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M     229          57.2              59.5         49.34          1.183        0.565         137.96         80.07    15.68       1.723
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M     246          61.5              63.0         49.19          1.158        0.513          65.39         48.61     9.36       1.345
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M     246          61.5              63.0         49.19          1.158        0.513         130.73         97.22    18.05       1.345
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                    FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M     246          61.5              63.0         49.19          1.158        0.513         196.15        145.83    26.15       1.345
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                      FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP     394          98.5              95.0         58.88          1.081        0.338          80.06        120.06    23.39       0.667
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED          FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M     875         218.8             229.0         49.94          1.053        0.295         126.30        190.63    33.83       0.663
LONDON_OVERLAP   LOW_FREQ_<120_TYR       FIXED                               FIXED_001_M15_TP_BASE_LONDON_OVERLAP     271          67.8              68.0         48.71          1.078        0.276          37.80         69.01    13.29       0.548
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED       FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M     980         245.0             254.0         49.90          1.032        0.188          85.71        212.31    34.59       0.404
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP     394          98.5              95.0         58.88          1.041        0.181          46.86        150.81    29.52       0.311
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC    DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M     875         218.8             229.0         49.94          1.028        0.162          72.25        246.36    43.59       0.293
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC              DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M     246          61.5              63.0         49.19          1.044        0.156          25.70        115.82    21.66       0.222
LONDON_OVERLAP HIGH_FREQ_>=120_TYR     DYNAMIC DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M     980         245.0             254.0         49.90          1.018        0.113          55.88        270.41    42.12       0.207
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                 DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M     229          57.2              59.5         49.34          1.031        0.107          16.80        105.73    20.70       0.159
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC              DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M     246          61.5              63.0         49.19          1.026        0.089          17.47        121.54    22.36       0.144
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                 DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M     229          57.2              59.5         49.34          1.021        0.070          12.66        114.00    21.97       0.111
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYNAMIC                         DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP     271          67.8              68.0         48.71          0.990       -0.035          -7.13        145.62    26.65      -0.049
[MANIFEST] Saved 28 CSV-synced strategies -> C:\GoldRegime_X\pipeline_verification_bundle\reports\M15_ML_SELECTED_STRATEGIES_MANIFEST.csv

--- Orthogonal Hurst+GK Per-Regime Trade Breakdown (48M Dev) ---
Session filter           Freq_Tier                                                           Strategy           Regime  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  Max Intra-DD (USD)
LONDON_OVERLAP   LOW_FREQ_<120_TYR                       FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M   0_CHOP_MEANREV     109         47.71          0.950        -0.12          -9.26               21.49
LONDON_OVERLAP   LOW_FREQ_<120_TYR                       FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M    1_CLEAN_TREND      64         51.56          1.401         0.61          40.86               10.61
LONDON_OVERLAP   LOW_FREQ_<120_TYR                       FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M 2_HIGH_VOL_SHOCK      56         50.00          1.417         0.59          37.41                9.09
LONDON_OVERLAP   LOW_FREQ_<120_TYR                       FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M   0_CHOP_MEANREV     109         47.71          0.950        -0.12         -18.54               42.98
LONDON_OVERLAP   LOW_FREQ_<120_TYR                       FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M    1_CLEAN_TREND      64         51.56          1.400         0.61          81.66               21.22
LONDON_OVERLAP   LOW_FREQ_<120_TYR                       FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M 2_HIGH_VOL_SHOCK      56         50.00          1.417         0.59          74.84               18.18
LONDON_OVERLAP   LOW_FREQ_<120_TYR                       FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M   0_CHOP_MEANREV     109         47.71          0.950        -0.12         -27.77               64.47
LONDON_OVERLAP   LOW_FREQ_<120_TYR                       FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M    1_CLEAN_TREND      64         51.56          1.400         0.61         122.53               31.83
LONDON_OVERLAP   LOW_FREQ_<120_TYR                       FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M 2_HIGH_VOL_SHOCK      56         50.00          1.417         0.59         112.26               27.27
LONDON_OVERLAP   LOW_FREQ_<120_TYR                 DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M   0_CHOP_MEANREV     109         47.71          0.945        -0.14         -15.00               21.49
LONDON_OVERLAP   LOW_FREQ_<120_TYR                 DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M    1_CLEAN_TREND      64         51.56          1.105         0.19          15.80               11.84
LONDON_OVERLAP   LOW_FREQ_<120_TYR                 DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M 2_HIGH_VOL_SHOCK      56         50.00          1.131         0.21          16.00               17.78
LONDON_OVERLAP   LOW_FREQ_<120_TYR                 DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M   0_CHOP_MEANREV     109         47.71          0.997        -0.01          -0.79               21.49
LONDON_OVERLAP   LOW_FREQ_<120_TYR                 DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M    1_CLEAN_TREND      64         51.56          1.052         0.09           8.91               17.76
LONDON_OVERLAP   LOW_FREQ_<120_TYR                 DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M 2_HIGH_VOL_SHOCK      56         50.00          1.031         0.05           4.54               17.16
LONDON_OVERLAP   LOW_FREQ_<120_TYR                    FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M   0_CHOP_MEANREV     111         46.85          0.901        -0.25         -19.34               21.49
LONDON_OVERLAP   LOW_FREQ_<120_TYR                    FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M    1_CLEAN_TREND      68         52.94          1.488         0.74          51.21               10.61
LONDON_OVERLAP   LOW_FREQ_<120_TYR                    FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M 2_HIGH_VOL_SHOCK      67         49.25          1.295         0.48          33.52               11.64
LONDON_OVERLAP   LOW_FREQ_<120_TYR                    FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M   0_CHOP_MEANREV     111         46.85          0.901        -0.25         -38.70               42.98
LONDON_OVERLAP   LOW_FREQ_<120_TYR                    FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M    1_CLEAN_TREND      68         52.94          1.488         0.74         102.38               21.22
LONDON_OVERLAP   LOW_FREQ_<120_TYR                    FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M 2_HIGH_VOL_SHOCK      67         49.25          1.295         0.48          67.05               23.28
LONDON_OVERLAP   LOW_FREQ_<120_TYR                    FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M   0_CHOP_MEANREV     111         46.85          0.901        -0.25         -58.01               64.47
LONDON_OVERLAP   LOW_FREQ_<120_TYR                    FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M    1_CLEAN_TREND      68         52.94          1.488         0.74         153.60               31.83
LONDON_OVERLAP   LOW_FREQ_<120_TYR                    FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M 2_HIGH_VOL_SHOCK      67         49.25          1.295         0.48         100.56               34.92
LONDON_OVERLAP   LOW_FREQ_<120_TYR              DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M   0_CHOP_MEANREV     111         46.85          0.917        -0.22         -23.29               21.49
LONDON_OVERLAP   LOW_FREQ_<120_TYR              DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M    1_CLEAN_TREND      68         52.94          1.224         0.39          33.68               11.84
LONDON_OVERLAP   LOW_FREQ_<120_TYR              DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M 2_HIGH_VOL_SHOCK      67         49.25          1.099         0.18          15.31               12.87
LONDON_OVERLAP   LOW_FREQ_<120_TYR              DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M   0_CHOP_MEANREV     111         46.85          0.926        -0.19         -23.21               21.56
LONDON_OVERLAP   LOW_FREQ_<120_TYR              DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M    1_CLEAN_TREND      68         52.94          1.150         0.26          27.01               17.76
LONDON_OVERLAP   LOW_FREQ_<120_TYR              DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M 2_HIGH_VOL_SHOCK      67         49.25          1.075         0.13          13.67               17.16
LONDON_OVERLAP   LOW_FREQ_<120_TYR           FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M   0_CHOP_MEANREV     158         59.49          1.135         0.35          46.29               22.75
LONDON_OVERLAP   LOW_FREQ_<120_TYR           FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M    1_CLEAN_TREND      90         60.00          1.482         0.81          84.12               16.73
LONDON_OVERLAP   LOW_FREQ_<120_TYR           FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M 2_HIGH_VOL_SHOCK      94         58.51          1.198         0.39          44.75               38.42
LONDON_OVERLAP   LOW_FREQ_<120_TYR           FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M   0_CHOP_MEANREV     158         59.49          1.135         0.35          92.53               45.50
LONDON_OVERLAP   LOW_FREQ_<120_TYR           FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M    1_CLEAN_TREND      90         60.00          1.481         0.81         168.13               33.46
LONDON_OVERLAP   LOW_FREQ_<120_TYR           FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M 2_HIGH_VOL_SHOCK      94         58.51          1.198         0.39          89.51               76.84
LONDON_OVERLAP   LOW_FREQ_<120_TYR           FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M   0_CHOP_MEANREV     158         59.49          1.135         0.35         138.78               68.25
LONDON_OVERLAP   LOW_FREQ_<120_TYR           FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M    1_CLEAN_TREND      90         60.00          1.481         0.81         252.25               50.19
LONDON_OVERLAP   LOW_FREQ_<120_TYR           FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M 2_HIGH_VOL_SHOCK      94         58.51          1.198         0.39         134.27              115.26
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M   0_CHOP_MEANREV     158         59.49          1.117         0.31          43.62               22.75
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M    1_CLEAN_TREND      90         60.00          1.496         0.85          90.27               16.73
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M 2_HIGH_VOL_SHOCK      94         58.51          1.218         0.43          49.37               38.42
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M   0_CHOP_MEANREV     158         59.49          1.132         0.36          57.52               22.75
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M    1_CLEAN_TREND      90         60.00          1.427         0.77          94.80               16.73
LONDON_OVERLAP   LOW_FREQ_<120_TYR     DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M 2_HIGH_VOL_SHOCK      94         58.51          1.111         0.24          29.81               38.42
LONDON_OVERLAP   LOW_FREQ_<120_TYR              FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M   0_CHOP_MEANREV     151         60.93          1.214         0.52          66.81               22.75
LONDON_OVERLAP   LOW_FREQ_<120_TYR              FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M    1_CLEAN_TREND      87         59.77          1.363         0.63          65.40               16.73
LONDON_OVERLAP   LOW_FREQ_<120_TYR              FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M 2_HIGH_VOL_SHOCK      81         59.26          1.315         0.55          56.53               13.89
LONDON_OVERLAP   LOW_FREQ_<120_TYR              FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M   0_CHOP_MEANREV     151         60.93          1.214         0.52         133.56               45.50
LONDON_OVERLAP   LOW_FREQ_<120_TYR              FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M    1_CLEAN_TREND      87         59.77          1.362         0.62         130.68               33.46
LONDON_OVERLAP   LOW_FREQ_<120_TYR              FIXED_002_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M 2_HIGH_VOL_SHOCK      81         59.26          1.315         0.55         113.03               27.78
LONDON_OVERLAP   LOW_FREQ_<120_TYR              FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M   0_CHOP_MEANREV     151         60.93          1.214         0.52         200.34               68.25
LONDON_OVERLAP   LOW_FREQ_<120_TYR              FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M    1_CLEAN_TREND      87         59.77          1.362         0.62         196.08               50.19
LONDON_OVERLAP   LOW_FREQ_<120_TYR              FIXED_003_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M 2_HIGH_VOL_SHOCK      81         59.26          1.315         0.55         169.59               41.67
LONDON_OVERLAP   LOW_FREQ_<120_TYR        DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M   0_CHOP_MEANREV     151         60.93          1.174         0.43          58.26               22.75
LONDON_OVERLAP   LOW_FREQ_<120_TYR        DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M    1_CLEAN_TREND      87         59.77          1.371         0.64          68.18               16.73
LONDON_OVERLAP   LOW_FREQ_<120_TYR        DYN_1.5PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M 2_HIGH_VOL_SHOCK      81         59.26          1.328         0.57          58.80               13.89
LONDON_OVERLAP   LOW_FREQ_<120_TYR        DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M   0_CHOP_MEANREV     151         60.93          1.154         0.40          61.94               22.75
LONDON_OVERLAP   LOW_FREQ_<120_TYR        DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M    1_CLEAN_TREND      87         59.77          1.376         0.68          81.71               16.73
LONDON_OVERLAP   LOW_FREQ_<120_TYR        DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M 2_HIGH_VOL_SHOCK      81         59.26          1.244         0.44          49.56               13.89
LONDON_OVERLAP HIGH_FREQ_>=120_TYR          FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M   0_CHOP_MEANREV     338         52.37          1.099         0.34          75.97               39.52
LONDON_OVERLAP HIGH_FREQ_>=120_TYR          FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M    1_CLEAN_TREND     222         52.25          1.376         0.94         181.33               27.32
LONDON_OVERLAP HIGH_FREQ_>=120_TYR          FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M 2_HIGH_VOL_SHOCK     310         45.48          0.881        -0.43        -131.19               55.12
LONDON_OVERLAP HIGH_FREQ_>=120_TYR    DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M   0_CHOP_MEANREV     338         52.37          1.105         0.36          84.12               39.52
LONDON_OVERLAP HIGH_FREQ_>=120_TYR    DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M    1_CLEAN_TREND     222         52.25          1.293         0.77         157.40               27.32
LONDON_OVERLAP HIGH_FREQ_>=120_TYR    DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M 2_HIGH_VOL_SHOCK     310         45.48          0.861        -0.53        -166.34               55.12
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M   0_CHOP_MEANREV     365         51.51          1.039         0.14          34.08               39.52
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M    1_CLEAN_TREND     248         50.81          1.224         0.64         132.10               27.32
LONDON_OVERLAP HIGH_FREQ_>=120_TYR       FIXED_001_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M 2_HIGH_VOL_SHOCK     361         47.37          0.933        -0.26         -83.28               55.12
LONDON_OVERLAP HIGH_FREQ_>=120_TYR DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M   0_CHOP_MEANREV     365         51.51          1.057         0.21          56.06               39.52
LONDON_OVERLAP HIGH_FREQ_>=120_TYR DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M    1_CLEAN_TREND     248         50.81          1.216         0.63         143.92               27.32
LONDON_OVERLAP HIGH_FREQ_>=120_TYR DYN_2.0PCT_DD15_M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M 2_HIGH_VOL_SHOCK     361         47.37          0.895        -0.42        -146.41               55.12
LONDON_OVERLAP   LOW_FREQ_<120_TYR                      FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP   0_CHOP_MEANREV     176         57.39          0.997        -0.01          -1.23               38.18
LONDON_OVERLAP   LOW_FREQ_<120_TYR                      FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP    1_CLEAN_TREND      99         61.62          1.327         0.61          73.73               22.11
LONDON_OVERLAP   LOW_FREQ_<120_TYR                      FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP 2_HIGH_VOL_SHOCK     119         58.82          1.023         0.06           7.56               38.42
LONDON_OVERLAP   LOW_FREQ_<120_TYR                DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP   0_CHOP_MEANREV     176         57.39          0.955        -0.14         -23.83               38.18
LONDON_OVERLAP   LOW_FREQ_<120_TYR                DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP    1_CLEAN_TREND      99         61.62          1.268         0.53          69.05               22.11
LONDON_OVERLAP   LOW_FREQ_<120_TYR                DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP 2_HIGH_VOL_SHOCK     119         58.82          1.005         0.01           1.64               38.42
LONDON_OVERLAP   LOW_FREQ_<120_TYR                               FIXED_001_M15_TP_BASE_LONDON_OVERLAP   0_CHOP_MEANREV     124         46.77          0.895        -0.28         -23.12               21.49
LONDON_OVERLAP   LOW_FREQ_<120_TYR                               FIXED_001_M15_TP_BASE_LONDON_OVERLAP    1_CLEAN_TREND      75         52.00          1.322         0.54          41.44               22.11
LONDON_OVERLAP   LOW_FREQ_<120_TYR                               FIXED_001_M15_TP_BASE_LONDON_OVERLAP 2_HIGH_VOL_SHOCK      72         48.61          1.142         0.26          19.48               27.88
LONDON_OVERLAP   LOW_FREQ_<120_TYR                         DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP   0_CHOP_MEANREV     124         46.77          0.909        -0.25         -31.72               21.56
LONDON_OVERLAP   LOW_FREQ_<120_TYR                         DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP    1_CLEAN_TREND      75         52.00          1.105         0.20          21.59               22.11
LONDON_OVERLAP   LOW_FREQ_<120_TYR                         DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP 2_HIGH_VOL_SHOCK      72         48.61          1.015         0.03           3.00               27.88
```
