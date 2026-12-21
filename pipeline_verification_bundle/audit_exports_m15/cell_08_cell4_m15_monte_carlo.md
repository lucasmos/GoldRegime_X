# Cell 08 — cell4_m15_monte_carlo [Code | exec=6]

```python
# [M15 EDITION — Strategy_Tester3.ipynb]
# ============================================================================
# CELL 4: ECONOMETRIC MONTE CARLO TRADE-SEQUENCE RESHUFFLING AUDIT (v32)
#         + DEDICATED 0.01 / 0.02 / 0.03 LOT-SIZE SCALING AUDIT
#         + 1,000-CURVE RANDOMNESS BENCHMARK (INCLUDES 0.02/0.03 & REMEDY CHAMPIONS)
# ============================================================================
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MC_INITIAL_EQUITY_USD = float(globals().get("INITIAL_ACCOUNT_BALANCE_USD", 200.0))
MC_LOT_SIZE = float(globals().get("FIXED_LOT_SIZE", 0.01))
MC_N_SIMULATIONS = 5000
MC_SEED = 42
MC_BLOCK_LENGTHS = (5, 10, 20)
MC_REPORT_DIR = Path(globals().get("REPORT_DIR", Path.cwd() / "reports"))

_all_discovered_logs = sorted(p.name for p in MC_REPORT_DIR.glob("M15_*TRADE_LOG*.csv"))
MC_OOS_LOGS = tuple(fn for fn in _all_discovered_logs if any(k in fn.upper() for k in ("HOLDOUT", "WALK_FORWARD")))
MC_FULL_5Y_LOGS = tuple(fn for fn in _all_discovered_logs if fn not in MC_OOS_LOGS)
MC_LOGS = MC_FULL_5Y_LOGS + MC_OOS_LOGS
print(f"[CELL 4 DYNAMIC DISCOVERY] Found {len(MC_LOGS)} trade logs ({len(MC_FULL_5Y_LOGS)} Full-5Y, {len(MC_OOS_LOGS)} OOS/Holdout) in {MC_REPORT_DIR}")
MC_MAX_GROUPS = None
MC_MIN_TRADES = 15  # M15 cadence


def _mc_path(pnls):
    eq = float(MC_INITIAL_EQUITY_USD)
    path = np.empty(len(pnls) + 1)
    path[0] = eq
    ruined = False
    for i, pnl in enumerate(pnls, 1):
        if not ruined:
            eq = max(0.0, eq + max(-eq, float(pnl)))
            if eq <= 0:
                ruined = True
        path[i] = eq
    peak = np.maximum.accumulate(path)
    dd = np.divide(peak - path, peak, out=np.zeros_like(path), where=peak > 0) * 100
    return path, ruined, float(dd.max())


def _mc_simulate(x, method, block_len, seed, span_years=1.0):
    """Vectorized batches keep 5,000 paths practical while honoring account ruin & tracking MC Ann. Sharpe."""
    rng = np.random.default_rng(seed)
    n = len(x)
    terminal = np.empty(MC_N_SIMULATIONS)
    dd = np.empty(MC_N_SIMULATIONS)
    ruin = np.zeros(MC_N_SIMULATIONS, dtype=bool)
    mc_sharpe = np.empty(MC_N_SIMULATIONS)
    scale_ann = np.sqrt(n / max(float(span_years), 0.25))
    batch_size = max(1, min(64, MC_N_SIMULATIONS))
    for lo in range(0, MC_N_SIMULATIONS, batch_size):
        hi = min(lo + batch_size, MC_N_SIMULATIONS)
        b = hi - lo
        if method == "IID_PERMUTATION":
            samples = np.stack([rng.permutation(x) for _ in range(b)])
        elif method == "MOVING_BLOCK_BOOTSTRAP":
            L = int(block_len)
            n_blocks = int(np.ceil(n / L))
            starts = rng.integers(0, n, size=(b, n_blocks))
            offsets = np.arange(L)
            ix = ((starts[:, :, None] + offsets[None, None, :]) % n).reshape(b, -1)[:, :n]
            samples = x[ix]
        else:
            raise ValueError(f"Unknown Monte Carlo method: {method}")
        s_mean = samples.mean(axis=1)
        s_std = samples.std(axis=1, ddof=1)
        mc_sharpe[lo:hi] = np.where(s_std > 1e-12, (s_mean / s_std) * scale_ann, 0.0)
        cash = MC_INITIAL_EQUITY_USD + np.cumsum(samples, axis=1)
        crossed = (cash <= 0)
        ruined = crossed.any(axis=1)
        first = np.where(ruined, crossed.argmax(axis=1), n)
        steps = np.arange(n)[None, :]
        equity = np.where(steps < first[:, None], np.maximum(cash, 0.0), 0.0)
        path = np.concatenate([np.full((b, 1), MC_INITIAL_EQUITY_USD), equity], axis=1)
        peaks = np.maximum.accumulate(path, axis=1)
        drawdowns = np.divide(peaks - path, peaks, out=np.zeros_like(path), where=peaks > 0) * 100.0
        terminal[lo:hi] = path[:, -1]
        dd[lo:hi] = drawdowns.max(axis=1)
        ruin[lo:hi] = ruined
    return terminal, dd, ruin, mc_sharpe


_mc_rows = []
_mc_notes = []
_mc_n_groups = 0
for _file in MC_LOGS:
    _path = MC_REPORT_DIR / _file
    if not _path.exists():
        _mc_notes.append(f"Missing log: {_file}")
        continue
    _df = pd.read_csv(_path, low_memory=False)
    _pnl_col = next((c for c in ("net_pnl", "net_pnl_usd", "pnl_usd") if c in _df.columns), None)
    if _pnl_col is None:
        _mc_notes.append(f"No raw account PnL field in {_file}")
        continue
    _group_col = next((c for c in ("run_label", "Strategy", "strategy", "strategy_name") if c in _df.columns), None)
    if _group_col is None:
        _df["_mc_run"] = _file
        _group_col = "_mc_run"
    _extra = [c for c in ("fold", "session_filter") if c in _df.columns]
    for _key, _g in _df.groupby([_group_col] + _extra, dropna=False, sort=False):
        if MC_MAX_GROUPS is not None and _mc_n_groups >= MC_MAX_GROUPS:
            _mc_notes.append(f"Reached MC_MAX_GROUPS={MC_MAX_GROUPS}")
            break
        _time = next((c for c in ("entry_time", "entry_dt", "entry_timestamp", "dt") if c in _g.columns), None)
        if _time:
            _g = _g.sort_values(_time, kind="stable")
        _x = pd.to_numeric(_g[_pnl_col], errors="coerce").dropna().to_numpy(float)
        if len(_x) < MC_MIN_TRADES:
            continue
        if not np.isfinite(_x).all():
            _mc_notes.append(f"Nonfinite PnL skipped: {_file} / {_key}")
            continue
        _mc_n_groups += 1
        _name = " | ".join(map(str, _key if isinstance(_key, tuple) else (_key,)))
        _losses = _x[_x < 0]
        _wins = _x[_x > 0]
        _dir_col = next((c for c in ("trade_direction", "side") if c in _g.columns), None)
        if _dir_col is not None:
            _dirs = _g[_dir_col].astype(str).str.upper().to_numpy()
            _n_long = int((_dirs == "LONG").sum())
            _n_short = int((_dirs == "SHORT").sum())
            _l_pnls = pd.to_numeric(_g.loc[_dirs == "LONG", _pnl_col], errors="coerce").dropna()
            _s_pnls = pd.to_numeric(_g.loc[_dirs == "SHORT", _pnl_col], errors="coerce").dropna()
            _l_pnl = round(float(_l_pnls.sum()), 2)
            _s_pnl = round(float(_s_pnls.sum()), 2)
            _l_wr = round(float((_l_pnls > 0).mean() * 100), 2) if len(_l_pnls) else np.nan
            _s_wr = round(float((_s_pnls > 0).mean() * 100), 2) if len(_s_pnls) else np.nan
        else:
            _n_long = np.nan; _n_short = np.nan; _l_pnl = np.nan; _s_pnl = np.nan; _l_wr = np.nan; _s_wr = np.nan
        _loss_mask = _x < 0
        _streak = 0
        _max_loss_streak = 0
        for _is_loss in _loss_mask:
            _streak = _streak + 1 if _is_loss else 0
            _max_loss_streak = max(_max_loss_streak, _streak)
        _lag1 = float(pd.Series(_x).autocorr(lag=1)) if len(_x) > 2 and np.std(_x) > 0 else np.nan
        _skew = float(pd.Series(_x).skew()) if len(_x) > 2 else np.nan
        _excess_kurt = float(pd.Series(_x).kurt()) if len(_x) > 3 else np.nan
        _hist, _hist_ruin, _hist_dd = _mc_path(_x)
        _hist_account_report = float(pd.to_numeric(_g["account_net_pnl"], errors="coerce").fillna(0).sum()) if "account_net_pnl" in _g.columns else np.nan
        _lot_str = (
            f"{_g['lots'].min():.2f}-{_g['lots'].max():.2f}"
            if ("lots" in _g.columns and _g["lots"].nunique() > 1)
            else (f"{float(_g['lots'].iloc[0]):.2f}" if "lots" in _g.columns else f"{MC_LOT_SIZE:.2f}")
        )
        if _time:
            _dts_mc = pd.to_datetime(_g[_time], utc=True, errors="coerce").dropna()
            _span_yrs_mc = max((_dts_mc.max() - _dts_mc.min()).total_seconds() / (365.25 * 86400.0), 0.25) if len(_dts_mc) >= 2 else 1.0
        else:
            _span_yrs_mc = 1.0
        _x_std = float(np.std(_x, ddof=1)) if len(_x) > 1 else 0.0
        _hist_trade_sharpe = round(float(np.mean(_x) / _x_std * np.sqrt(len(_x))), 2) if _x_std > 1e-12 else 0.0
        _hist_ann_sharpe = round(float(np.mean(_x) / _x_std * np.sqrt(len(_x) / _span_yrs_mc)), 2) if _x_std > 1e-12 else 0.0
        _methods = [("IID_PERMUTATION", None)] + [("MOVING_BLOCK_BOOTSTRAP", L) for L in MC_BLOCK_LENGTHS]
        for _mi, (_method, _L) in enumerate(_methods):
            _terminal, _dds, _ruin, _mc_sh = _mc_simulate(_x, _method, _L, MC_SEED + _mc_n_groups * 101 + _mi, span_years=_span_yrs_mc)
            _mc_rows.append({
                "Source Log": _file, "Strategy Group": _name, "Lot Size": _lot_str,
                "PnL Field": _pnl_col, "Method": _method, "Block Length (trades)": _L,
                "Trades": len(_x), "Long Trades": _n_long, "Short Trades": _n_short,
                "Long PnL (USD)": _l_pnl, "Short PnL (USD)": _s_pnl,
                "Long Win Rate (%)": _l_wr, "Short Win Rate (%)": _s_wr,
                "Simulations": MC_N_SIMULATIONS,
                "Loss Rate (%)": round(float((_x < 0).mean() * 100), 2),
                "Avg Win (USD)": round(float(_wins.mean()), 4) if len(_wins) else np.nan,
                "Avg Loss (USD)": round(float(_losses.mean()), 4) if len(_losses) else np.nan,
                "Max Consecutive Losses": int(_max_loss_streak),
                "Trade PnL Lag1 Autocorrelation": round(_lag1, 4) if np.isfinite(_lag1) else np.nan,
                "Trade PnL Skewness": round(_skew, 4) if np.isfinite(_skew) else np.nan,
                "Trade PnL Excess Kurtosis": round(_excess_kurt, 4) if np.isfinite(_excess_kurt) else np.nan,
                "Historical Net PnL (USD)": round(_hist[-1] - MC_INITIAL_EQUITY_USD, 2),
                "Historical Trade Sharpe": _hist_trade_sharpe,
                "Historical Ann. Sharpe": _hist_ann_sharpe,
                "Median MC Ann. Sharpe": round(float(np.median(_mc_sh)), 2),
                "P05 MC Ann. Sharpe": round(float(np.percentile(_mc_sh, 5)), 2),
                "Logged Account Net PnL (USD)": round(_hist_account_report, 2) if np.isfinite(_hist_account_report) else np.nan,
                "Historical Trade-Close MaxDD (%)": round(_hist_dd, 2),
                "Median Terminal Equity (USD)": round(float(np.median(_terminal)), 2),
                "P05 Terminal Equity (USD)": round(float(np.percentile(_terminal, 5)), 2),
                "P95 Terminal Equity (USD)": round(float(np.percentile(_terminal, 95)), 2),
                "P(ending above start) (%)": round(float((_terminal > MC_INITIAL_EQUITY_USD).mean() * 100), 2),
                "Ruin Probability (%)": round(float(_ruin.mean() * 100), 2),
                "Median Trade-Close MaxDD (%)": round(float(np.median(_dds)), 2),
                "P95 Trade-Close MaxDD (%)": round(float(np.percentile(_dds, 95)), 2),
                "P(Trade-Close DD < 15%) (%)": round(float((_dds < 15).mean() * 100), 2),
                "P(Trade-Close DD < 30%) (%)": round(float((_dds < 30).mean() * 100), 2),
                "Costs": "Embedded in net_pnl; not re-estimated",
                "Caveat": "Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD",
            })
    if MC_MAX_GROUPS is not None and _mc_n_groups >= MC_MAX_GROUPS:
        break

_mc = pd.DataFrame(_mc_rows)
if not _mc.empty:
    _mc = _mc.sort_values(
        ["Ruin Probability (%)", "P95 Trade-Close MaxDD (%)", "P(ending above start) (%)", "Median Terminal Equity (USD)"],
        ascending=[True, True, False, False], kind="stable"
    )
    _mc_out = MC_REPORT_DIR / "M15_MONTE_CARLO_RESHUFFLING_AUDIT.csv"
    _mc_out.parent.mkdir(parents=True, exist_ok=True)
    _mc.to_csv(_mc_out, index=False)
    print(f"[MONTE CARLO] Wrote {len(_mc):,} results to {_mc_out}; {_mc_n_groups} groups, {MC_N_SIMULATIONS} simulations per method.")
    if _mc_notes:
        print("Notes:", " | ".join(_mc_notes[:20]))

    _cols_mc = [
        "Source Log", "Strategy Group", "Lot Size", "Method", "Block Length (trades)",
        "Trades", "Historical Net PnL (USD)", "Historical Ann. Sharpe", "P05 MC Ann. Sharpe", "P(ending above start) (%)",
        "Ruin Probability (%)", "Median Trade-Close MaxDD (%)", "P95 Trade-Close MaxDD (%)",
        "Median Terminal Equity (USD)"
    ]
    _m_mask = (_mc["Method"] == "IID_PERMUTATION") | (_mc["Block Length (trades)"] == 20)

    # 1. Dedicated 0.01 vs 0.02 vs 0.03 Fixed-Lot Scaling Monte Carlo Audit (5-Year & 12M Holdout)
    _lot_5y = _mc[(_mc["Source Log"] == "M15_DYNAMIC_RISK_TRADE_LOG.csv") & (_mc["Lot Size"].isin(["0.01", "0.02", "0.03"])) & (_mc["Method"] == "IID_PERMUTATION")].sort_values(["Strategy Group", "Lot Size"])
    if not _lot_5y.empty:
        print("\n=== FIXED-LOT SCALING (0.01 vs 0.02 vs 0.03) — 5-YEAR FULL-SAMPLE MONTE CARLO AUDIT (IID) ===")
        print(_lot_5y[_cols_mc].to_string(index=False))

    _lot_12m = _mc[(_mc["Source Log"] == "M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv") & (_mc["Lot Size"].isin(["0.01", "0.02", "0.03"])) & (_mc["Method"] == "IID_PERMUTATION")].sort_values(["Strategy Group", "Lot Size"])
    if not _lot_12m.empty:
        print("\n=== FIXED-LOT SCALING (0.01 vs 0.02 vs 0.03) — 12M HOLDOUT MONTE CARLO AUDIT (CELL 2, IID) ===")
        print(_lot_12m[_cols_mc].to_string(index=False))

    _lot_c3b = _mc[(_mc["Source Log"] == "M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv") & (_mc["Lot Size"].isin(["0.02", "0.03"])) & (_mc["Historical Net PnL (USD)"] > 0) & (_mc["Method"] == "IID_PERMUTATION")]
    if not _lot_c3b.empty:
        print("\n=== FIXED-LOT 0.02 & 0.03 — 12M HOLDOUT MONTE CARLO AUDIT (CELL 3B TOP 20 GATED, IID) ===")
        print(_lot_c3b[_cols_mc].head(20).to_string(index=False))

    # 2. Standard 5-Year & 12M Holdout Leaderboards
    _full5y = _mc[(_mc["Source Log"].isin(MC_FULL_5Y_LOGS)) & (_mc["Historical Net PnL (USD)"] > 0) & (_mc["Trades"] >= 60) & _m_mask].copy()
    _top = _full5y.drop_duplicates(["Source Log", "Strategy Group", "Method"]).head(16).copy()
    print(f"\n=== 5-YEAR FULL-SAMPLE MONTE CARLO SURVIVAL LEADERBOARD (Start=${MC_INITIAL_EQUITY_USD:.0f}; Trades >= 60; IID & Block-20) ===")
    print(_top[_cols_mc].to_string(index=False) if not _top.empty else "No 5-year strategy qualified.")

    _econ_mc = _mc[(_mc["Source Log"].str.contains("ECON_VOL", case=False)) & (_mc["Source Log"].str.contains("HOLDOUT", case=False)) & (_mc["Historical Net PnL (USD)"] > 0) & _m_mask].copy()
    if not _econ_mc.empty:
        print("\n=== 12-MONTH UNTOUCHED HOLDOUT MONTE CARLO AUDIT (CELL 3B TOP 20 GATED CHAMPIONS — IID & Block-20) ===")
        print(_econ_mc[_cols_mc].head(20).to_string(index=False))

    _labels = [f"{r['Strategy Group'][:26]}\n{r['Method'].replace('_', ' ')}" for _, r in _top.iterrows()]
    _y = np.arange(len(_top))
    if not _top.empty:
        _fig, (_a, _b) = plt.subplots(2, 1, figsize=(13, max(6, 0.42 * len(_top) + 2)), gridspec_kw={"height_ratios": [1, 1.2]}, constrained_layout=True)
        _a.barh(_y, 100 - _top["Ruin Probability (%)"], color="#3b8f6b", label="Survival")
        _a.barh(_y, _top["Ruin Probability (%)"], left=100 - _top["Ruin Probability (%)"], color="#cf5c5c", label="Ruin")
        _a.set_yticks(_y, labels=_labels, fontsize=6); _a.invert_yaxis(); _a.set_xlim(0, 100)
        _a.set_xlabel("Monte Carlo paths (%)"); _a.set_title("Survival and ruin sensitivity"); _a.legend(fontsize=7)
        _b.barh(_y, _top["Median Trade-Close MaxDD (%)"], color="#5b8db8", label="Median MaxDD")
        _b.errorbar(_top["Median Trade-Close MaxDD (%)"], _y,
                    xerr=np.vstack([np.zeros(len(_top)), np.maximum(0, _top["P95 Trade-Close MaxDD (%)"] - _top["Median Trade-Close MaxDD (%)"])]),
                    fmt="none", ecolor="#222", capsize=2, label="P95 tail")
        _b.set_yticks(_y, labels=_labels, fontsize=6); _b.invert_yaxis()
        _b.set_xlabel("Trade-close account drawdown (%)"); _b.set_title("Median drawdown and P95 tail"); _b.grid(axis="x", alpha=0.2)
        plt.show(); plt.close(_fig)
else:
    print("No eligible trade logs. Run cells 1 and 2 first; then check the reports folder and logged PnL fields.")
    if _mc_notes:
        print("Notes:", " | ".join(_mc_notes[:20]))

# ============================================================================
# PART B: RANDOMNESS BENCHMARK CURVES TEST (INDUSTRY STANDARD: BEAT >= 95%)
# ============================================================================
RAND_N_CURVES = 1000
RAND_PLOT_CURVES = 100
RAND_PASS_THRESHOLD_PCT = 95.0
RAND_SEED = 2026

RAND_TARGET_STRATEGIES = []
_rand_seen = set()
if not _mc.empty:
    _mc_iid = _mc[(_mc["Method"] == "IID_PERMUTATION") & (_mc["Historical Net PnL (USD)"] > 0)].copy()
    _mc_iid["Raw_Label"] = _mc_iid["Strategy Group"].astype(str).str.split(" | ", regex=False).str[0]

    _c3b_pool = _mc_iid[_mc_iid["Source Log"].str.contains("ECON_VOL", case=False) & _mc_iid["Source Log"].str.contains("HOLDOUT", case=False)]
    _c2_pool  = _mc_iid[(~_mc_iid["Source Log"].str.contains("ECON_VOL", case=False)) & _mc_iid["Source Log"].str.contains("HOLDOUT", case=False)]
    _5y_pool  = _mc_iid[_mc_iid["Source Log"].isin(MC_FULL_5Y_LOGS) & (~_mc_iid["Source Log"].str.contains("SWEEP|REMEDY", case=False, regex=True))]

    _pools = [
        (_c3b_pool[_c3b_pool["Trades"] >= 60].head(4),                                                                       "12M_C3B_HF"),
        (_c3b_pool[_c3b_pool["Trades"] < 60].head(2),                                                                        "12M_C3B_OV"),
        (_c3b_pool[_c3b_pool["Raw_Label"].str.contains("DUAL_HYBRID", regex=False)].head(3),                                 "12M_C3B_HYB"),
        (_c3b_pool[_c3b_pool["Raw_Label"].str.contains("H1_TREND", regex=False)].head(2),                                    "12M_C3B_H1"),
        (_c3b_pool[_c3b_pool["Raw_Label"].str.contains("M15_TP_", regex=False)].head(2),                                     "12M_C3B_TP"),
        (_c3b_pool[_c3b_pool["Raw_Label"].str.contains("M15_VE_", regex=False)].head(2),                                     "12M_C3B_VE"),
        (_c2_pool.head(3),                                                                                                   "12M_C2_TOP"),
        (_5y_pool[_5y_pool["Trades"] >= 150].head(3),                                                                        "5Y_HF"),
        (_5y_pool[_5y_pool["Lot Size"].isin(["0.02", "0.03"])].head(3),                                                      "5Y_LOT"),
    ]
    for _sub_sel, _prefix in _pools:
        for _, _rr in _sub_sel.iterrows():
            _key = (_rr["Source Log"], str(_rr["Raw_Label"]))
            if _key not in _rand_seen:
                _rand_seen.add(_key)
                RAND_TARGET_STRATEGIES.append((f"{_prefix}__{_rr['Raw_Label']}", _rr["Source Log"], _rr["Raw_Label"], _rr["Lot Size"]))
print(f"[CELL 4 DYNAMIC DISCOVERY] Auto-selected {len(RAND_TARGET_STRATEGIES)} strategies (incl. 0.02/0.03 lots & Remedy winners) for 1,000-Curve Randomness Benchmark.")


def _run_randomness_benchmark(sub_df, seed=RAND_SEED):
    rng = np.random.default_rng(seed)
    net = pd.to_numeric(sub_df["net_pnl"], errors="coerce").dropna().to_numpy(float)
    if "gross_pnl" in sub_df.columns:
        gross = pd.to_numeric(sub_df["gross_pnl"], errors="coerce").fillna(0.0).to_numpy(float)[:len(net)]
        costs = gross - net
    else:
        gross = net.copy()
        costs = np.zeros_like(net)
    n = len(net)
    actual_curve = np.concatenate([[MC_INITIAL_EQUITY_USD], np.maximum(0.0, MC_INITIAL_EQUITY_USD + np.cumsum(net))])
    actual_term = float(actual_curve[-1])
    _r_dt_col = next((c for c in ("entry_time", "entry_dt", "entry_timestamp", "dt") if c in sub_df.columns), None)
    if _r_dt_col:
        _r_dts = pd.to_datetime(sub_df[_r_dt_col], utc=True, errors="coerce").dropna()
        _r_span = max((_r_dts.max() - _r_dts.min()).total_seconds() / (365.25 * 86400.0), 0.25) if len(_r_dts) >= 2 else 1.0
    else:
        _r_span = 1.0
    _r_sd = float(np.std(net, ddof=1)) if n > 1 else 0.0
    actual_ann_sharpe = float(np.mean(net) / _r_sd * np.sqrt(n / _r_span)) if _r_sd > 1e-12 else 0.0

    signs = rng.choice([-1.0, 1.0], size=(RAND_N_CURVES, n))
    rand_pnls_cost = signs * gross[None, :] - costs[None, :]
    rand_curves_cost = np.concatenate(
        [np.full((RAND_N_CURVES, 1), MC_INITIAL_EQUITY_USD),
         np.maximum(0.0, MC_INITIAL_EQUITY_USD + np.cumsum(rand_pnls_cost, axis=1))],
        axis=1
    )
    rand_term_cost = rand_curves_cost[:, -1]
    beat_cost_pct = float((actual_term > rand_term_cost).mean() * 100.0)
    p_val_cost = float((rand_term_cost >= actual_term).mean())

    rand_pnls_strict = signs * net[None, :]
    rand_term_strict = np.maximum(0.0, MC_INITIAL_EQUITY_USD + rand_pnls_strict.sum(axis=1))
    beat_strict_pct = float((actual_term > rand_term_strict).mean() * 100.0)
    p_val_strict = float((rand_term_strict >= actual_term).mean())

    return {
        "n_trades": n, "actual_curve": actual_curve, "actual_term": actual_term,
        "actual_pnl": actual_term - MC_INITIAL_EQUITY_USD,
        "actual_ann_sharpe": actual_ann_sharpe,
        "rand_curves_cost": rand_curves_cost, "rand_term_cost": rand_term_cost,
        "p95_rand_term": float(np.percentile(rand_term_cost, 95)),
        "med_rand_term": float(np.median(rand_term_cost)),
        "beat_cost_pct": beat_cost_pct, "p_val_cost": p_val_cost,
        "beat_strict_pct": beat_strict_pct, "p_val_strict": p_val_strict,
    }


_rand_rows = []
_rand_plot_cache = {}
for _ri, (_rname, _rfile, _rlbl, _rlot) in enumerate(RAND_TARGET_STRATEGIES):
    _rpath = MC_REPORT_DIR / _rfile
    if not _rpath.exists():
        continue
    _rdf = pd.read_csv(_rpath, low_memory=False)
    _rsub = _rdf[_rdf["run_label"] == _rlbl].copy()
    if len(_rsub) < MC_MIN_TRADES:
        continue
    _rtime = next((c for c in ("entry_time", "entry_dt", "entry_timestamp", "dt") if c in _rsub.columns), None)
    if _rtime:
        _rsub = _rsub.sort_values(_rtime, kind="stable")
    _out = _run_randomness_benchmark(_rsub, seed=RAND_SEED + _ri * 37)
    _verdict = "PASS (>=95%)" if _out["beat_cost_pct"] >= RAND_PASS_THRESHOLD_PCT else "FAIL (<95%)"
    _strict_v = "PASS (>=95%)" if _out["beat_strict_pct"] >= RAND_PASS_THRESHOLD_PCT else "MARGINAL (<95%)"
    _rand_rows.append({
        "Strategy": _rname, "Lot Size": _rlot, "Trades": _out["n_trades"],
        "Actual Net PnL ($)": round(_out["actual_pnl"], 2),
        "Ann. Sharpe": round(_out["actual_ann_sharpe"], 2),
        "Random Med Equity ($)": round(_out["med_rand_term"], 2),
        "Random P95 Equity ($)": round(_out["p95_rand_term"], 2),
        "Actual Terminal ($)": round(_out["actual_term"], 2),
        "Beat Random w/Costs (%)": round(_out["beat_cost_pct"], 2),
        "p-value (w/Costs)": round(_out["p_val_cost"], 4),
        "Beat Strict 0-Cost (%)": round(_out["beat_strict_pct"], 2),
        "p-value (Strict)": round(_out["p_val_strict"], 4),
        "Verdict (95% Std)": _verdict, "Strict Verdict": _strict_v,
    })
    if len(_rand_plot_cache) < 4:
        _rand_plot_cache[_rname] = _out

if _rand_rows:
    _rand_df = pd.DataFrame(_rand_rows)
    _rand_out_path = MC_REPORT_DIR / "M15_MONTE_CARLO_RANDOMNESS_BENCHMARK.csv"
    _rand_df.to_csv(_rand_out_path, index=False)
    print(f"\n=== PART B: RANDOMNESS BENCHMARK CURVES AUDIT ({RAND_N_CURVES:,} RANDOM CURVES | INDUSTRY STANDARD: BEAT >= {RAND_PASS_THRESHOLD_PCT:.0f}%) ===")
    print(_rand_df[["Strategy", "Lot Size", "Trades", "Actual Net PnL ($)", "Ann. Sharpe", "Random P95 Equity ($)", "Actual Terminal ($)",
                    "Beat Random w/Costs (%)", "Beat Strict 0-Cost (%)", "Verdict (95% Std)"]].to_string(index=False))
    print(f"[RANDOMNESS AUDIT] Saved to {_rand_out_path}")

    if _rand_plot_cache:
        _n_pl = len(_rand_plot_cache)
        _rfig, _rax = plt.subplots(_n_pl, 2, figsize=(14, 3.8 * _n_pl), gridspec_kw={"width_ratios": [3.2, 1.0]}, constrained_layout=True)
        if _n_pl == 1:
            _rax = np.array([_rax])
        for _row_i, (_pname, _pdata) in enumerate(_rand_plot_cache.items()):
            _ax_fan, _ax_hist = _rax[_row_i, 0], _rax[_row_i, 1]
            _x_trades = np.arange(_pdata["n_trades"] + 1)
            for _rc in _pdata["rand_curves_cost"][:RAND_PLOT_CURVES]:
                _ax_fan.plot(_x_trades, _rc, color="#455A64", alpha=0.14, lw=0.6)
            _p95_env = np.percentile(_pdata["rand_curves_cost"], 95, axis=0)
            _ax_fan.plot(_x_trades, _p95_env, color="#D32F2F", ls="--", lw=1.2, label="Random P95 Threshold")
            _ax_fan.plot(_x_trades, _pdata["actual_curve"], color="#FFB300", lw=2.2, label=f"Strategy (${_pdata['actual_term']:,.0f})")
            _ax_fan.axhline(MC_INITIAL_EQUITY_USD, color="#90A4AE", ls=":", lw=0.8)
            _badge_col = "#2E7D32" if _pdata["beat_cost_pct"] >= RAND_PASS_THRESHOLD_PCT else "#C62828"
            _ax_fan.set_title(f"{_pname[:55]} | Beats {_pdata['beat_cost_pct']:.1f}% of Random Curves (Strict 0-Cost: {_pdata['beat_strict_pct']:.1f}%)",
                              color=_badge_col, fontweight="bold", fontsize=10)
            _ax_fan.set_xlabel("Trade #"); _ax_fan.set_ylabel("Account Equity (USD)")
            _ax_fan.legend(loc="upper left", fontsize=8); _ax_fan.grid(alpha=0.2)

            _ax_hist.hist(_pdata["rand_term_cost"], bins=30, orientation="horizontal", color="#37474F", alpha=0.75)
            _ax_hist.axhline(_pdata["p95_rand_term"], color="#D32F2F", ls="--", lw=1.2, label="P95")
            _ax_hist.axhline(_pdata["actual_term"], color="#FFB300", lw=2.2, label="Actual")
            _ax_hist.set_title("Random Terminal Dist.", fontsize=9)
            _ax_hist.set_xlabel("Count"); _ax_hist.grid(alpha=0.2)
            _ax_hist.legend(loc="lower right", fontsize=7)
        _rfig.suptitle(f"Strategy vs {RAND_N_CURVES:,} Random-Direction Curves (Industry Standard: Beat >= 95%)", fontsize=12, fontweight="bold")
        plt.show(); plt.close(_rfig)
```

## Cell 08 Output

```text
[CELL 4 DYNAMIC DISCOVERY] Found 15 trade logs (9 Full-5Y, 6 OOS/Holdout) in reports
[MONTE CARLO] Wrote 2,388 results to reports\M15_MONTE_CARLO_RESHUFFLING_AUDIT.csv; 597 groups, 5000 simulations per method.

=== FIXED-LOT SCALING (0.01 vs 0.02 vs 0.03) — 5-YEAR FULL-SAMPLE MONTE CARLO AUDIT (IID) ===
                    Source Log                                      Strategy Group Lot Size          Method  Block Length (trades)  Trades  Historical Net PnL (USD)  Historical Ann. Sharpe  P05 MC Ann. Sharpe  P(ending above start) (%)  Ruin Probability (%)  Median Trade-Close MaxDD (%)  P95 Trade-Close MaxDD (%)  Median Terminal Equity (USD)
M15_DYNAMIC_RISK_TRADE_LOG.csv DYN_1.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP     0.01 IID_PERMUTATION                    NaN     502                    591.64                    1.14                1.14                      100.0                   0.0                         15.88                      27.49                       1091.64
M15_DYNAMIC_RISK_TRADE_LOG.csv       DYN_1.0PCT_DD15_M15_IND_ALL_CORE_COMBO_LDN_NY     0.01 IID_PERMUTATION                    NaN     262                    293.16                    0.61                0.61                      100.0                   0.0                         19.99                      33.95                        793.16

=== FIXED-LOT SCALING (0.01 vs 0.02 vs 0.03) — 12M HOLDOUT MONTE CARLO AUDIT (CELL 2, IID) ===
                                      Source Log                                                          Strategy Group Lot Size          Method  Block Length (trades)  Trades  Historical Net PnL (USD)  Historical Ann. Sharpe  P05 MC Ann. Sharpe  P(ending above start) (%)  Ruin Probability (%)  Median Trade-Close MaxDD (%)  P95 Trade-Close MaxDD (%)  Median Terminal Equity (USD)
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                    M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN     108                    511.58                    2.59                2.59                     100.00                  0.00                         13.01                      22.52                       1011.58
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv            M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FLAT15M | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN      85                    267.99                    1.50                1.50                     100.00                  0.00                         16.16                      26.95                        767.99
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv         M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_FP_NEWS10M | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN      94                    356.09                    1.95                1.95                     100.00                  0.00                         14.37                      24.69                        856.09
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv     M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_NEWS_BLOCK_30M | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN      86                    413.14                    2.29                2.29                     100.00                  0.00                         12.67                      21.91                        913.14
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv        M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP_NO_NEWS_10M | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN     104                    483.05                    2.48                2.48                     100.00                  0.00                         13.31                      23.14                        983.05
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                                  M15_IND_ALL_CORE_COMBO_LDN_NY | LDN_NY     0.01 IID_PERMUTATION                    NaN      66                    212.70                    1.09                1.09                     100.00                  0.00                         19.13                      31.62                        712.70
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                          M15_IND_ALL_CORE_COMBO_LDN_NY_FLAT15M | LDN_NY     0.01 IID_PERMUTATION                    NaN      53                    201.42                    1.18                1.18                     100.00                  0.00                         16.30                      27.38                        701.42
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                       M15_IND_ALL_CORE_COMBO_LDN_NY_FP_NEWS10M | LDN_NY     0.01 IID_PERMUTATION                    NaN      55                    229.30                    1.34                1.34                     100.00                  0.00                         15.49                      26.22                        729.30
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                   M15_IND_ALL_CORE_COMBO_LDN_NY_NEWS_BLOCK_30M | LDN_NY     0.01 IID_PERMUTATION                    NaN      53                    197.67                    1.14                1.14                     100.00                  0.00                         16.78                      28.12                        697.67
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                      M15_IND_ALL_CORE_COMBO_LDN_NY_NO_NEWS_10M | LDN_NY     0.01 IID_PERMUTATION                    NaN      65                    226.46                    1.17                1.17                     100.00                  0.00                         18.55                      30.90                        726.46
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN     308                    396.90                    1.09                1.09                      99.92                  0.08                         33.69                      59.17                        896.90
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv        M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FLAT15M | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN     264                    408.66                    1.23                1.23                     100.00                  0.00                         29.48                      52.05                        908.66
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv     M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_FP_NEWS10M | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN     289                    374.13                    1.07                1.07                      99.98                  0.02                         32.58                      57.58                        874.13
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_NEWS_BLOCK_30M | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN     263                    288.92                    0.84                0.84                      99.98                  0.02                         35.20                      60.91                        788.92
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv    M15_IND_SUPERTREND_H1_SL1_75_TP2_5_OVLP_NO_NEWS_10M | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN     301                    409.72                    1.13                1.13                     100.00                  0.00                         33.16                      58.95                        909.72
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                             M15_TP_BASE_LONDON_OVERLAP | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN      76                    230.43                    1.78                1.78                     100.00                  0.00                         10.36                      17.18                        730.43
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                     M15_TP_BASE_LONDON_OVERLAP_FLAT15M | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN      67                    218.38                    1.79                1.79                     100.00                  0.00                          9.35                      15.42                        718.38
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                  M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN      71                    229.69                    1.84                1.84                     100.00                  0.00                          9.58                      16.13                        729.69
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv              M15_TP_BASE_LONDON_OVERLAP_NEWS_BLOCK_30M | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN      67                    247.73                    2.00                2.00                     100.00                  0.00                          8.91                      14.78                        747.73
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                 M15_TP_BASE_LONDON_OVERLAP_NO_NEWS_10M | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN      74                    231.65                    1.80                1.80                     100.00                  0.00                         10.10                      16.84                        731.65
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                             M15_VE_BASE_LONDON_OVERLAP | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN      41                     64.07                    0.72                0.72                     100.00                  0.00                         11.38                      17.85                        564.07
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                     M15_VE_BASE_LONDON_OVERLAP_FLAT15M | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN      25                     47.30                    0.70                0.70                     100.00                  0.00                          9.60                      15.25                        547.30
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                  M15_VE_BASE_LONDON_OVERLAP_FP_NEWS10M | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN      32                    -28.86                   -0.39               -0.39                       0.00                  0.00                         16.71                      24.28                        471.14
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv              M15_VE_BASE_LONDON_OVERLAP_NEWS_BLOCK_30M | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN      28                     18.68                    0.26                0.26                     100.00                  0.00                         11.85                      18.18                        518.68
M15_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                 M15_VE_BASE_LONDON_OVERLAP_NO_NEWS_10M | LONDON_OVERLAP     0.01 IID_PERMUTATION                    NaN      39                     44.83                    0.51                0.51                     100.00                  0.00                         12.33                      19.52                        544.83

=== FIXED-LOT 0.02 & 0.03 — 12M HOLDOUT MONTE CARLO AUDIT (CELL 3B TOP 20 GATED, IID) ===
                        Source Log                                                                       Strategy Group Lot Size          Method  Block Length (trades)  Trades  Historical Net PnL (USD)  Historical Ann. Sharpe  P05 MC Ann. Sharpe  P(ending above start) (%)  Ruin Probability (%)  Median Trade-Close MaxDD (%)  P95 Trade-Close MaxDD (%)  Median Terminal Equity (USD)
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv              FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE | LONDON_OVERLAP     0.02 IID_PERMUTATION                    NaN      67                    436.80                    1.79                1.79                      100.0                   0.0                         15.90                      28.44                        936.80
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv          FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HURST_GK_CAP | LONDON_OVERLAP     0.02 IID_PERMUTATION                    NaN      57                    211.75                    1.23                1.23                      100.0                   0.0                         17.05                      28.44                        711.75
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv    FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP | LONDON_OVERLAP     0.02 IID_PERMUTATION                    NaN      57                    211.75                    1.23                1.23                      100.0                   0.0                         16.89                      28.51                        711.75
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv           FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__BASELINE | LONDON_OVERLAP     0.02 IID_PERMUTATION                    NaN      71                    459.43                    1.84                1.84                      100.0                   0.0                         16.24                      28.90                        959.43
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv       FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HURST_GK_CAP | LONDON_OVERLAP     0.02 IID_PERMUTATION                    NaN      61                    234.38                    1.29                1.29                      100.0                   0.0                         17.63                      29.61                        734.38
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP | LONDON_OVERLAP     0.02 IID_PERMUTATION                    NaN      61                    234.38                    1.29                1.29                      100.0                   0.0                         17.61                      29.65                        734.38
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv           FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HAR_RV_GATE | LONDON_OVERLAP     0.02 IID_PERMUTATION                    NaN      66                    317.80                    1.47                1.47                      100.0                   0.0                         17.58                      30.73                        817.80
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv        FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HAR_RV_GATE | LONDON_OVERLAP     0.02 IID_PERMUTATION                    NaN      70                    340.43                    1.53                1.53                      100.0                   0.0                         17.93                      30.79                        840.43
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv    FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_BROADCAST | LONDON_OVERLAP     0.02 IID_PERMUTATION                    NaN      65                    207.18                    1.11                1.11                      100.0                   0.0                         19.27                      31.95                        707.18
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv          FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__ATR_CAP_ONLY | LONDON_OVERLAP     0.02 IID_PERMUTATION                    NaN      65                    207.18                    1.11                1.11                      100.0                   0.0                         19.28                      31.96                        707.18
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv          FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HMM_ORTHO_GK | LONDON_OVERLAP     0.02 IID_PERMUTATION                    NaN      49                    139.50                    0.83                0.83                      100.0                   0.0                         20.02                      32.64                        639.50
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv       FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__ATR_CAP_ONLY | LONDON_OVERLAP     0.02 IID_PERMUTATION                    NaN      69                    229.81                    1.17                1.17                      100.0                   0.0                         19.78                      33.06                        729.81
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_BROADCAST | LONDON_OVERLAP     0.02 IID_PERMUTATION                    NaN      69                    229.81                    1.17                1.17                      100.0                   0.0                         19.70                      33.10                        729.81
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv       FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HMM_ORTHO_GK | LONDON_OVERLAP     0.02 IID_PERMUTATION                    NaN      53                    162.13                    0.91                0.91                      100.0                   0.0                         20.42                      33.86                        662.13
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv      FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_M15_DESEAS | LONDON_OVERLAP     0.02 IID_PERMUTATION                    NaN      63                    111.62                    0.64                0.64                      100.0                   0.0                         22.34                      35.62                        611.62
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv   FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_M15_DESEAS | LONDON_OVERLAP     0.02 IID_PERMUTATION                    NaN      67                    134.25                    0.73                0.73                      100.0                   0.0                         22.28                      36.49                        634.25
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv              FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE | LONDON_OVERLAP     0.03 IID_PERMUTATION                    NaN      67                    655.18                    1.79                1.79                      100.0                   0.0                         21.37                      39.56                       1155.18
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv    FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP | LONDON_OVERLAP     0.03 IID_PERMUTATION                    NaN      57                    317.61                    1.23                1.23                      100.0                   0.0                         23.04                      39.92                        817.61
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv          FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HURST_GK_CAP | LONDON_OVERLAP     0.03 IID_PERMUTATION                    NaN      57                    317.61                    1.23                1.23                      100.0                   0.0                         23.02                      40.55                        817.61
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv           FIXED_003_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__BASELINE | LONDON_OVERLAP     0.03 IID_PERMUTATION                    NaN      71                    689.12                    1.84                1.84                      100.0                   0.0                         21.58                      40.75                       1189.12

=== 5-YEAR FULL-SAMPLE MONTE CARLO SURVIVAL LEADERBOARD (Start=$500; Trades >= 60; IID & Block-20) ===
                           Source Log                                                                       Strategy Group Lot Size                 Method  Block Length (trades)  Trades  Historical Net PnL (USD)  Historical Ann. Sharpe  P05 MC Ann. Sharpe  P(ending above start) (%)  Ruin Probability (%)  Median Trade-Close MaxDD (%)  P95 Trade-Close MaxDD (%)  Median Terminal Equity (USD)
M15_FULL_5Y_NEWS_POLICY_TRADE_LOG.csv                                  M15_VE_BASE_LONDON_OVERLAP_FLAT15M | LONDON_OVERLAP     0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     134                    132.14                    0.66                0.33                      99.88                   0.0                          6.48                       9.34                        628.19
M15_FULL_5Y_NEWS_POLICY_TRADE_LOG.csv                                  M15_VE_BASE_LONDON_OVERLAP_FLAT15M | LONDON_OVERLAP     0.01        IID_PERMUTATION                    NaN     134                    132.14                    0.66                0.66                     100.00                   0.0                          9.49                      15.08                        632.14
           M15_ABLATION_TRADE_LOG.csv                                                           M15_VE_BASE_LONDON_OVERLAP     0.01        IID_PERMUTATION                    NaN     151                     19.11                    0.16                0.16                     100.00                   0.0                         10.15                      15.40                        519.11
   M15_ECON_VOL_FULL_5Y_TRADE_LOG.csv              FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE | LONDON_OVERLAP     0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     296                    287.39                    0.94                0.18                      97.66                   0.0                          9.11                      16.37                        772.29
M15_FULL_5Y_NEWS_POLICY_TRADE_LOG.csv                                  M15_TP_BASE_LONDON_OVERLAP_FLAT15M | LONDON_OVERLAP     0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     296                    287.39                    0.94                0.17                      97.46                   0.0                          8.98                      16.46                        768.29
   M15_ECON_VOL_FULL_5Y_TRADE_LOG.csv          FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HURST_GK_CAP | LONDON_OVERLAP     0.01        IID_PERMUTATION                    NaN     270                    182.73                    0.78                0.78                     100.00                   0.0                         10.52                      16.62                        682.73
           M15_ABLATION_TRADE_LOG.csv                                                           M15_TP_BASE_LONDON_OVERLAP     0.01        IID_PERMUTATION                    NaN     271                     37.80                    0.28                0.28                     100.00                   0.0                         10.90                      16.68                        537.80
   M15_ECON_VOL_FULL_5Y_TRADE_LOG.csv    FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP | LONDON_OVERLAP     0.01        IID_PERMUTATION                    NaN     270                    182.73                    0.78                0.78                     100.00                   0.0                         10.47                      16.83                        682.73
   M15_ECON_VOL_FULL_5Y_TRADE_LOG.csv    FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP | LONDON_OVERLAP     0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     270                    182.73                    0.78                0.12                      97.38                   0.0                         10.59                      16.90                        673.29
   M15_ECON_VOL_FULL_5Y_TRADE_LOG.csv          FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HURST_GK_CAP | LONDON_OVERLAP     0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     270                    182.73                    0.78                0.11                      97.14                   0.0                         10.54                      17.06                        678.23
M15_FULL_5Y_NEWS_POLICY_TRADE_LOG.csv                                  M15_TP_BASE_LONDON_OVERLAP_FLAT15M | LONDON_OVERLAP     0.01        IID_PERMUTATION                    NaN     296                    287.39                    0.94                0.94                     100.00                   0.0                         10.32                      17.22                        787.39
   M15_ECON_VOL_FULL_5Y_TRADE_LOG.csv              FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE | LONDON_OVERLAP     0.01        IID_PERMUTATION                    NaN     296                    287.39                    0.94                0.94                     100.00                   0.0                         10.43                      17.27                        787.39
   M15_ECON_VOL_FULL_5Y_TRADE_LOG.csv FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP | LONDON_OVERLAP     0.01        IID_PERMUTATION                    NaN     290                    187.85                    0.76                0.76                     100.00                   0.0                         11.09                      17.71                        687.85
   M15_ECON_VOL_FULL_5Y_TRADE_LOG.csv       FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HURST_GK_CAP | LONDON_OVERLAP     0.01        IID_PERMUTATION                    NaN     290                    187.85                    0.76                0.76                     100.00                   0.0                         11.05                      17.82                        687.85
     M15_FULL_5Y_SIZING_TRADE_LOG.csv                     FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M | LONDON_OVERLAP     0.01        IID_PERMUTATION                    NaN     317                    295.08                    0.93                0.93                     100.00                   0.0                         10.89                      18.02                        795.08
   M15_ECON_VOL_FULL_5Y_TRADE_LOG.csv           FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__BASELINE | LONDON_OVERLAP     0.01        IID_PERMUTATION                    NaN     317                    295.08                    0.93                0.93                     100.00                   0.0                         10.92                      18.03                        795.08

=== 12-MONTH UNTOUCHED HOLDOUT MONTE CARLO AUDIT (CELL 3B TOP 20 GATED CHAMPIONS — IID & Block-20) ===
                        Source Log                                                                             Strategy Group  Lot Size                 Method  Block Length (trades)  Trades  Historical Net PnL (USD)  Historical Ann. Sharpe  P05 MC Ann. Sharpe  P(ending above start) (%)  Ruin Probability (%)  Median Trade-Close MaxDD (%)  P95 Trade-Close MaxDD (%)  Median Terminal Equity (USD)
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv                            FIXED_001_M15_TP_BASE_LONDON_OVERLAP__BASELINE | LONDON_OVERLAP      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0      76                    230.43                    1.78                0.66                      99.60                   0.0                          8.46                      12.55                        725.59
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv                         FIXED_001_M15_TP_BASE_LONDON_OVERLAP__HAR_RV_GATE | LONDON_OVERLAP      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0      75                    170.93                    1.47                0.55                      99.46                   0.0                          8.53                      12.68                        669.36
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv              DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE | LONDON_OVERLAP 0.01-0.02 MOVING_BLOCK_BOOTSTRAP                   20.0      67                    224.34                    1.84                0.48                      98.60                   0.0                          8.63                      13.00                        717.48
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv           DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HAR_RV_GATE | LONDON_OVERLAP      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0      66                    158.88                    1.47                0.30                      97.94                   0.0                          8.76                      13.01                        657.34
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv                    FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE | LONDON_OVERLAP      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0      67                    218.38                    1.79                0.41                      98.14                   0.0                          8.63                      13.23                        714.83
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv                 FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HAR_RV_GATE | LONDON_OVERLAP      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0      66                    158.88                    1.47                0.28                      98.00                   0.0                          8.72                      13.44                        654.36
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv                   DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP__HAR_RV_GATE | LONDON_OVERLAP 0.01-0.02 MOVING_BLOCK_BOOTSTRAP                   20.0      75                    177.85                    1.50                0.58                      99.10                   0.0                          8.75                      13.64                        676.50
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv           DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__BASELINE | LONDON_OVERLAP 0.01-0.02 MOVING_BLOCK_BOOTSTRAP                   20.0      71                    235.65                    1.88                0.55                      98.74                   0.0                          8.86                      13.65                        727.06
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv                  DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP__HMM_ORTHO_GK | LONDON_OVERLAP      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0      55                     82.14                    0.89               -0.01                      94.74                   0.0                          8.56                      13.68                        580.91
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv              DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE | LONDON_OVERLAP 0.01-0.02 MOVING_BLOCK_BOOTSTRAP                   20.0      67                    226.28                    1.80                0.47                      98.78                   0.0                          8.69                      13.72                        722.86
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv                 FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__BASELINE | LONDON_OVERLAP      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0      71                    229.69                    1.84                0.48                      98.46                   0.0                          8.97                      13.74                        723.39
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv                        FIXED_001_M15_TP_BASE_LONDON_OVERLAP__HMM_ORTHO_GK | LONDON_OVERLAP      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0      55                     82.14                    0.89               -0.02                      94.70                   0.0                          8.52                      13.79                        580.32
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv        DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HAR_RV_GATE | LONDON_OVERLAP      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0      70                    170.19                    1.53                0.32                      98.06                   0.0                          9.22                      13.93                        667.32
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv           DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HAR_RV_GATE | LONDON_OVERLAP 0.01-0.02 MOVING_BLOCK_BOOTSTRAP                   20.0      66                    165.80                    1.50                0.34                      98.42                   0.0                          8.97                      14.01                        664.17
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv              FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HAR_RV_GATE | LONDON_OVERLAP      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0      70                    170.19                    1.53                0.35                      98.04                   0.0                          9.22                      14.09                        666.25
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv                      DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP__BASELINE | LONDON_OVERLAP 0.01-0.02 MOVING_BLOCK_BOOTSTRAP                   20.0      76                    231.35                    1.73                0.48                      98.66                   0.0                          8.84                      14.58                        722.25
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv        DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__HAR_RV_GATE | LONDON_OVERLAP 0.01-0.02 MOVING_BLOCK_BOOTSTRAP                   20.0      70                    177.11                    1.55                0.40                      98.10                   0.0                          9.30                      14.89                        675.01
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv              DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE | LONDON_OVERLAP 0.01-0.02        IID_PERMUTATION                    NaN      67                    224.34                    1.84                1.84                     100.00                   0.0                          9.16                      15.04                        724.34
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__GARCH_H1_HURST_CAP | LONDON_OVERLAP 0.01-0.02 MOVING_BLOCK_BOOTSTRAP                   20.0      61                    123.13                    1.35                0.25                      98.38                   0.0                         10.38                      15.13                        621.31
M15_ECON_VOL_HOLDOUT_TRADE_LOG.csv          DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HURST_GK_CAP | LONDON_OVERLAP 0.01-0.02 MOVING_BLOCK_BOOTSTRAP                   20.0      57                    111.82                    1.29                0.21                      97.88                   0.0                         10.40                      15.17                        608.32


[Plot Figure Rendered]

[CELL 4 DYNAMIC DISCOVERY] Auto-selected 18 strategies (incl. 0.02/0.03 lots & Remedy winners) for 1,000-Curve Randomness Benchmark.

=== PART B: RANDOMNESS BENCHMARK CURVES AUDIT (1,000 RANDOM CURVES | INDUSTRY STANDARD: BEAT >= 95%) ===
                                                                          Strategy  Lot Size  Trades  Actual Net PnL ($)  Ann. Sharpe  Random P95 Equity ($)  Actual Terminal ($)  Beat Random w/Costs (%)  Beat Strict 0-Cost (%) Verdict (95% Std)
          12M_C3B_HF__DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE 0.01-0.02      67              224.34         1.84                 686.62               724.34                     97.6                    96.4      PASS (>=95%)
                12M_C3B_HF__FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE      0.01      67              218.38         1.79                 683.67               718.38                     97.2                    95.6      PASS (>=95%)
             12M_C3B_HF__FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__BASELINE      0.01      71              229.69         1.84                 679.52               729.69                     98.5                    97.4      PASS (>=95%)
       12M_C3B_HF__DYN_1.5PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FP_NEWS10M__BASELINE 0.01-0.02      71              235.65         1.88                 689.74               735.65                     97.5                    96.5      PASS (>=95%)
12M_C3B_OV__DYN_2.0PCT_DD15_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP 0.01-0.02      57              111.82         1.29                 614.64               611.82                     94.4                    90.4       FAIL (<95%)
      12M_C3B_OV__FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP      0.01      57              105.86         1.23                 631.50               605.86                     91.7                    87.9       FAIL (<95%)
        12M_C3B_HYB__DYN_2.0PCT_DD15_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__BASELINE      0.01     108              511.58         2.59                 814.58              1011.58                     99.5                    99.3      PASS (>=95%)
          12M_C3B_HYB__FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__HMM_ORTHO_GK      0.01      76              302.57         2.00                 733.38               802.57                     98.3                    97.4      PASS (>=95%)
              12M_C3B_HYB__FIXED_001_M15_DUAL_HYBRID_SL2_0_TP1_5_OVERLAP__BASELINE      0.01     108              511.58         2.59                 775.76              1011.58                    100.0                    99.9      PASS (>=95%)
                             12M_C2_TOP__M15_TP_BASE_LONDON_OVERLAP_NEWS_BLOCK_30M      0.01      67              247.73         2.00                 682.13               747.73                     98.7                    98.0      PASS (>=95%)
                                    12M_C2_TOP__M15_VE_BASE_LONDON_OVERLAP_FLAT15M      0.01      25               47.30         0.70                 613.31               547.30                     76.4                    73.4       FAIL (<95%)
                                    12M_C2_TOP__M15_TP_BASE_LONDON_OVERLAP_FLAT15M      0.01      67              218.38         1.79                 687.81               718.38                     97.3                    95.7      PASS (>=95%)
                                                 5Y_HF__M15_VE_BASE_LONDON_OVERLAP      0.01     151               19.11         0.16                 545.80               519.11                     88.0                    63.4       FAIL (<95%)
                 5Y_HF__FIXED_001_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HURST_GK_CAP      0.01     270              182.73         0.78                 604.51               682.73                     99.1                    94.7      PASS (>=95%)
                                                 5Y_HF__M15_TP_BASE_LONDON_OVERLAP      0.01     271               37.80         0.28                 528.95               537.80                     96.3                    71.3      PASS (>=95%)
          5Y_LOT__FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__GARCH_H1_HURST_CAP      0.02     270              365.44         0.78                 684.28               865.44                     99.2                    95.8      PASS (>=95%)
                5Y_LOT__FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__HURST_GK_CAP      0.02     270              365.44         0.78                 700.22               865.44                     99.2                    95.0      PASS (>=95%)
                    5Y_LOT__FIXED_002_M15_TP_BASE_LONDON_OVERLAP_FLAT15M__BASELINE      0.02     296              574.76         0.94                 801.15              1074.76                     99.9                    97.9      PASS (>=95%)
[RANDOMNESS AUDIT] Saved to reports\M15_MONTE_CARLO_RANDOMNESS_BENCHMARK.csv


[Plot Figure Rendered]
```
