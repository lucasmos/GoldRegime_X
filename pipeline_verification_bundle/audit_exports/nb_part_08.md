# Strategy_Tester2.ipynb — Audit Export (Part 8/10)

## Cell 8 [Code | exec=6]

```python
# ============================================================================
# CELL 4: ECONOMETRIC MONTE CARLO TRADE-SEQUENCE RESHUFFLING AUDIT (v32)
#         + DEDICATED 0.01 / 0.02 / 0.03 LOT-SIZE SCALING AUDIT
#         + 1,000-CURVE RANDOMNESS BENCHMARK (INCLUDES 0.02/0.03 & REMEDY CHAMPIONS)
# ============================================================================
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MC_INITIAL_EQUITY_USD = float(globals().get("INITIAL_ACCOUNT_BALANCE_USD", 500.0))
MC_LOT_SIZE = float(globals().get("FIXED_LOT_SIZE", 0.01))
MC_N_SIMULATIONS = 5000
MC_SEED = 42
MC_BLOCK_LENGTHS = (5, 10, 20)
MC_REPORT_DIR = Path(globals().get("REPORT_DIR", Path.cwd() / "reports"))

_all_discovered_logs = sorted(p.name for p in MC_REPORT_DIR.glob("*TRADE_LOG*.csv"))
MC_OOS_LOGS = tuple(fn for fn in _all_discovered_logs if any(k in fn.upper() for k in ("HOLDOUT", "WALK_FORWARD")))
MC_FULL_5Y_LOGS = tuple(fn for fn in _all_discovered_logs if fn not in MC_OOS_LOGS)
MC_LOGS = MC_FULL_5Y_LOGS + MC_OOS_LOGS
print(f"[CELL 4 DYNAMIC DISCOVERY] Found {len(MC_LOGS)} trade logs ({len(MC_FULL_5Y_LOGS)} Full-5Y, {len(MC_OOS_LOGS)} OOS/Holdout) in {MC_REPORT_DIR}")
MC_MAX_GROUPS = None
MC_MIN_TRADES = 20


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
    _mc_out = MC_REPORT_DIR / "M5_MONTE_CARLO_RESHUFFLING_AUDIT.csv"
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
    _lot_5y = _mc[(_mc["Source Log"] == "M5_DYNAMIC_RISK_TRADE_LOG.csv") & (_mc["Lot Size"].isin(["0.01", "0.02", "0.03"])) & (_mc["Method"] == "IID_PERMUTATION")].sort_values(["Strategy Group", "Lot Size"])
    if not _lot_5y.empty:
        print("\n=== FIXED-LOT SCALING (0.01 vs 0.02 vs 0.03) — 5-YEAR FULL-SAMPLE MONTE CARLO AUDIT (IID) ===")
        print(_lot_5y[_cols_mc].to_string(index=False))

    _lot_12m = _mc[(_mc["Source Log"] == "M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv") & (_mc["Lot Size"].isin(["0.01", "0.02", "0.03"])) & (_mc["Method"] == "IID_PERMUTATION")].sort_values(["Strategy Group", "Lot Size"])
    if not _lot_12m.empty:
        print("\n=== FIXED-LOT SCALING (0.01 vs 0.02 vs 0.03) — 12M HOLDOUT MONTE CARLO AUDIT (CELL 2, IID) ===")
        print(_lot_12m[_cols_mc].to_string(index=False))

    _lot_c3b = _mc[(_mc["Source Log"] == "M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv") & (_mc["Lot Size"].isin(["0.02", "0.03"])) & (_mc["Historical Net PnL (USD)"] > 0) & (_mc["Method"] == "IID_PERMUTATION")]
    if not _lot_c3b.empty:
        print("\n=== FIXED-LOT 0.02 & 0.03 — 12M HOLDOUT MONTE CARLO AUDIT (CELL 3B TOP 20 GATED, IID) ===")
        print(_lot_c3b[_cols_mc].head(20).to_string(index=False))

    # 2. Standard 5-Year & 12M Holdout Leaderboards
    _full5y = _mc[(_mc["Source Log"].isin(MC_FULL_5Y_LOGS)) & (_mc["Historical Net PnL (USD)"] > 0) & (_mc["Trades"] >= 200) & _m_mask].copy()
    _top = _full5y.drop_duplicates(["Source Log", "Strategy Group", "Method"]).head(16).copy()
    print(f"\n=== 5-YEAR FULL-SAMPLE MONTE CARLO SURVIVAL LEADERBOARD (Start=${MC_INITIAL_EQUITY_USD:.0f}; Trades >= 200; IID & Block-20) ===")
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
        (_c3b_pool[_c3b_pool["Trades"] >= 200].head(4),                                                                      "12M_C3B_HF"),
        (_c3b_pool[_c3b_pool["Trades"] < 200].head(2),                                                                       "12M_C3B_OV"),
        (_c3b_pool[_c3b_pool["Lot Size"].isin(["0.02", "0.03"])].head(4),                                                    "12M_C3B_LOT"),
        (_c3b_pool[_c3b_pool["Raw_Label"].str.contains("H1_TREND", regex=False) & (~_c3b_pool["Raw_Label"].str.contains("_ORB_", regex=False))].head(2), "12M_C3B_REM_H1"),
        (_c3b_pool[_c3b_pool["Raw_Label"].str.contains("_ORB_H1_TREND", regex=False)].head(2),                               "12M_C3B_REM_ORB"),
        (_c3b_pool[_c3b_pool["Raw_Label"].str.contains("ADAP_TP2.5", regex=False)].head(2),                                  "12M_C3B_REM_ADAP"),
        (_c2_pool[_c2_pool["Lot Size"].isin(["0.02", "0.03"])].head(4),                                                      "12M_C2_LOT"),
        (_5y_pool[_5y_pool["Trades"] >= 600].head(3),                                                                        "5Y_HF"),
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
    _rand_out_path = MC_REPORT_DIR / "M5_MONTE_CARLO_RANDOMNESS_BENCHMARK.csv"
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

### Cell 8 Output

```text
[CELL 4 DYNAMIC DISCOVERY] Found 15 trade logs (9 Full-5Y, 6 OOS/Holdout) in c:\GoldRegime_X\pipeline_verification_bundle\reports
[MONTE CARLO] Wrote 3,960 results to c:\GoldRegime_X\pipeline_verification_bundle\reports\M5_MONTE_CARLO_RESHUFFLING_AUDIT.csv; 990 groups, 5000 simulations per method.

=== FIXED-LOT SCALING (0.01 vs 0.02 vs 0.03) — 5-YEAR FULL-SAMPLE MONTE CARLO AUDIT (IID) ===
                   Source Log                                     Strategy Group Lot Size          Method  Block Length (trades)  Trades  Historical Net PnL (USD)  Historical Ann. Sharpe  P05 MC Ann. Sharpe  P(ending above start) (%)  Ruin Probability (%)  Median Trade-Close MaxDD (%)  P95 Trade-Close MaxDD (%)  Median Terminal Equity (USD)
M5_DYNAMIC_RISK_TRADE_LOG.csv             DYN_FIXED_001_DUAL_HYBRID_40_25_TSL150     0.01 IID_PERMUTATION                    NaN     791                    884.20                    1.26                1.26                     100.00                  0.00                         17.94                      32.32                       1384.20
M5_DYNAMIC_RISK_TRADE_LOG.csv DYN_FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150     0.01 IID_PERMUTATION                    NaN     778                    905.25                    1.21                1.21                     100.00                  0.00                         19.58                      35.41                       1405.25
M5_DYNAMIC_RISK_TRADE_LOG.csv          DYN_FIXED_001_DUAL_HYBRID_H1_TREND_TSL150     0.01 IID_PERMUTATION                    NaN     482                    816.74                    1.45                1.45                     100.00                  0.00                         13.12                      23.76                       1316.74
M5_DYNAMIC_RISK_TRADE_LOG.csv      DYN_FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150     0.01 IID_PERMUTATION                    NaN     830                    746.74                    1.05                1.05                     100.00                  0.00                         21.09                      38.30                       1246.74
M5_DYNAMIC_RISK_TRADE_LOG.csv                   DYN_FIXED_001_SL2.0_TP2.5_LDN_NY     0.01 IID_PERMUTATION                    NaN     794                    759.32                    1.18                1.18                     100.00                  0.00                         18.47                      33.53                       1259.32
M5_DYNAMIC_RISK_TRADE_LOG.csv                  DYN_FIXED_001_SL2.0_TP4.0_OVERLAP     0.01 IID_PERMUTATION                    NaN     660                    698.96                    1.07                1.07                     100.00                  0.00                         18.58                      33.62                       1198.96
M5_DYNAMIC_RISK_TRADE_LOG.csv             DYN_FIXED_002_DUAL_HYBRID_40_25_TSL150     0.02 IID_PERMUTATION                    NaN     791                   1768.39                    1.26                1.26                      99.88                  0.12                         28.43                      56.84                       2268.39
M5_DYNAMIC_RISK_TRADE_LOG.csv DYN_FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150     0.02 IID_PERMUTATION                    NaN     778                   1810.50                    1.21                1.21                      99.64                  0.36                         30.30                      63.49                       2310.50
M5_DYNAMIC_RISK_TRADE_LOG.csv          DYN_FIXED_002_DUAL_HYBRID_H1_TREND_TSL150     0.02 IID_PERMUTATION                    NaN     482                   1633.49                    1.45                1.45                      99.98                  0.02                         20.95                      40.81                       2133.49
M5_DYNAMIC_RISK_TRADE_LOG.csv      DYN_FIXED_002_DUAL_HYBRID_ORB_H1_TREND_TSL150     0.02 IID_PERMUTATION                    NaN     830                   1493.47                    1.05                1.05                      99.52                  0.48                         33.30                      67.53                       1993.47
M5_DYNAMIC_RISK_TRADE_LOG.csv                   DYN_FIXED_002_SL2.0_TP2.5_LDN_NY     0.02 IID_PERMUTATION                    NaN     794                   1518.63                    1.18                1.18                      99.88                  0.12                         29.56                      59.73                       2018.63
M5_DYNAMIC_RISK_TRADE_LOG.csv                  DYN_FIXED_002_SL2.0_TP4.0_OVERLAP     0.02 IID_PERMUTATION                    NaN     660                   1397.92                    1.07                1.07                      99.84                  0.16                         29.52                      59.00                       1897.92
M5_DYNAMIC_RISK_TRADE_LOG.csv             DYN_FIXED_003_DUAL_HYBRID_40_25_TSL150     0.03 IID_PERMUTATION                    NaN     791                   2652.59                    1.26                1.26                      98.34                  1.66                         36.10                      79.79                       3152.59
M5_DYNAMIC_RISK_TRADE_LOG.csv DYN_FIXED_003_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150     0.03 IID_PERMUTATION                    NaN     778                   2715.76                    1.21                1.21                      97.22                  2.78                         39.50                      89.42                       3215.76
M5_DYNAMIC_RISK_TRADE_LOG.csv          DYN_FIXED_003_DUAL_HYBRID_H1_TREND_TSL150     0.03 IID_PERMUTATION                    NaN     482                   2450.23                    1.45                1.45                      99.84                  0.16                         27.18                      57.63                       2950.23
M5_DYNAMIC_RISK_TRADE_LOG.csv      DYN_FIXED_003_DUAL_HYBRID_ORB_H1_TREND_TSL150     0.03 IID_PERMUTATION                    NaN     830                   2240.21                    1.05                1.05                      96.48                  3.52                         43.21                      93.99                       2740.21
M5_DYNAMIC_RISK_TRADE_LOG.csv                   DYN_FIXED_003_SL2.0_TP2.5_LDN_NY     0.03 IID_PERMUTATION                    NaN     794                   2277.95                    1.18                1.18                      98.32                  1.68                         37.60                      80.42                       2777.95
M5_DYNAMIC_RISK_TRADE_LOG.csv                  DYN_FIXED_003_SL2.0_TP4.0_OVERLAP     0.03 IID_PERMUTATION                    NaN     660                   2096.88                    1.07                1.07                      98.08                  1.92                         37.72                      81.91                       2596.88

=== FIXED-LOT SCALING (0.01 vs 0.02 vs 0.03) — 12M HOLDOUT MONTE CARLO AUDIT (CELL 2, IID) ===
                                     Source Log                                                                               Strategy Group Lot Size          Method  Block Length (trades)  Trades  Historical Net PnL (USD)  Historical Ann. Sharpe  P05 MC Ann. Sharpe  P(ending above start) (%)  Ruin Probability (%)  Median Trade-Close MaxDD (%)  P95 Trade-Close MaxDD (%)  Median Terminal Equity (USD)
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv HOLDOUT_12M_DYN_2.0PCT_DD15_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M | DUAL_SESSION_HYBRID     0.01 IID_PERMUTATION                    NaN     275                    224.25                    0.85                0.85                     100.00                  0.00                         28.97                      48.65                        724.25
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                         HOLDOUT_12M_FIXED_001_DUAL_HYBRID_40_25_TSL150 | DUAL_SESSION_HYBRID     0.01 IID_PERMUTATION                    NaN     261                    693.97                    2.58                2.58                     100.00                  0.00                         16.25                      29.07                       1193.97
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv              HOLDOUT_12M_FIXED_001_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M | DUAL_SESSION_HYBRID     0.01 IID_PERMUTATION                    NaN     243                    486.21                    1.93                1.93                     100.00                  0.00                         18.88                      32.84                        986.21
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv             HOLDOUT_12M_FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150 | DUAL_SESSION_HYBRID     0.01 IID_PERMUTATION                    NaN     255                    713.81                    2.50                2.50                     100.00                  0.00                         17.34                      30.93                       1213.81
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv  HOLDOUT_12M_FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M | DUAL_SESSION_HYBRID     0.01 IID_PERMUTATION                    NaN     238                    454.59                    1.70                1.70                     100.00                  0.00                         20.86                      37.07                        954.59
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                      HOLDOUT_12M_FIXED_001_DUAL_HYBRID_H1_TREND_TSL150 | DUAL_SESSION_HYBRID     0.01 IID_PERMUTATION                    NaN     164                    530.87                    2.44                2.44                     100.00                  0.00                         13.50                      23.34                       1030.87
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv           HOLDOUT_12M_FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M | DUAL_SESSION_HYBRID     0.01 IID_PERMUTATION                    NaN     153                    350.88                    1.72                1.72                     100.00                  0.00                         16.24                      27.08                        850.88
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                  HOLDOUT_12M_FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150 | DUAL_SESSION_HYBRID     0.01 IID_PERMUTATION                    NaN     295                    476.92                    1.75                1.75                     100.00                  0.00                         21.61                      37.56                        976.92
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv       HOLDOUT_12M_FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M | DUAL_SESSION_HYBRID     0.01 IID_PERMUTATION                    NaN     275                    224.25                    0.85                0.85                     100.00                  0.00                         29.29                      48.73                        724.25
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                                         HOLDOUT_12M_FIXED_001_SL2.0_TP2.5_LDN_NY | LONDON_NY     0.01 IID_PERMUTATION                    NaN     261                    543.32                    2.24                2.24                     100.00                  0.00                         17.55                      31.14                       1043.32
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                                 HOLDOUT_12M_FIXED_001_SL2.0_TP2.5_LDN_NY_NEWS60M | LONDON_NY     0.01 IID_PERMUTATION                    NaN     221                    404.10                    1.75                1.75                     100.00                  0.00                         19.21                      32.97                        904.10
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                                  HOLDOUT_12M_FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150 | LONDON_NY     0.01 IID_PERMUTATION                    NaN     261                    565.69                    2.33                2.33                     100.00                  0.00                         17.18                      30.14                       1065.69
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                          HOLDOUT_12M_FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150_FLAT15M | LONDON_NY     0.01 IID_PERMUTATION                    NaN     220                    346.93                    1.57                1.57                     100.00                  0.00                         19.85                      34.09                        846.93
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                              HOLDOUT_12M_FIXED_001_SL2.0_TP4.0_OVERLAP | LONDON_PLUS_OVERLAP     0.01 IID_PERMUTATION                    NaN     195                    496.50                    2.04                2.04                     100.00                  0.00                         17.24                      30.46                        996.50
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                       HOLDOUT_12M_FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150 | LONDON_PLUS_OVERLAP     0.01 IID_PERMUTATION                    NaN     197                    553.63                    2.25                2.25                     100.00                  0.00                         16.35                      28.52                       1053.63
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv               HOLDOUT_12M_FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_FLAT15M | LONDON_PLUS_OVERLAP     0.01 IID_PERMUTATION                    NaN     162                    315.33                    1.42                1.42                     100.00                  0.00                         19.38                      32.34                        815.33
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv               HOLDOUT_12M_FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_NEWS60M | LONDON_PLUS_OVERLAP     0.01 IID_PERMUTATION                    NaN     163                    379.59                    1.65                1.65                     100.00                  0.00                         18.40                      31.80                        879.59
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                         HOLDOUT_12M_FIXED_002_DUAL_HYBRID_40_25_TSL150 | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     261                   1387.94                    2.58                2.58                      99.96                  0.04                         25.49                      52.18                       1887.94
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv              HOLDOUT_12M_FIXED_002_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     243                    972.41                    1.93                1.93                      99.86                  0.14                         29.71                      59.65                       1472.41
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv             HOLDOUT_12M_FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150 | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     255                   1427.63                    2.50                2.50                      99.80                  0.20                         27.69                      56.41                       1927.63
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                      HOLDOUT_12M_FIXED_002_DUAL_HYBRID_H1_TREND_TSL150 | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     164                   1061.73                    2.44                2.44                     100.00                  0.00                         21.93                      42.64                       1561.73
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                  HOLDOUT_12M_FIXED_002_DUAL_HYBRID_ORB_H1_TREND_TSL150 | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     295                    953.83                    1.75                1.75                      99.58                  0.42                         34.26                      67.91                       1453.83
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                                  HOLDOUT_12M_FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150 | LONDON_NY     0.02 IID_PERMUTATION                    NaN     261                   1131.37                    2.33                2.33                      99.98                  0.02                         26.95                      52.70                       1631.37
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                       HOLDOUT_12M_FIXED_002_SL2.0_TP4.0_OVERLAP_TSL150 | LONDON_PLUS_OVERLAP     0.02 IID_PERMUTATION                    NaN     197                   1107.27                    2.25                2.25                      99.92                  0.08                         25.70                      50.74                       1607.27
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                         HOLDOUT_12M_FIXED_003_DUAL_HYBRID_40_25_TSL150 | DUAL_SESSION_HYBRID     0.03 IID_PERMUTATION                    NaN     261                   2081.90                    2.58                2.58                      99.18                  0.82                         33.23                      72.38                       2581.90
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv              HOLDOUT_12M_FIXED_003_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M | DUAL_SESSION_HYBRID     0.03 IID_PERMUTATION                    NaN     243                   1458.62                    1.93                1.93                      97.88                  2.12                         38.71                      82.89                       1958.62
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv             HOLDOUT_12M_FIXED_003_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150 | DUAL_SESSION_HYBRID     0.03 IID_PERMUTATION                    NaN      25                   -500.00                   -3.56               -3.56                       0.00                100.00                        100.00                     100.00                          0.00
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                      HOLDOUT_12M_FIXED_003_DUAL_HYBRID_H1_TREND_TSL150 | DUAL_SESSION_HYBRID     0.03 IID_PERMUTATION                    NaN     164                   1592.60                    2.44                2.44                      99.92                  0.08                         28.22                      59.22                       2092.60
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                  HOLDOUT_12M_FIXED_003_DUAL_HYBRID_ORB_H1_TREND_TSL150 | DUAL_SESSION_HYBRID     0.03 IID_PERMUTATION                    NaN     295                   1430.75                    1.75                1.75                      96.42                  3.58                         43.67                      93.42                       1930.75
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                                  HOLDOUT_12M_FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150 | LONDON_NY     0.03 IID_PERMUTATION                    NaN     261                   1697.06                    2.33                2.33                      98.70                  1.30                         35.41                      76.70                       2197.06
M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv                       HOLDOUT_12M_FIXED_003_SL2.0_TP4.0_OVERLAP_TSL150 | LONDON_PLUS_OVERLAP     0.03 IID_PERMUTATION                    NaN     197                   1660.90                    2.25                2.25                      98.96                  1.04                         33.50                      73.48                       2160.90

=== FIXED-LOT 0.02 & 0.03 — 12M HOLDOUT MONTE CARLO AUDIT (CELL 3B TOP 20 GATED, IID) ===
                       Source Log                                                                           Strategy Group Lot Size          Method  Block Length (trades)  Trades  Historical Net PnL (USD)  Historical Ann. Sharpe  P05 MC Ann. Sharpe  P(ending above start) (%)  Ruin Probability (%)  Median Trade-Close MaxDD (%)  P95 Trade-Close MaxDD (%)  Median Terminal Equity (USD)
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv          FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_HURST_CAP | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     148                   1151.25                    2.90                2.90                      100.0                   0.0                         17.14                      32.73                       1651.25
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__HURST_GK_CAP | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     150                   1094.44                    2.72                2.72                      100.0                   0.0                         18.47                      36.14                       1594.44
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv          FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_BROADCAST | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     158                   1089.48                    2.69                2.69                      100.0                   0.0                         18.72                      36.66                       1589.48
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__HMM_ORTHO_GK | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     140                    969.16                    2.44                2.44                      100.0                   0.0                         19.89                      39.18                       1469.16
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__ATR_CAP_ONLY | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     160                   1032.67                    2.51                2.51                      100.0                   0.0                         20.21                      39.57                       1532.67
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv             FIXED_002_DUAL_HYBRID_40_25_TSL150__GARCH_H1_HURST_CAP | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     242                   1505.82                    3.10                3.10                      100.0                   0.0                         20.13                      40.18                       2005.82
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                      FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150__GARCH_H1_HURST_CAP | LONDON_NY     0.02 IID_PERMUTATION                    NaN     242                   1214.75                    2.88                2.88                      100.0                   0.0                         21.10                      40.62                       1714.75
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150__GARCH_H1_HURST_CAP | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     235                   1635.56                    3.18                3.18                      100.0                   0.0                         20.24                      41.03                       2135.56
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv             FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__GARCH_M5_DESEAS | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     152                    804.41                    2.10                2.10                      100.0                   0.0                         22.24                      41.26                       1304.41
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                 FIXED_002_SL2.0_TP4.0_OVERLAP_TSL150__HMM_ORTHO_GK | LONDON_PLUS_OVERLAP     0.02 IID_PERMUTATION                    NaN     157                   1077.75                    2.43                2.43                      100.0                   0.0                         21.61                      42.33                       1577.75
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                 FIXED_002_SL2.0_TP4.0_OVERLAP_TSL150__HURST_GK_CAP | LONDON_PLUS_OVERLAP     0.02 IID_PERMUTATION                    NaN     185                   1128.32                    2.47                2.47                      100.0                   0.0                         22.21                      42.95                       1628.32
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv           FIXED_002_SL2.0_TP4.0_OVERLAP_TSL150__GARCH_H1_HURST_CAP | LONDON_PLUS_OVERLAP     0.02 IID_PERMUTATION                    NaN     185                   1128.32                    2.47                2.47                      100.0                   0.0                         22.26                      43.10                       1628.32
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                    FIXED_002_DUAL_HYBRID_40_25_TSL150__HAR_RV_GATE | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     253                   1411.38                    2.85                2.85                      100.0                   0.0                         21.87                      43.17                       1911.38
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv  FIXED_002_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M__GARCH_H1_HURST_CAP | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     226                   1176.88                    2.55                2.55                      100.0                   0.0                         22.10                      43.21                       1676.88
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                   FIXED_002_DUAL_HYBRID_40_25_TSL150__HURST_GK_CAP | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     245                   1437.82                    2.87                2.87                      100.0                   0.0                         22.16                      43.38                       1937.82
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                  FIXED_002_SL2.0_TP4.0_OVERLAP_TSL150__HAR_RV_GATE | LONDON_PLUS_OVERLAP     0.02 IID_PERMUTATION                    NaN     192                   1152.67                    2.51                2.51                      100.0                   0.0                         22.19                      43.40                       1652.67
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv       FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150__HURST_GK_CAP | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     238                   1597.47                    3.02                3.02                      100.0                   0.0                         22.15                      44.26                       2097.47
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                             FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150__HAR_RV_GATE | LONDON_NY     0.02 IID_PERMUTATION                    NaN     253                   1130.27                    2.61                2.61                      100.0                   0.0                         23.24                      45.27                       1630.27
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                            FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150__HURST_GK_CAP | LONDON_NY     0.02 IID_PERMUTATION                    NaN     245                   1146.76                    2.60                2.60                      100.0                   0.0                         23.87                      45.82                       1646.76
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv        FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150__HAR_RV_GATE | DUAL_SESSION_HYBRID     0.02 IID_PERMUTATION                    NaN     247                   1517.59                    2.88                2.88                      100.0                   0.0                         23.03                      45.99                       2017.59

=== 5-YEAR FULL-SAMPLE MONTE CARLO SURVIVAL LEADERBOARD (Start=$500; Trades >= 200; IID & Block-20) ===
                                Source Log                                                                             Strategy Group  Lot Size                 Method  Block Length (trades)  Trades  Historical Net PnL (USD)  Historical Ann. Sharpe  P05 MC Ann. Sharpe  P(ending above start) (%)  Ruin Probability (%)  Median Trade-Close MaxDD (%)  P95 Trade-Close MaxDD (%)  Median Terminal Equity (USD)
         M5_ECON_VOL_FULL_5Y_TRADE_LOG.csv            FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_HURST_CAP | DUAL_SESSION_HYBRID      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     454                    885.97                    1.69                1.12                     100.00                   0.0                          9.64                      17.44                       1379.96
         M5_ECON_VOL_FULL_5Y_TRADE_LOG.csv                  FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__HURST_GK_CAP | DUAL_SESSION_HYBRID      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     442                    828.77                    1.58                1.06                     100.00                   0.0                         10.15                      17.62                       1321.65
M5_2022_2024_REMEDY_ABLATION_TRADE_LOG.csv                                                  REMEDY_ABL_2C_M5_NO_12H_16H_PLUS_H1_TREND      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     404                    743.14                    1.44                0.86                     100.00                   0.0                          9.89                      18.43                       1226.29
         M5_ECON_VOL_FULL_5Y_TRADE_LOG.csv            FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_HURST_CAP | DUAL_SESSION_HYBRID      0.01        IID_PERMUTATION                    NaN     454                    885.97                    1.69                1.69                     100.00                   0.0                         10.55                      18.52                       1385.97
         M5_ECON_VOL_FULL_5Y_TRADE_LOG.csv       FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__HURST_GK_CAP | DUAL_SESSION_HYBRID      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     391                    628.61                    1.28                0.77                      99.98                   0.0                         10.95                      19.86                       1119.21
         M5_ECON_VOL_FULL_5Y_TRADE_LOG.csv                  FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__HURST_GK_CAP | DUAL_SESSION_HYBRID      0.01        IID_PERMUTATION                    NaN     442                    828.77                    1.58                1.58                     100.00                   0.0                         11.38                      20.25                       1328.77
         M5_ECON_VOL_FULL_5Y_TRADE_LOG.csv FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__GARCH_H1_HURST_CAP | DUAL_SESSION_HYBRID      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     401                    678.36                    1.38                0.86                     100.00                   0.0                         10.73                      20.25                       1171.43
M5_2022_2024_REMEDY_ABLATION_TRADE_LOG.csv                                                       REMEDY_ABL_1_M5_PLUS_H1_TREND_FILTER      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     482                    816.74                    1.45                0.89                      99.96                   0.0                         11.47                      20.51                       1310.01
         M5_ECON_VOL_FULL_5Y_TRADE_LOG.csv FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__GARCH_H1_HURST_CAP | DUAL_SESSION_HYBRID      0.01        IID_PERMUTATION                    NaN     401                    678.36                    1.38                1.38                     100.00                   0.0                         11.72                      20.62                       1178.36
             M5_DYNAMIC_RISK_TRADE_LOG.csv                                                  DYN_FIXED_001_DUAL_HYBRID_H1_TREND_TSL150      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     482                    816.74                    1.45                0.90                      99.98                   0.0                         11.63                      20.71                       1301.52
         M5_ECON_VOL_FULL_5Y_TRADE_LOG.csv                      FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__BASELINE | DUAL_SESSION_HYBRID      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     482                    816.74                    1.45                0.91                     100.00                   0.0                         11.56                      20.77                       1306.76
         M5_ECON_VOL_FULL_5Y_TRADE_LOG.csv DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__HURST_GK_CAP | DUAL_SESSION_HYBRID 0.01-0.02 MOVING_BLOCK_BOOTSTRAP                   20.0     391                    656.28                    1.21                0.70                      99.98                   0.0                         12.03                      21.29                       1157.22
M5_2022_2024_REMEDY_ABLATION_TRADE_LOG.csv                                                  REMEDY_ABL_2C_M5_NO_12H_16H_PLUS_H1_TREND      0.01        IID_PERMUTATION                    NaN     404                    743.14                    1.44                1.44                     100.00                   0.0                         12.26                      21.64                       1243.14
         M5_ECON_VOL_FULL_5Y_TRADE_LOG.csv       FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__HURST_GK_CAP | DUAL_SESSION_HYBRID      0.01        IID_PERMUTATION                    NaN     391                    628.61                    1.28                1.28                     100.00                   0.0                         12.66                      22.14                       1128.61
M5_2022_2024_REMEDY_ABLATION_TRADE_LOG.csv                                                       REMEDY_ABL_1_M5_PLUS_H1_TREND_FILTER      0.01        IID_PERMUTATION                    NaN     482                    816.74                    1.45                1.45                     100.00                   0.0                         13.04                      23.04                       1316.74
         M5_ECON_VOL_FULL_5Y_TRADE_LOG.csv                      FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__BASELINE | DUAL_SESSION_HYBRID      0.01        IID_PERMUTATION                    NaN     482                    816.74                    1.45                1.45                     100.00                   0.0                         13.05                      23.05                       1316.74

=== 12-MONTH UNTOUCHED HOLDOUT MONTE CARLO AUDIT (CELL 3B TOP 20 GATED CHAMPIONS — IID & Block-20) ===
                       Source Log                                                                                   Strategy Group  Lot Size                 Method  Block Length (trades)  Trades  Historical Net PnL (USD)  Historical Ann. Sharpe  P05 MC Ann. Sharpe  P(ending above start) (%)  Ruin Probability (%)  Median Trade-Close MaxDD (%)  P95 Trade-Close MaxDD (%)  Median Terminal Equity (USD)
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                  FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_HURST_CAP | DUAL_SESSION_HYBRID      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     148                    575.63                    2.90                1.77                     100.00                   0.0                          9.47                      14.76                       1067.54
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                        FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__HURST_GK_CAP | DUAL_SESSION_HYBRID      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     150                    547.22                    2.72                1.64                     100.00                   0.0                         10.21                      15.13                       1043.14
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv       FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__GARCH_H1_HURST_CAP | DUAL_SESSION_HYBRID      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     139                    438.93                    2.31                1.31                     100.00                   0.0                         10.49                      15.99                        937.29
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__GARCH_H1_HURST_CAP | DUAL_SESSION_HYBRID 0.01-0.02 MOVING_BLOCK_BOOTSTRAP                   20.0     139                    445.30                    2.33                1.34                      99.98                   0.0                         10.54                      16.19                        940.81
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv       DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__HURST_GK_CAP | DUAL_SESSION_HYBRID 0.01-0.02 MOVING_BLOCK_BOOTSTRAP                   20.0     141                    416.90                    2.14                1.18                      99.98                   0.0                         10.82                      16.81                        917.27
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv             FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__HURST_GK_CAP | DUAL_SESSION_HYBRID      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     141                    410.53                    2.12                1.16                      99.96                   0.0                         10.95                      16.93                        908.08
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                        FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__HMM_ORTHO_GK | DUAL_SESSION_HYBRID      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     140                    484.58                    2.44                1.27                      99.96                   0.0                         10.81                      18.20                        981.07
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                  FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_HURST_CAP | DUAL_SESSION_HYBRID      0.01        IID_PERMUTATION                    NaN     148                    575.63                    2.90                2.90                     100.00                   0.0                         10.53                      18.56                       1075.63
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                        FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__ATR_CAP_ONLY | DUAL_SESSION_HYBRID      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     160                    516.34                    2.51                1.32                     100.00                   0.0                         11.98                      19.79                       1012.80
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                  FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_BROADCAST | DUAL_SESSION_HYBRID      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     158                    544.74                    2.69                1.43                     100.00                   0.0                         11.87                      19.80                       1042.72
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                            FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__BASELINE | DUAL_SESSION_HYBRID      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     164                    530.87                    2.44                1.29                      99.96                   0.0                         12.06                      19.81                       1026.97
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                        FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__HURST_GK_CAP | DUAL_SESSION_HYBRID      0.01        IID_PERMUTATION                    NaN     150                    547.22                    2.72                2.72                     100.00                   0.0                         11.52                      19.84                       1047.22
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                         FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__HAR_RV_GATE | DUAL_SESSION_HYBRID      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     160                    516.34                    2.51                1.31                      99.90                   0.0                         12.04                      19.98                       1008.28
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                     FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__GARCH_M5_DESEAS | DUAL_SESSION_HYBRID      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     152                    402.21                    2.10                1.04                      99.98                   0.0                         12.50                      20.25                        897.34
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                  FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_BROADCAST | DUAL_SESSION_HYBRID      0.01        IID_PERMUTATION                    NaN     158                    544.74                    2.69                2.69                     100.00                   0.0                         11.52                      20.27                       1044.74
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv       FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__GARCH_H1_HURST_CAP | DUAL_SESSION_HYBRID      0.01        IID_PERMUTATION                    NaN     139                    438.93                    2.31                2.31                     100.00                   0.0                         12.03                      20.78                        938.93
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M__GARCH_H1_HURST_CAP | DUAL_SESSION_HYBRID 0.01-0.02        IID_PERMUTATION                    NaN     139                    445.30                    2.33                2.33                     100.00                   0.0                         12.06                      20.95                        945.30
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                 FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_NEWS60M__HMM_ORTHO_GK | LONDON_PLUS_OVERLAP      0.01 MOVING_BLOCK_BOOTSTRAP                   20.0     132                    397.64                    1.93                0.77                      99.70                   0.0                         12.67                      21.33                        883.63
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                        FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__HMM_ORTHO_GK | DUAL_SESSION_HYBRID      0.01        IID_PERMUTATION                    NaN     140                    484.58                    2.44                2.44                     100.00                   0.0                         12.26                      21.43                        984.58
M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv                         FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__HAR_RV_GATE | DUAL_SESSION_HYBRID      0.01        IID_PERMUTATION                    NaN     160                    516.34                    2.51                2.51                     100.00                   0.0                         12.43                      21.72                       1016.34

[CELL 4 DYNAMIC DISCOVERY] Auto-selected 23 strategies (incl. 0.02/0.03 lots & Remedy winners) for 1,000-Curve Randomness Benchmark.

=== PART B: RANDOMNESS BENCHMARK CURVES AUDIT (1,000 RANDOM CURVES | INDUSTRY STANDARD: BEAT >= 95%) ===
                                                                      Strategy Lot Size  Trades  Actual Net PnL ($)  Ann. Sharpe  Random P95 Equity ($)  Actual Terminal ($)  Beat Random w/Costs (%)  Beat Strict 0-Cost (%) Verdict (95% Std)
            12M_C3B_HF__FIXED_001_DUAL_HYBRID_40_25_TSL150__GARCH_H1_HURST_CAP     0.01     242              752.91         3.10                 834.87              1252.91                     99.9                    99.8      PASS (>=95%)
12M_C3B_HF__FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150__GARCH_H1_HURST_CAP     0.01     235              817.78         3.18                 891.77              1317.78                    100.0                   100.0      PASS (>=95%)
                  12M_C3B_HF__FIXED_001_SL2.0_TP2.5_LDN_NY__GARCH_H1_HURST_CAP     0.01     242              598.81         2.84                 767.83              1098.81                     99.8                    99.6      PASS (>=95%)
           12M_C3B_HF__FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150__GARCH_H1_HURST_CAP     0.01     242              607.38         2.88                 752.58              1107.38                    100.0                   100.0      PASS (>=95%)
         12M_C3B_OV__FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_HURST_CAP     0.01     148              575.63         2.90                 769.58              1075.63                     99.9                    99.9      PASS (>=95%)
               12M_C3B_OV__FIXED_001_DUAL_HYBRID_H1_TREND_TSL150__HURST_GK_CAP     0.01     150              547.22         2.72                 806.95              1047.22                     99.7                    99.6      PASS (>=95%)
        12M_C3B_LOT__FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_HURST_CAP     0.02     148             1151.25         2.90                1078.27              1651.25                     99.9                    99.8      PASS (>=95%)
              12M_C3B_LOT__FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__HURST_GK_CAP     0.02     150             1094.44         2.72                1059.15              1594.44                     99.8                    99.6      PASS (>=95%)
        12M_C3B_LOT__FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_BROADCAST     0.02     158             1089.48         2.69                1090.84              1589.48                     99.8                    99.6      PASS (>=95%)
              12M_C3B_LOT__FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__HMM_ORTHO_GK     0.02     140              969.16         2.44                1097.99              1469.16                     99.4                    99.1      PASS (>=95%)
12M_C3B_REM_ORB__FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150__GARCH_H1_HURST_CAP     0.01     275              525.91         2.08                 832.41              1025.91                     99.3                    98.2      PASS (>=95%)
12M_C3B_REM_ORB__FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150__GARCH_H1_BROADCAST     0.01     288              516.56         2.01                 800.93              1016.56                     99.5                    98.3      PASS (>=95%)
12M_C3B_REM_ADAP__FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150__HURST_GK_CAP     0.01     238              798.73         3.02                 853.56              1298.73                     99.9                    99.8      PASS (>=95%)
                 12M_C2_LOT__HOLDOUT_12M_FIXED_002_DUAL_HYBRID_H1_TREND_TSL150     0.02     164             1061.73         2.44                1133.22              1561.73                     99.7                    99.5      PASS (>=95%)
                    12M_C2_LOT__HOLDOUT_12M_FIXED_002_DUAL_HYBRID_40_25_TSL150     0.02     261             1387.94         2.58                1264.68              1887.94                     99.8                    99.2      PASS (>=95%)
                   12M_C2_LOT__HOLDOUT_12M_FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150     0.02     261             1131.37         2.33                1145.58              1631.37                     99.5                    99.2      PASS (>=95%)
                   12M_C2_LOT__HOLDOUT_12M_FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150     0.02     261             1131.37         2.33                1111.24              1631.37                     99.6                    99.1      PASS (>=95%)
                5Y_HF__FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150__GARCH_H1_HURST_CAP     0.01     736              826.65         1.42                 707.01              1326.65                    100.0                    99.9      PASS (>=95%)
                 5Y_HF__FIXED_001_DUAL_HYBRID_40_25_TSL150__GARCH_H1_HURST_CAP     0.01     732              944.65         1.46                 722.77              1444.65                    100.0                    99.9      PASS (>=95%)
                       5Y_HF__FIXED_001_SL2.0_TP2.5_LDN_NY__GARCH_H1_HURST_CAP     0.01     735              822.81         1.41                 715.33              1322.81                    100.0                    99.9      PASS (>=95%)
             5Y_LOT__FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__GARCH_H1_HURST_CAP     0.02     454             1771.94         1.69                1004.99              2271.94                    100.0                   100.0      PASS (>=95%)
                   5Y_LOT__FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__HURST_GK_CAP     0.02     442             1657.54         1.58                1055.29              2157.54                    100.0                   100.0      PASS (>=95%)
                       5Y_LOT__FIXED_002_DUAL_HYBRID_H1_TREND_TSL150__BASELINE     0.02     482             1633.49         1.45                 976.14              2133.49                    100.0                   100.0      PASS (>=95%)
[RANDOMNESS AUDIT] Saved to c:\GoldRegime_X\pipeline_verification_bundle\reports\M5_MONTE_CARLO_RANDOMNESS_BENCHMARK.csv
```

---
