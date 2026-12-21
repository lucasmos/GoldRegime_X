# Cell 01 — intro_overview [Markdown]

# Strategy_Tester3.ipynb — XAUUSD M15 Quantitative Pipeline (Mirroring Strategy_Tester2.ipynb)

- **Primary Timeframe:** M15 (`data/raw/XAU_15m_data.csv`) + Higher-Timeframe H1 (`data/raw/XAUUSD_H1_DATA.csv`) causally aligned on completed H1 bar close (`+60m`).
- **Core M15 Strategies:** `m15_trend_pullback` and `m15_volatility_expansion` (ported verbatim from `Strategy_Tester.ipynb`), plus combined `M15_DUAL_HYBRID` sleeve (1-position-at-a-time priority rule).
- **Strict Causality:** Completed M15 bar `t` decides entry at bar `t+1` open; conservative same-bar SL/TP tie-break (SL assumed hit first); zero `bfill()`, zero `center=True`, zero lookahead.
- **Artifact Isolation:** All report CSVs use `M15_` prefixes (`reports/M15_*.csv`), all MQL5 EAs export to `generated_eas_m15/<Firm>/` with `GRX_M15_` prefixes and non-overlapping Magic Numbers (`251100+`..`254000+`), ensuring full side-by-side compatibility with M5 EAs and `mt5_parity_runner.py` v46.
