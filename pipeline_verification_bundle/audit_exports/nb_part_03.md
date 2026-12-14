# Strategy_Tester2.ipynb — Audit Export (Part 3/10)

## Cell 3 [Markdown]

## Additions in this copy: MT5 calendar, event controls, and indicator ablations

Cell 2 now loads `US_High_Impact_Calendar.csv` from `C:\GoldRegime_X\data\raw` (with relative-path fallbacks), keeps HIGH-impact rows, validates the file schema, and uses its event names and timestamps for the news-policy comparisons and report export. The file does not include a timezone field. Its standard 08:30 ET release rows support a fixed UTC+2 source offset; the notebook validates this assumption at runtime and stops if the median offset or anchor-match rate fails the configured threshold. Check that assumption against the exact MT5 export settings before relying on the news results. All event names flagged HIGH in the file are included, not only CPI/NFP/FOMC; that includes other US events such as energy reports. The 15-minute pre-event entry pause and 30/60-minute post-event comparisons remain, with separate variants that flatten open trades five minutes before an event. These are risk-control experiments, not guarantees; MT5 event labels can omit unscheduled headlines and calendar changes.

Cell 1 adds single-group indicator experiments: ATR/price versus its lagged 20-day median, 14-bar simple-moving-average ADX/DMI, and 20-bar Donchian position. Each is paired with baseline and filtered variants at fixed 2.0/4.0 ATR barriers, with BE off/on and the existing UTC/session/M15/Asian logic. These full-sample results are exploratory, not holdout evidence.

Win rate, profit factor, and trade-level Sharpe use account-capped PnL, matching the account ledger when insolvency losses are floored at zero balance. Margin Stop-Outs excludes insolvency caps; insolvency caps are reported separately. Sharpe is labeled trade-level, nonannualized. The calendar is read from a local CSV snapshot so each run is reproducible; refresh/export it deliberately when testing later dates and preserve the exact file used with the reports.

---
