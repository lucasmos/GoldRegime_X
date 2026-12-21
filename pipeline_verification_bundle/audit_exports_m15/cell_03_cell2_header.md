# Cell 03 — cell2_header [Markdown]

## Cell 2 — M15 News Filter Ablations & Prospective Frozen Walk-Forward Holdout

Loads the exported MT5 High-Impact USD economic calendar (`reports/M5_SCHEDULED_EVENT_CALENDAR_UTC.csv` or `US_High_Impact_Calendar.csv`, verifying UTC+2 server time against 08:30 ET anchors) and mirrors it to `reports/M15_SCHEDULED_EVENT_CALENDAR_UTC.csv`. Evaluates `BASELINE`, `NO_NEWS_10M`, `FP_NEWS10M`, `FLAT15M`, and `NEWS_BLOCK_30M` on every promoted M15 strategy across the 48M Development set, 12M Prospective Frozen Holdout, and Full 5Y audit.
