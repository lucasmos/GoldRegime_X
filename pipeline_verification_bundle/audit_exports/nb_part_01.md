# Strategy_Tester2.ipynb — Audit Export (Part 1/10)

## Cell 1 [Markdown]

# MaxDD reconciliation and ablation trade log

This copy calculates account MaxDD and %MaxDD from the full per-bar close-to-close equity curve using the same running-peak formula as `Strategy_Tester.ipynb`. Net PnL is ending account equity less the $500 starting balance; %Net PnL divides that amount by $500. It writes a CSV trade ledger for all 30 grid runs and all 10 paired ablation runs to `reports/M5_ABLATION_TRADE_LOG.csv` when executed.

---
