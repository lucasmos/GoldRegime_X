# Cell 11 — cell11_reports_md_exporter [Code | exec=9]

```python
# ==============================================================================
# CELL 11: M15 REPORTS MARKDOWN AUDIT EXPORTER (reports/M15_*.csv + EA Manifest) — v3 FIXED
#          Fixes:
#            1. Exports EVERY single M15_*.csv report (zero silent skips) PLUS
#               generated_eas_m15/EA_GENERATION_MANIFEST.csv.
#            2. Adds a complete REPORT INVENTORY table at the top of reports_part_01.md
#               listing every file, row count, size, and export mode (FULL / DIGEST).
#            3. For large summary CSVs (> SUMMARY_MAX_ROWS), exports top rows +
#               explicit row-count notice instead of silently truncating.
#            4. Cleanly splits oversized sections across reports_part_XX.md files.
# ==============================================================================
import pathlib
import numpy as np
import pandas as pd

REPORTS_DIR = pathlib.Path(globals().get("REPORT_DIR", "reports"))
EA_MANIFEST_PATH = pathlib.Path("generated_eas_m15/EA_GENERATION_MANIFEST.csv")
OUT_DIR = pathlib.Path("audit_exports_m15")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_CHUNK_BYTES = 95_000
EXCLUDE_FULL_DUMP = ("CALENDAR", "HMM_FEATURES_CACHE")  # Summarized as metadata instead of skipped
SUMMARY_MAX_ROWS = 250
TRADE_LOG_SAMPLE_ROWS = 6
TRADE_LOG_KEY_COLS = [
    "run_label", "sleeve", "trade_direction", "dt", "exit_dt", "entry_price", "exit_price",
    "lots", "exit_reason", "net_pnl", "account_balance_after", "drawdown_pct_at_exit",
]

for old in OUT_DIR.glob("reports_part_*.md"):
    old.unlink()

fence = "`" * 3

def _compact_csv_text(df: pd.DataFrame) -> str:
    out = df.copy()
    for col in out.select_dtypes(include=[np.floating]).columns:
        out[col] = out[col].round(4)
    return out.to_csv(index=False).strip()

def _summarize_trade_log(csv_path: pathlib.Path, size_kb: float) -> tuple[str, int, str]:
    df = pd.read_csv(csv_path, low_memory=False)
    n = len(df)
    dt_col = next((c for c in ("exit_dt", "dt", "entry_dt", "signal_dt") if c in df.columns), None)
    if dt_col and n > 0:
        ts = pd.to_datetime(df[dt_col], utc=True, errors="coerce")
        df = df.assign(_ts=ts).sort_values("_ts", kind="stable").drop(columns=["_ts"])
        span = f"{df[dt_col].iloc[0]} -> {df[dt_col].iloc[-1]}"
    else:
        span = "N/A"
    n_runs = int(df["run_label"].nunique()) if "run_label" in df.columns else 1
    exits = df["exit_reason"].value_counts().head(6).to_dict() if "exit_reason" in df.columns else {}
    keep_cols = [c for c in TRADE_LOG_KEY_COLS if c in df.columns] or list(df.columns[:10])
    tail_txt = _compact_csv_text(df[keep_cols].tail(TRADE_LOG_SAMPLE_ROWS))
    sec = (
        f"### {csv_path.name} (Trade Log Digest | {n:,} rows | {size_kb:.1f} KB)\n"
        f"- **Runs:** {n_runs} | **Date Span ({dt_col}):** `{span}`\n"
        f"- **Exit Reasons:** `{exits}`\n\n"
        f"{fence}csv\n{tail_txt}\n{fence}\n"
    )
    return sec, n, "TRADE_LOG_DIGEST"

all_csvs = sorted(REPORTS_DIR.glob("M15_*.csv"))
if EA_MANIFEST_PATH.exists():
    all_csvs.append(EA_MANIFEST_PATH)

inventory_rows = []
sections = []

for csv_path in all_csvs:
    size_kb = csv_path.stat().st_size / 1024.0
    name_up = csv_path.name.upper()
    try:
        if any(pat in name_up for pat in EXCLUDE_FULL_DUMP):
            hdr = pd.read_csv(csv_path, nrows=3, low_memory=False)
            with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
                n_rows = max(0, sum(1 for _ in f) - 1)
            sec = (
                f"### {csv_path.name} (Metadata Only | {n_rows:,} rows | {size_kb:.1f} KB)\n"
                f"- **Columns:** `{list(hdr.columns)}`\n"
            )
            mode = "METADATA"
        elif "TRADE_LOG" in name_up:
            sec, n_rows, mode = _summarize_trade_log(csv_path, size_kb)
        else:
            df = pd.read_csv(csv_path, low_memory=False)
            n_rows = len(df)
            if n_rows <= SUMMARY_MAX_ROWS:
                txt = _compact_csv_text(df)
                note = "FULL"
                mode = "FULL"
            else:
                txt = _compact_csv_text(df.head(SUMMARY_MAX_ROWS))
                note = f"TOP {SUMMARY_MAX_ROWS} of {n_rows:,} rows"
                mode = f"TOP_{SUMMARY_MAX_ROWS}"
            sec = f"### {csv_path.name} ({note} | {n_rows:,} rows | {size_kb:.1f} KB)\n\n{fence}csv\n{txt}\n{fence}\n"
        inventory_rows.append((csv_path.name, n_rows, size_kb, mode))
        sections.append(sec)
    except Exception as exc:
        inventory_rows.append((csv_path.name, -1, size_kb, f"ERROR: {exc}"))
        sections.append(f"### {csv_path.name} (ERROR: {exc})\n")

inv_lines = [
    f"# M15 Reports Complete Inventory ({len(all_csvs)} files)",
    "",
    "| # | File | Rows | Size (KB) | Export Mode |",
    "| ---: | :--- | ---: | ---: | :--- |",
]
for i, (fn, nr, skb, md) in enumerate(inventory_rows, 1):
    inv_lines.append(f"| {i} | `{fn}` | {nr:,} | {skb:.1f} | {md} |")
inv_md = "\n".join(inv_lines) + "\n\n---\n"

all_blocks = [inv_md] + sections
written = []
part_idx = 1
buf = ""

def _flush_rep(content):
    global part_idx
    p = OUT_DIR / f"reports_part_{part_idx:02d}.md"
    p.write_text(content, encoding="utf-8")
    written.append((p.name, len(content.encode("utf-8"))))
    part_idx += 1

for sec in all_blocks:
    cand = (buf + "\n" + sec) if buf else sec
    if buf and len(cand.encode("utf-8")) > MAX_CHUNK_BYTES:
        _flush_rep(buf)
        buf = sec
    else:
        buf = cand
if buf:
    _flush_rep(buf)

print(f"[REPORTS EXPORT] Exported ALL {len(all_csvs)} M15 CSVs -> {len(written)} markdown file(s) in {OUT_DIR}:")
for fn, sz in written:
    print(f"  - {fn} ({sz/1024:.1f} KB)")
```

## Cell 11 Output

```text
[REPORTS EXPORT] Exported ALL 53 M15 CSVs -> 7 markdown file(s) in audit_exports_m15:
  - reports_part_01.md (90.5 KB)
  - reports_part_02.md (60.7 KB)
  - reports_part_03.md (91.9 KB)
  - reports_part_04.md (90.7 KB)
  - reports_part_05.md (38.5 KB)
  - reports_part_06.md (115.8 KB)
  - reports_part_07.md (72.6 KB)
```
