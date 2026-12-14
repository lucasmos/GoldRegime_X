# Strategy_Tester2.ipynb — Audit Export (Part 10/10)

## Cell 11 [Code | exec=13]

```python
import pathlib
import numpy as np
import pandas as pd

REPORTS_DIR = pathlib.Path("reports")
OUT_DIR = pathlib.Path("audit_exports")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_CHUNK_BYTES = 85_000  # Safe ceiling per uploaded .md file (~85 KB)
EXCLUDE_PATTERNS = ("CALENDAR", "HMM_FEATURES_CACHE")
SUMMARY_MAX_ROWS = 150
MONTE_CARLO_TOP_ROWS = 60
TRADE_LOG_SAMPLE_ROWS = 5
TRADE_LOG_KEY_COLS = [
    "run_label", "trade_direction", "dt", "exit_dt", "entry_price", "exit_price",
    "lots", "exit_reason", "net_pnl", "account_balance_after", "drawdown_pct_at_exit",
]

# Clear previous report parts
for old in OUT_DIR.glob("reports_part_*.md"):
    old.unlink()

def _compact_csv_text(df: pd.DataFrame) -> str:
    out = df.copy()
    for col in out.select_dtypes(include=[np.floating]).columns:
        out[col] = out[col].round(4)
    return out.to_csv(index=False).strip()

def _summarize_trade_log(csv_path: pathlib.Path, size_kb: float) -> str:
    try:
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
        exits = (
            df["exit_reason"].value_counts().head(6).to_dict()
            if "exit_reason" in df.columns else {}
        )
        keep_cols = [c for c in TRADE_LOG_KEY_COLS if c in df.columns] or list(df.columns[:10])
        tail_txt = _compact_csv_text(df[keep_cols].tail(TRADE_LOG_SAMPLE_ROWS))
        return (
            f"### {csv_path.name} (Trade Log Digest | {n:,} rows | {size_kb:.1f} KB)\n"
            f"- **Runs:** {n_runs} | **Date Span ({dt_col}):** `{span}`\n"
            f"- **Exit Reasons:** `{exits}`\n\n"
            f"```csv\n{tail_txt}\n```\n"
        )
    except Exception as exc:
        return f"### {csv_path.name} (READ ERROR: {exc})\n"

# Sort priority: 0 = Summaries/Manifests/Thresholds, 1 = Monte Carlo, 2 = Trade Logs
def _file_priority(p: pathlib.Path) -> tuple[int, str]:
    u = p.name.upper()
    if "TRADE_LOG" in u:
        return (2, p.name)
    if "MONTE_CARLO" in u:
        return (1, p.name)
    return (0, p.name)

sections = []
for csv_path in sorted(REPORTS_DIR.glob("*.csv"), key=_file_priority):
    name_u = csv_path.name.upper()
    size_kb = csv_path.stat().st_size / 1024.0

    if any(pat in name_u for pat in EXCLUDE_PATTERNS):
        sections.append(f"### {csv_path.name} (EXCLUDED: {size_kb:.1f} KB)\n")
        continue

    if "TRADE_LOG" in name_u:
        sections.append(_summarize_trade_log(csv_path, size_kb))
        continue

    try:
        df = pd.read_csv(csv_path, low_memory=False)
        total_rows = len(df)
        if "MONTE_CARLO" in name_u and total_rows > MONTE_CARLO_TOP_ROWS:
            body = _compact_csv_text(df.head(MONTE_CARLO_TOP_ROWS))
            hdr = f"### {csv_path.name} (TOP {MONTE_CARLO_TOP_ROWS} OF {total_rows:,} ROWS | {size_kb:.1f} KB)"
        elif total_rows > SUMMARY_MAX_ROWS:
            body = _compact_csv_text(df.head(SUMMARY_MAX_ROWS))
            hdr = f"### {csv_path.name} (FIRST {SUMMARY_MAX_ROWS} OF {total_rows:,} ROWS | {size_kb:.1f} KB)"
        else:
            body = _compact_csv_text(df)
            hdr = f"### {csv_path.name} ({total_rows:,} rows | {size_kb:.1f} KB)"
        sections.append(f"{hdr}\n\n```csv\n{body}\n```\n")
    except Exception as exc:
        sections.append(f"### {csv_path.name} (READ ERROR: {exc})\n")

# Pack sections into <= 85 KB markdown files
parts = []
cur_buf = []
cur_bytes = 0

for sec in sections:
    s_len = len(sec.encode("utf-8"))
    if cur_buf and (cur_bytes + s_len > MAX_CHUNK_BYTES):
        parts.append("\n".join(cur_buf))
        cur_buf = [sec]
        cur_bytes = s_len
    else:
        cur_buf.append(sec)
        cur_bytes += s_len

if cur_buf:
    parts.append("\n".join(cur_buf))

print(f"Reports audit -> {len(parts)} Markdown file(s) in {OUT_DIR}:")
for i, content in enumerate(parts, start=1):
    header = f"# Reports Audit Summary (Part {i}/{len(parts)})\n\n"
    out_path = OUT_DIR / f"reports_part_{i:02d}.md"
    out_path.write_text(header + content, encoding="utf-8")
    print(f"  [ok] {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
```

### Cell 11 Output

```text
Reports audit -> 6 Markdown file(s) in audit_exports:
  [ok] audit_exports\reports_part_01.md (69.2 KB)
  [ok] audit_exports\reports_part_02.md (83.3 KB)
  [ok] audit_exports\reports_part_03.md (79.7 KB)
  [ok] audit_exports\reports_part_04.md (79.8 KB)
  [ok] audit_exports\reports_part_05.md (58.6 KB)
  [ok] audit_exports\reports_part_06.md (45.4 KB)
```

---
