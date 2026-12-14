#!/usr/bin/env python3
"""
mt5_parity_runner.py — One-Click Batch MT5 Compiler, Headless Tester, Multi-TF Parity & Combined Prop-Firm Auditor (v46)
========================================================================================================================
Designed for GoldRegime_X (Strategy_Tester2.ipynb [M5] + Strategy_Tester3.ipynb [M15]) inside VSCode.

UPGRADES IN v46:
1. Multi-Timeframe (M5 + M15) Native Support:
  - Scans both `generated_eas/` (M5) and `generated_eas_m15/` (M15) — or mixed folders.
  - Auto-detects EA timeframe (`M5` or `M15`) from `.mq5` header (`Timeframe: M15`), `PERIOD_M15`,
    or filename (`_M15_`), and passes the exact `Period=M5` / `Period=M15` into MT5 Strategy Tester.
  - Automatically indexes both `M5_ECON_VOL_*_TRADE_LOG.csv` and `M15_ECON_VOL_*_TRADE_LOG.csv`
    for trade-by-trade parity diffing using timeframe-aware matching tolerances (M5: 5m, M15: 15m).
2. Combined M5 + M15 Same-Account Prop-Firm Portfolio Auditor (PHASE 3):
  - Merges chronological MT5 deal streams from top M5 and M15 EAs per prop-firm plan under
    configurable risk-scaling pairs (default: 0.50x+0.50x, 0.60x+0.40x, and 1.00x+1.00x).
  - Evaluates exact Days-to-Funded, Days-to-1st-Payout, Year-1 & Total Payouts, Max DLL %,
    Max MLL %, Inactivity Gaps, Concurrent Overlap Exposure, and Hard Breach Detection across:
    FTMO 1-Step ($10K), FTMO 2-Step ($10K), FTMO Instant ($5K/$10K), FundingPips Labs001 ($100K),
    and FundingPips Zero ($10K).
  - Exports `MT5_COMBINED_M5_M15_PORTFOLIO_REPORT.csv` alongside individual EA audits.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# USER CONFIGURATION — EDIT THESE SETTINGS DIRECTLY BEFORE CLICKING RUN
# =============================================================================
FROM_DATE = "2024.12.11"          # Backtest start date (YYYY.MM.DD)
TO_DATE   = "2026.12.11"          # Backtest end date   (YYYY.MM.DD)

SYMBOL    = "XAUUSD.vx"           # MT5 symbol (use "XAUUSD_FIXED" for deterministic fixed-spread runs)
MODEL     = 1                     # MT5 Modeling: 0 = Every tick, 1 = 1 minute OHLC (recommended), 2 = Open prices
LEVERAGE  = 100                   # Account leverage (e.g., 100 for 1:100)

# Broker server offset from UTC used in MT5 Strategy Tester (matches InpTesterBrokerUTCOffset)
BROKER_UTC_OFFSET_HOURS = 2.0

# Timeframes to run ("M5", "M15", or both)
TIMEFRAMES_TO_RUN = ["M5", "M15"]

# Root folders per timeframe (if M15 EAs are placed inside generated_eas/ directly, auto-detection still works)
EA_ROOT_BY_TF = {
    "M5":  "generated_eas",
    "M15": "generated_eas_m15",
}

# Which firm folders inside each EA root to run (comment out any firm to skip it)
FIRMS_TO_RUN = [
    "FTMO_1Step_10K",
    "FTMO_2Step_10K",
    "FTMO_Instant_5K",
    "FTMO_Instant_10K",
    "FundingPips_Labs001",
    "FundingPips_Zero",
    "Personal_FixedLot",
]

# Starting deposit (USD) per profile (FTMO Instant $5K runs natively at $5,000 for exact lot-step parity)
FIRM_DEPOSITS = {
    "FTMO_1Step_10K": 10_000.0,
    "FTMO_2Step_10K": 10_000.0,
    "FTMO_Instant_5K": 5_000.0,
    "FTMO_Instant_10K": 10_000.0,
    "FTMO": 10_000.0,
    "FundingPips_Zero": 10_000.0,
    "FundingPips_Labs001": 100_000.0,
    "Personal_FixedLot": 10_000.0,
}
DEFAULT_DEPOSIT = 10_000.0

# Minimum net payout ($) to request on FTMO (official minimum withdrawal/rollover is $20 / EUR 20)
FTMO_MIN_PAYOUT_NET_USD = 20.0

# FTMO Instant ($5K & $10K): safety buffer (% of Initial Capital) retained above the non-resetting
# real-time trailing MLL floor after each payout so withdrawals never trigger an immediate MLL breach.
FTMO_INSTANT_KEEP_BUFFER_PCT = 5.0

# Parity diff matching tolerance (minutes) by timeframe
PARITY_TOLERANCE_MINUTES_BY_TF = {
    "M5":  5,
    "M15": 15,
}

# Combined M5 + M15 Same-Account Portfolio Audit settings (Phase 3)
RUN_COMBINED_M5_M15_PORTFOLIO = True
COMBINED_TOP_N_PER_TF = 2  # Pair top N M5 EAs x top N M15 EAs per prop-firm plan
COMBINED_RISK_SCALES = [
    (0.50, 0.50),
    (0.60, 0.40),
    (1.00, 1.00),
]

# Auto-close any open MT5 GUI terminal before launching headless Strategy Tester
AUTO_CLOSE_MT5_BEFORE_RUN = True

# Optional explicit overrides (leave as None to auto-detect automatically)
MT5_INSTALL_DIR: str | None = None
MT5_DATA_DIR: str | None    = None
# =============================================================================


BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"
BATCH_OUT_DIR = REPORTS_DIR / "mt5_batch_results"
BATCH_HTM_DIR = BATCH_OUT_DIR / "mt5_html_reports"
BATCH_DIFF_DIR = BATCH_OUT_DIR / "parity_diffs"


def find_mt5_install_dir(explicit: str | None = None) -> Path:
    candidates = [
        Path(explicit) if explicit else None,
        Path(r"C:\Program Files\MetaTrader 5"),
        Path(r"C:\Program Files (x86)\MetaTrader 5"),
    ]
    for p in candidates:
        if p and (p / "terminal64.exe").exists() and (p / "metaeditor64.exe").exists():
            return p
    raise FileNotFoundError(
        "Could not locate terminal64.exe / metaeditor64.exe. Set MT5_INSTALL_DIR at the top of this file."
    )


def find_mt5_data_dir(explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if not (p / "MQL5").exists():
            raise FileNotFoundError(f"MQL5 folder not found in {p}")
        return p

    appdata = Path(os.environ.get("APPDATA", "")) / "MetaQuotes" / "Terminal"
    if not appdata.exists():
        raise FileNotFoundError(f"MT5 AppData folder not found: {appdata}")

    candidates = [
        d for d in appdata.iterdir()
        if d.is_dir() and re.fullmatch(r"[0-9A-Fa-f]{32}", d.name) and (d / "MQL5" / "Experts").exists()
    ]
    if not candidates:
        raise FileNotFoundError(f"No valid MT5 terminal hash folder found under {appdata}")
    candidates.sort(key=lambda d: (d / "MQL5").stat().st_mtime, reverse=True)
    return candidates[0]


def ensure_mt5_closed() -> None:
    if not AUTO_CLOSE_MT5_BEFORE_RUN or os.name != "nt":
        return
    res = subprocess.run(
        ["taskkill", "/F", "/IM", "terminal64.exe"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0:
        print("[INIT] Closed running MT5 GUI terminal so headless Strategy Tester can run cleanly.")
        time.sleep(1.5)


def sync_tester_news_calendar(mt5_data: Path) -> None:
    """Copy High-Impact USD UTC timestamps into MT5 Common/Files for Strategy Tester parity."""
    cal_candidates = [
        REPORTS_DIR / "M5_SCHEDULED_EVENT_CALENDAR_UTC.csv",
        REPORTS_DIR / "M15_SCHEDULED_EVENT_CALENDAR_UTC.csv",
        BASE_DIR / "generated_eas" / "M5_SCHEDULED_EVENT_CALENDAR_UTC.csv",
        BASE_DIR / "generated_eas_m15" / "M15_SCHEDULED_EVENT_CALENDAR_UTC.csv",
    ]
    cal_src = next((p for p in cal_candidates if p.exists()), None)
    if cal_src is None:
        print("[WARN] Scheduled event calendar CSV not found; Tester news-lock fallback disabled.")
        return

    try:
        cdf = pd.read_csv(cal_src, low_memory=False)
        tcol = next((c for c in cdf.columns if c.lower() in ("event_utc", "dt_utc", "dt", "time_utc", "datetime", "timestamp")), None)
        if tcol is None:
            print(f"[WARN] Could not locate timestamp column in {cal_src.name}.")
            return
        sub = cdf.copy()
        imp_col = next((c for c in sub.columns if "imp" in c.lower() or "impact" in c.lower()), None)
        if imp_col is not None:
            m_hi = sub[imp_col].astype(str).str.upper().str.contains("HIGH|3")
            if m_hi.any():
                sub = sub[m_hi]
        ccy_col = next((c for c in sub.columns if c.lower() in ("currency", "country", "ccy")), None)
        if ccy_col is not None:
            m_us = sub[ccy_col].astype(str).str.upper().str.contains("USD|US")
            if m_us.any():
                sub = sub[m_us]

        ts = pd.to_datetime(sub[tcol], utc=True, errors="coerce").dropna().sort_values().unique()
        epochs = (ts.astype("int64") // 10**9).astype("int64")

        common_files = Path(os.environ.get("APPDATA", "")) / "MetaQuotes" / "Terminal" / "Common" / "Files"
        for target_dir in (common_files, mt5_data / "MQL5" / "Files"):
            target_dir.mkdir(parents=True, exist_ok=True)
            out_file = target_dir / "GRX_USD_HIGH_NEWS_UTC.txt"
            out_file.write_text("\n".join(str(int(e)) for e in epochs) + "\n", encoding="ascii")
        print(f"[NEWS SYNC] Exported {len(epochs)} High-Impact USD timestamps from {cal_src.name} -> GRX_USD_HIGH_NEWS_UTC.txt")
    except Exception as exc:
        print(f"[WARN] Failed to sync news calendar for MT5 Tester: {exc}")


def _extract_mq5_metadata(mq5_path: Path, default_tf: str = "M5") -> tuple[str | None, str | None, str]:
    """Read Source Strategy, Gate policy, and Timeframe (M5/M15) from .mq5 header/body."""
    text = mq5_path.read_text(encoding="utf-8", errors="replace")
    head = text[:2000]
    m_src = re.search(r"Source Strategy:\s*([A-Za-z0-9_.-]+)", head)
    m_gate = re.search(r"Gate:\s*([A-Za-z0-9_]+)", head)
    m_tf = re.search(r"Timeframe:\s*(M5|M15|H1)", head, flags=re.IGNORECASE)

    src = m_src.group(1).strip() if m_src else None
    gate = m_gate.group(1).strip() if m_gate else "HURST_GK_CAP"

    if m_tf:
        tf = m_tf.group(1).upper()
    elif "M15" in mq5_path.stem.upper() or "PERIOD_M15" in text[:6000]:
        tf = "M15"
    else:
        tf = default_tf.upper()

    return src, gate, tf


def discover_eas(base_dir: Path, timeframes: list[str], firms: list[str]) -> list[dict]:
    jobs: list[dict] = []
    seen_paths: set[Path] = set()

    for tf_req in [t.upper() for t in timeframes]:
        rel_root = EA_ROOT_BY_TF.get(tf_req, "generated_eas")
        ea_root = base_dir / rel_root
        if not ea_root.exists():
            print(f"[INFO] {tf_req} EA folder not found yet (skipping): {ea_root}")
            continue

        manifest_map: dict[str, dict] = {}
        for mname in ("EA_GENERATION_MANIFEST.csv", f"EA_GENERATION_MANIFEST_{tf_req}.csv"):
            manifest_csv = ea_root / mname
            if manifest_csv.exists():
                mdf = pd.read_csv(manifest_csv, low_memory=False)
                for _, r in mdf.iterrows():
                    rel = str(r.get("EA_File", "")).replace("\\", "/")
                    manifest_map[rel] = {
                        "firm": str(r.get("Firm", "")),
                        "source_strategy": str(r.get("Source_Strategy", "")),
                        "timeframe": str(r.get("Timeframe", tf_req)).upper(),
                        "session": str(r.get("Session", "")),
                        "risk_pct": r.get("Risk_%", np.nan),
                        "fixed_lot": r.get("Fixed_Lot", np.nan),
                        "soft_dd_pct": r.get("SoftBreaker_%", np.nan),
                    }

        for firm in firms:
            firm_dir = ea_root / firm
            if not firm_dir.exists():
                continue
            mq5_files = sorted(firm_dir.glob("*.mq5"))
            for mq5 in mq5_files:
                resolved = mq5.resolve()
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)

                rel_key = f"{firm}/{mq5.name}"
                meta = manifest_map.get(rel_key, {})
                src_strat, gate, detected_tf = _extract_mq5_metadata(mq5, default_tf=tf_req)
                tf_final = (meta.get("timeframe") or detected_tf or tf_req).upper()
                if tf_final not in [t.upper() for t in timeframes]:
                    continue

                source_strategy = meta.get("source_strategy") or src_strat or ""
                py_run_label = f"{source_strategy}__{gate}" if (source_strategy and gate) else ""
                jobs.append({
                    "timeframe": tf_final,
                    "firm": firm,
                    "ea_name": mq5.stem,
                    "mq5_path": mq5,
                    "deposit": float(FIRM_DEPOSITS.get(firm, DEFAULT_DEPOSIT)),
                    "source_strategy": source_strategy,
                    "gate": gate or "HURST_GK_CAP",
                    "py_run_label": py_run_label,
                    "session": meta.get("session", ""),
                })

    if not jobs:
        raise RuntimeError(
            f"No .mq5 EAs discovered for timeframes={timeframes}, firms={firms}. "
            f"Check EA_ROOT_BY_TF={EA_ROOT_BY_TF}."
        )
    return jobs


def compile_ea(mt5_dir: Path, mt5_data: Path, timeframe: str, firm: str, src_mq5: Path) -> str:
    dst_dir = mt5_data / "MQL5" / "Experts" / "GoldRegime_X" / timeframe / firm
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_mq5 = dst_dir / src_mq5.name
    shutil.copy2(src_mq5, dst_mq5)

    log_path = dst_mq5.with_suffix(".log")
    if log_path.exists():
        log_path.unlink()

    cmd = [str(mt5_dir / "metaeditor64.exe"), f"/compile:{dst_mq5}", f"/log:{log_path}"]
    subprocess.run(cmd, check=False)

    if not log_path.exists():
        raise RuntimeError(f"MetaEditor produced no compile log for {src_mq5.name}")

    raw = log_path.read_bytes()
    text = raw.decode("utf-16-le", errors="replace") if b"\x00" in raw[:200] else raw.decode("utf-8", errors="replace")
    if "0 errors" not in text.lower():
        raise RuntimeError(f"Compilation failed for {src_mq5.name}:\n{text}")

    return f"GoldRegime_X\\{timeframe}\\{firm}\\{src_mq5.stem}.ex5"


def run_headless_tester(
    mt5_dir: Path,
    mt5_data: Path,
    ex5_rel: str,
    symbol: str,
    period: str,
    from_date: str,
    to_date: str,
    deposit: float,
    leverage: int,
    model: int,
    report_rel_stem: str,
) -> Path:
    (mt5_data / report_rel_stem).parent.mkdir(parents=True, exist_ok=True)

    ini_path = BATCH_OUT_DIR / "_headless_mt5_test.ini"
    ini_path.parent.mkdir(parents=True, exist_ok=True)
    ini_text = "\n".join([
        "[Tester]",
        f"Expert={ex5_rel}",
        f"Symbol={symbol}",
        f"Period={period.upper()}",
        f"Model={model}",
        f"FromDate={from_date}",
        f"ToDate={to_date}",
        f"Deposit={int(deposit)}",
        "Currency=USD",
        f"Leverage={leverage}",
        "ForwardMode=0",
        "Optimization=0",
        "Visual=0",
        f"Report={report_rel_stem}",
        "ReplaceReport=1",
        "ShutdownTerminal=1",
        "",
    ])
    ini_path.write_text(ini_text, encoding="ascii")

    for ext in (".htm", ".html", ".xml"):
        old = mt5_data / f"{report_rel_stem}{ext}"
        if old.exists():
            old.unlink()

    subprocess.run([str(mt5_dir / "terminal64.exe"), f"/config:{ini_path}"], check=False)

    for ext in (".htm", ".html", ".xml"):
        rep = mt5_data / f"{report_rel_stem}{ext}"
        if rep.exists():
            return rep

    tlogs = sorted((mt5_data / "Tester" / "logs").glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    tail_msg = ""
    if tlogs:
        raw = tlogs[0].read_bytes()
        txt = raw.decode("utf-16-le", errors="replace") if b"\x00" in raw[:200] else raw.decode("utf-8", errors="replace")
        tail_msg = "\n--- Last 10 lines of MT5 Tester Log ---\n" + "\n".join(txt.splitlines()[-10:])
    raise FileNotFoundError(f"No MT5 report generated at {mt5_data / report_rel_stem}.htm{tail_msg}")


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._in_tr = False
        self._in_cell = False
        self._cur_row: list[str] = []
        self._cur_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        t = tag.lower()
        if t == "tr":
            self._in_tr = True
            self._cur_row = []
        elif t in ("td", "th") and self._in_tr:
            self._in_cell = True
            self._cur_cell = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cur_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._in_cell:
            self._cur_row.append("".join(self._cur_cell).strip())
            self._in_cell = False
        elif t == "tr" and self._in_tr:
            if any(c for c in self._cur_row):
                self.rows.append(self._cur_row)
            self._in_tr = False


def _read_report_rows(report_path: Path) -> list[list[str]]:
    if report_path.suffix.lower() in (".xlsx", ".xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(report_path, data_only=True, read_only=True)
        ws = wb.active
        rows = [[("" if v is None else str(v).strip()) for v in r] for r in ws.iter_rows(values_only=True)]
        wb.close()
        return [r for r in rows if any(r)]

    raw = report_path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw[:200]:
        html = raw.decode("utf-16", errors="replace")
    else:
        html = raw.decode("utf-8", errors="replace")
    parser = _TableParser()
    parser.feed(html)
    return parser.rows


def _to_float(s: str) -> float:
    cleaned = re.sub(r"[^0-9.\-+eE]", "", str(s).replace(" ", ""))
    return float(cleaned) if cleaned else 0.0


def _extract_summary_stats(rows: list[list[str]]) -> dict:
    stats = {
        "history_quality": "",
        "net_profit": np.nan,
        "profit_factor": np.nan,
        "recovery_factor": np.nan,
        "eq_dd_usd": np.nan,
        "eq_dd_pct": np.nan,
        "win_rate_pct": np.nan,
    }
    for r in rows:
        vals = [c.strip() for c in r if c.strip()]
        if vals == ["Orders"] or vals == ["Deals"]:
            break
        for j, cell in enumerate(vals[:-1]):
            nxt = vals[j + 1]
            c_low = cell.lower()
            if c_low == "history quality:":
                stats["history_quality"] = nxt
            elif c_low == "total net profit:":
                stats["net_profit"] = _to_float(nxt)
            elif c_low == "profit factor:":
                stats["profit_factor"] = _to_float(nxt)
            elif c_low == "recovery factor:":
                stats["recovery_factor"] = _to_float(nxt)
            elif c_low == "equity drawdown maximal:":
                m = re.search(r"([0-9.\s]+)\s*\(([0-9.]+)%\)", nxt)
                if m:
                    stats["eq_dd_usd"] = _to_float(m.group(1))
                    stats["eq_dd_pct"] = float(m.group(2))
            elif c_low.startswith("profit trades"):
                m = re.search(r"\(([0-9.]+)%\)", nxt)
                if m:
                    stats["win_rate_pct"] = float(m.group(1))
    return stats


def parse_mt5_report(report_path: Path, broker_utc_offset_h: float, timeframe: str = "M5") -> tuple[dict, pd.DataFrame]:
    rows = _read_report_rows(report_path)
    summary = _extract_summary_stats(rows)

    deals_idx = None
    for i, r in enumerate(rows):
        if [c for c in r if c] == ["Deals"]:
            deals_idx = i
            break
    if deals_idx is None:
        return summary, pd.DataFrame()

    header = rows[deals_idx + 1]
    col = {name.strip(): j for j, name in enumerate(header) if name.strip()}
    if not all(req in col for req in ("Time", "Type", "Direction", "Volume", "Price", "Profit", "Comment")):
        return summary, pd.DataFrame()

    deals = []
    for r in rows[deals_idx + 2:]:
        if len(r) <= max(col["Time"], col["Direction"]):
            continue
        direction = r[col["Direction"]].strip().lower()
        if direction not in ("in", "out"):
            continue
        ts = pd.to_datetime(r[col["Time"]].strip(), format="%Y.%m.%d %H:%M:%S", errors="coerce")
        if pd.isna(ts):
            continue
        deals.append({
            "time_utc": ts.tz_localize("UTC") - pd.Timedelta(hours=broker_utc_offset_h),
            "type": r[col["Type"]].strip().upper(),
            "direction": direction,
            "volume": _to_float(r[col["Volume"]]),
            "price": _to_float(r[col["Price"]]),
            "commission": _to_float(r[col["Commission"]]) if "Commission" in col and col["Commission"] < len(r) else 0.0,
            "swap": _to_float(r[col["Swap"]]) if "Swap" in col and col["Swap"] < len(r) else 0.0,
            "profit": _to_float(r[col["Profit"]]),
            "balance": _to_float(r[col["Balance"]]) if "Balance" in col and col["Balance"] < len(r) else np.nan,
            "comment": r[col["Comment"]].strip() if col["Comment"] < len(r) else "",
        })

    df_deals = pd.DataFrame(deals)
    if df_deals.empty:
        return summary, pd.DataFrame()

    ins = df_deals[df_deals["direction"] == "in"].reset_index(drop=True)
    outs = df_deals[df_deals["direction"] == "out"].reset_index(drop=True)
    n = min(len(ins), len(outs))
    ins, outs = ins.iloc[:n], outs.iloc[:n]

    trades = pd.DataFrame({
        "mt5_entry_utc": ins["time_utc"],
        "mt5_exit_utc": outs["time_utc"],
        "mt5_side": ins["type"].map({"BUY": "LONG", "SELL": "SHORT"}).fillna(ins["type"]),
        "mt5_lots": ins["volume"],
        "mt5_entry_px": ins["price"],
        "mt5_exit_px": outs["price"],
        "mt5_net_pnl": outs["profit"] + outs["commission"] + outs["swap"],
        "mt5_bal_after": outs["balance"],
        "mt5_in_comment": ins["comment"],
        "mt5_out_comment": outs["comment"],
        "sleeve_tf": timeframe.upper(),
    })
    hold_sec = (trades["mt5_exit_utc"] - trades["mt5_entry_utc"]).dt.total_seconds()
    time_exit_thresh = 3590 if timeframe.upper() == "M5" else 10790

    def _classify(row, hs: float) -> str:
        if "heartbeat" in row["mt5_in_comment"].lower():
            return "HEARTBEAT"
        oc = row["mt5_out_comment"].lower()
        if oc.startswith("tp "):
            return "TP"
        if oc.startswith("sl "):
            return "BE_OR_TSL" if row["mt5_net_pnl"] >= 0 else "SL"
        if hs >= time_exit_thresh:
            return "TIME"
        return "FLATTEN"

    trades["mt5_exit_reason"] = [_classify(trades.iloc[i], hold_sec.iloc[i]) for i in range(len(trades))]
    return summary, trades


def _calc_funded_max_gap(trades_df: pd.DataFrame, funded_date) -> int:
    if funded_date is None or trades_df.empty:
        return 0
    sub = trades_df[trades_df["mt5_entry_utc"].dt.date >= funded_date]
    if len(sub) < 2:
        return 0
    dates = sorted(sub["mt5_entry_utc"].dt.date.unique())
    return max(((dates[i] - dates[i - 1]).days for i in range(1, len(dates))), default=0)


def _compute_ret_frac(df: pd.DataFrame, fallback_cap: float) -> pd.Series:
    if "ret_frac" in df.columns and df["ret_frac"].notna().all():
        return pd.to_numeric(df["ret_frac"], errors="coerce").fillna(0.0)
    mt5_init = fallback_cap
    if not df.empty and pd.notna(df["mt5_bal_after"].iloc[0]):
        cand = float(df["mt5_bal_after"].iloc[0] - df["mt5_net_pnl"].iloc[0])
        if cand > 0:
            mt5_init = cand
    prev_bal = (df["mt5_bal_after"] - df["mt5_net_pnl"]).replace(0.0, mt5_init).fillna(mt5_init)
    return df["mt5_net_pnl"] / prev_bal


def merge_m5_m15_trades(
    m5_trades: pd.DataFrame,
    m15_trades: pd.DataFrame,
    init_cap: float,
    m5_scale: float = 0.50,
    m15_scale: float = 0.50,
) -> tuple[pd.DataFrame, dict]:
    a = m5_trades.copy()
    b = m15_trades.copy()
    a["ret_frac"] = _compute_ret_frac(a, init_cap) * float(m5_scale)
    b["ret_frac"] = _compute_ret_frac(b, init_cap) * float(m15_scale)
    a["sleeve_tf"] = "M5"
    b["sleeve_tf"] = "M15"

    overlap_cnt = 0
    if not a.empty and not b.empty:
        a_s = a["mt5_entry_utc"].to_numpy()
        a_e = a["mt5_exit_utc"].to_numpy()
        b_s = b["mt5_entry_utc"].to_numpy()
        b_e = b["mt5_exit_utc"].to_numpy()
        for i in range(len(a_s)):
            if np.any((b_s < a_e[i]) & (b_e > a_s[i])):
                overlap_cnt += 1

    combined = pd.concat([a, b], ignore_index=True)
    combined = combined.sort_values(["mt5_exit_utc", "mt5_entry_utc"]).reset_index(drop=True)
    meta = {
        "m5_trades": len(a),
        "m15_trades": len(b),
        "combined_trades": len(combined),
        "overlap_trades": overlap_cnt,
    }
    return combined, meta


def evaluate_ftmo_objectives(
    trades_df: pd.DataFrame,
    ea_name: str,
    init_cap: float = 10_000.0,
    mode: str = "1STEP",
    timeframe: str = "M5",
    min_payout_net_usd: float = FTMO_MIN_PAYOUT_NET_USD,
) -> dict:
    plan_label = f"FTMO_{mode}_{int(init_cap // 1000)}K"
    if trades_df.empty:
        return {"Timeframe": timeframe, "Firm": "FTMO", "Plan": plan_label, "EA_Name": ea_name, "Verdict": "NO_TRADES"}

    df = trades_df.copy().sort_values("mt5_exit_utc").reset_index(drop=True)
    df["ret_frac"] = _compute_ret_frac(df, init_cap)
    df["entry_day"] = df["mt5_entry_utc"].dt.tz_convert("Europe/Prague").dt.date
    df["exit_day"] = df["mt5_exit_utc"].dt.tz_convert("Europe/Prague").dt.date

    start_date = df["entry_day"].iloc[0]
    end_date = df["exit_day"].iloc[-1]
    dll_amt = init_cap * (0.03 if mode == "1STEP" else 0.05)
    mll_amt = init_cap * 0.10
    split = 0.90 if mode == "1STEP" else 0.80

    phase = "P1"
    bal = init_cap
    day_start_bal = init_cap
    eod_high_bal = init_cap
    mll_floor = init_cap - mll_amt
    cur_day = None
    phase_trading_days: set = set()
    phase_day_pnl: dict = {}

    funded_start_date = None
    cycle_start_date = None
    cycle_day_pnl: dict = {}
    first_payout_date = None
    first_payout_net = 0.0
    payouts: list[tuple] = []
    breached = False
    breach_reason = ""
    max_dll_used = 0.0
    max_mll_used = 0.0

    def _reset_phase(new_phase: str) -> None:
        nonlocal phase, bal, day_start_bal, eod_high_bal, mll_floor
        nonlocal phase_trading_days, phase_day_pnl, cycle_start_date, cycle_day_pnl
        phase = new_phase
        bal = init_cap
        day_start_bal = init_cap
        eod_high_bal = init_cap
        mll_floor = init_cap - mll_amt
        phase_trading_days = set()
        phase_day_pnl = {}
        cycle_start_date = None
        cycle_day_pnl = {}

    def _try_funded_payout(as_of_day) -> None:
        nonlocal bal, eod_high_bal, mll_floor, cycle_start_date, cycle_day_pnl
        nonlocal first_payout_date, first_payout_net
        if phase != "FUNDED" or cycle_start_date is None:
            return
        if (as_of_day - cycle_start_date).days < 14:
            return
        cyc_profit = bal - init_cap
        if cyc_profit * split < min_payout_net_usd:
            return
        best_d = max(cycle_day_pnl.values()) if cycle_day_pnl else 0.0
        cons_ok = True if mode == "2STEP" else (best_d <= 0.50 * cyc_profit + 1e-9)
        if not cons_ok:
            return
        net_pay = round(cyc_profit * split, 2)
        payouts.append((as_of_day, net_pay, round(cyc_profit, 2)))
        if first_payout_date is None:
            first_payout_date = as_of_day
            first_payout_net = net_pay
        bal = init_cap
        eod_high_bal = init_cap
        mll_floor = init_cap - mll_amt
        cycle_start_date = None
        cycle_day_pnl = {}

    for _, row in df.iterrows():
        d_in = row["entry_day"]
        d_out = row["exit_day"]

        if cur_day is not None and d_out > cur_day:
            _try_funded_payout(cur_day)
            if mode == "1STEP":
                if bal > eod_high_bal:
                    eod_high_bal = bal
                mll_floor = max(mll_floor, eod_high_bal - mll_amt)
            day_start_bal = bal

        cur_day = d_out
        if phase == "FUNDED" and cycle_start_date is None:
            cycle_start_date = d_in

        pnl = bal * float(row["ret_frac"])
        bal += pnl
        phase_trading_days.add(d_in)
        phase_day_pnl[d_out] = phase_day_pnl.get(d_out, 0.0) + pnl
        if phase == "FUNDED":
            cycle_day_pnl[d_out] = cycle_day_pnl.get(d_out, 0.0) + pnl

        day_loss = max(0.0, day_start_bal - bal)
        max_dll_used = max(max_dll_used, (day_loss / dll_amt) * 100.0)
        if mode == "1STEP":
            max_mll_used = max(max_mll_used, max(0.0, (eod_high_bal - bal) / mll_amt * 100.0))
        else:
            max_mll_used = max(max_mll_used, max(0.0, (init_cap - bal) / mll_amt * 100.0))

        if day_loss >= dll_amt - 1e-6:
            breached, breach_reason = True, f"DLL_{int(dll_amt / init_cap * 100)}% ({phase} {d_out})"
            break
        if bal <= mll_floor + 1e-6:
            breached, breach_reason = True, f"MLL_10% ({phase} {d_out})"
            break

        if phase == "P1":
            prof = bal - init_cap
            if prof >= init_cap * 0.10 - 1e-6:
                if mode == "1STEP":
                    best_d = max(phase_day_pnl.values()) if phase_day_pnl else 0.0
                    if best_d <= 0.50 * prof + 1e-9:
                        funded_start_date = d_out
                        _reset_phase("FUNDED")
                else:
                    if len(phase_trading_days) >= 4:
                        _reset_phase("P2")
        elif phase == "P2":
            prof = bal - init_cap
            if prof >= init_cap * 0.05 - 1e-6 and len(phase_trading_days) >= 4:
                funded_start_date = d_out
                _reset_phase("FUNDED")

    if not breached:
        _try_funded_payout(end_date)

    funded_gap = _calc_funded_max_gap(df, funded_start_date)
    yr1_cutoff = start_date + pd.Timedelta(days=365)
    yr1_net = round(sum(p[1] for p in payouts if p[0] <= yr1_cutoff), 2)
    tot_net = round(sum(p[1] for p in payouts), 2)

    if breached:
        verdict = f"FAIL ({breach_reason})"
        keep_note = "Breached (Account Closed)"
    elif payouts:
        verdict = "PASS & PAID"
        inact_warn = f" | WARN: {funded_gap}d gap>30d" if funded_gap > 30 else ""
        if mode == "1STEP":
            keep_note = f"Kept from {funded_start_date} (Unlimited; MLL resets on pay; >=1 trd/30d{inact_warn})"
        else:
            keep_note = f"Kept from {funded_start_date} (Unlimited; Static 10% floor; +EUR89 ref; >=1 trd/30d{inact_warn})"
    elif funded_start_date:
        verdict = "FUNDED (AWAITING 1ST PAY)"
        keep_note = f"Kept from {funded_start_date} (Unlimited; >=1 trd/30d)"
    else:
        verdict = f"IN_{phase} (NOT YET PASSED)"
        keep_note = "Not yet funded"

    return {
        "Timeframe": timeframe, "Firm": "FTMO", "Plan": plan_label, "EA_Name": ea_name, "Verdict": verdict,
        "Funded_Date": str(funded_start_date) if funded_start_date else "-",
        "Days_to_Funded": (funded_start_date - start_date).days if funded_start_date else "-",
        "1st_Pay_Date": str(first_payout_date) if first_payout_date else "-",
        "Days_to_1stPay": (first_payout_date - start_date).days if first_payout_date else "-",
        "1st_Pay_$": first_payout_net, "Yr1_Pay_$": yr1_net, "Total_Pay_$": tot_net,
        "N_Payouts": len(payouts), "Max_DLL_%": round(max_dll_used, 1), "Max_MLL_%": round(max_mll_used, 1),
        "Keep_Funded_Status": keep_note,
    }


def evaluate_ftmo_instant_objectives(
    trades_df: pd.DataFrame,
    ea_name: str,
    init_cap: float = 10_000.0,
    timeframe: str = "M5",
    min_payout_net_usd: float = FTMO_MIN_PAYOUT_NET_USD,
    keep_buffer_pct: float = FTMO_INSTANT_KEEP_BUFFER_PCT,
) -> dict:
    plan_label = f"FTMO_INSTANT_{int(init_cap // 1000)}K"
    if trades_df.empty:
        return {"Timeframe": timeframe, "Firm": "FTMO", "Plan": plan_label, "EA_Name": ea_name, "Verdict": "NO_TRADES"}

    df = trades_df.copy().sort_values("mt5_exit_utc").reset_index(drop=True)
    df["ret_frac"] = _compute_ret_frac(df, init_cap)
    df["entry_day"] = df["mt5_entry_utc"].dt.tz_convert("Europe/Prague").dt.date
    df["exit_day"] = df["mt5_exit_utc"].dt.tz_convert("Europe/Prague").dt.date

    start_date = df["entry_day"].iloc[0]
    end_date = df["exit_day"].iloc[-1]
    dll_amt = init_cap * 0.03
    mll_amt = init_cap * 0.10
    keep_buf_amt = init_cap * (keep_buffer_pct / 100.0)
    split = 0.90

    bal = init_cap
    day_start_bal = init_cap
    peak_closed_bal = init_cap
    mll_floor = init_cap - mll_amt
    cur_day = None
    cycle_start_date = start_date
    cycle_profit_total = 0.0
    cycle_day_pnl: dict = {}

    first_payout_date = None
    first_payout_net = 0.0
    payouts: list[tuple] = []
    breached = False
    breach_reason = ""
    max_dll_used = 0.0
    max_mll_used = 0.0

    def _try_payout(as_of_day) -> None:
        nonlocal bal, cycle_start_date, cycle_profit_total, cycle_day_pnl
        nonlocal first_payout_date, first_payout_net
        if cycle_start_date is None or (as_of_day - cycle_start_date).days < 14:
            return
        if cycle_profit_total <= 0:
            return
        best_d = max(cycle_day_pnl.values()) if cycle_day_pnl else 0.0
        if best_d > 0.30 * cycle_profit_total + 1e-9:
            return
        safe_floor = mll_floor + keep_buf_amt
        withdrawable_gross = min(cycle_profit_total, max(0.0, bal - safe_floor))
        if withdrawable_gross * split < min_payout_net_usd:
            return
        net_pay = round(withdrawable_gross * split, 2)
        bal -= withdrawable_gross
        payouts.append((as_of_day, net_pay, round(withdrawable_gross, 2)))
        if first_payout_date is None:
            first_payout_date = as_of_day
            first_payout_net = net_pay
        cycle_start_date = None
        cycle_profit_total = 0.0
        cycle_day_pnl = {}

    for _, row in df.iterrows():
        d_in = row["entry_day"]
        d_out = row["exit_day"]

        if cur_day is not None and d_out > cur_day:
            _try_payout(cur_day)
            day_start_bal = bal

        cur_day = d_out
        if cycle_start_date is None:
            cycle_start_date = d_in

        pnl = bal * float(row["ret_frac"])
        bal += pnl
        cycle_profit_total += pnl
        cycle_day_pnl[d_out] = cycle_day_pnl.get(d_out, 0.0) + pnl

        if bal > peak_closed_bal:
            peak_closed_bal = bal
            mll_floor = max(mll_floor, peak_closed_bal - mll_amt)

        day_loss = max(0.0, day_start_bal - bal)
        max_dll_used = max(max_dll_used, (day_loss / dll_amt) * 100.0)
        max_mll_used = max(max_mll_used, max(0.0, (peak_closed_bal - bal) / mll_amt * 100.0))

        if day_loss >= dll_amt - 1e-6:
            breached, breach_reason = True, f"DLL_3% (INSTANT {d_out})"
            break
        if bal <= mll_floor + 1e-6:
            breached, breach_reason = True, f"MLL_10%_RT_TRAIL ({d_out})"
            break

    if not breached:
        _try_payout(end_date)

    funded_gap = _calc_funded_max_gap(df, start_date)
    yr1_cutoff = start_date + pd.Timedelta(days=365)
    yr1_net = round(sum(p[1] for p in payouts if p[0] <= yr1_cutoff), 2)
    tot_net = round(sum(p[1] for p in payouts), 2)
    fee_lbl = "EUR169" if init_cap <= 5_000 else "EUR339"

    if breached:
        verdict = f"FAIL ({breach_reason})"
        keep_note = f"Breached after {len(payouts)} pay (${tot_net:,.0f}); MLL never resets on pay"
    elif payouts:
        verdict = "PASS & PAID"
        inact_warn = f" | WARN: {funded_gap}d gap>30d" if funded_gap > 30 else ""
        keep_note = (
            f"Instant Day 1 ({fee_lbl}); Kept {keep_buffer_pct:.0f}% buf above RT-MLL "
            f"(Floor=${mll_floor:,.0f}, Bal=${bal:,.0f}{inact_warn})"
        )
    else:
        verdict = "ACTIVE (AWAITING PAY)"
        keep_note = f"Instant Day 1 ({fee_lbl}); Floor=${mll_floor:,.0f}, Bal=${bal:,.0f}"

    return {
        "Timeframe": timeframe, "Firm": "FTMO", "Plan": plan_label, "EA_Name": ea_name, "Verdict": verdict,
        "Funded_Date": f"{start_date} (D1)", "Days_to_Funded": 0,
        "1st_Pay_Date": str(first_payout_date) if first_payout_date else "-",
        "Days_to_1stPay": (first_payout_date - start_date).days if first_payout_date else "-",
        "1st_Pay_$": first_payout_net, "Yr1_Pay_$": yr1_net, "Total_Pay_$": tot_net,
        "N_Payouts": len(payouts), "Max_DLL_%": round(max_dll_used, 1), "Max_MLL_%": round(max_mll_used, 1),
        "Keep_Funded_Status": keep_note,
    }


def evaluate_labs001_objectives(
    trades_df: pd.DataFrame,
    ea_name: str,
    init_cap: float = 100_000.0,
    timeframe: str = "M5",
) -> dict:
    plan_label = f"FP_LABS001_{int(init_cap // 1000)}K"
    if trades_df.empty:
        return {"Timeframe": timeframe, "Firm": "FundingPips_Labs001", "Plan": plan_label, "EA_Name": ea_name, "Verdict": "NO_TRADES"}

    df = trades_df.copy().sort_values("mt5_exit_utc").reset_index(drop=True)
    df["ret_frac"] = _compute_ret_frac(df, init_cap)
    df["entry_day"] = (df["mt5_entry_utc"] + pd.Timedelta(hours=3)).dt.date
    df["exit_day"] = (df["mt5_exit_utc"] + pd.Timedelta(hours=3)).dt.date

    start_date = df["entry_day"].iloc[0]
    mll_amt = init_cap * 0.03
    eval_target = init_cap * 0.05
    unlock_bal = init_cap * 1.03

    phase = "EVAL"
    bal = init_cap
    day_start_bal = init_cap
    eod_high_bal = init_cap
    mll_floor = init_cap - mll_amt
    floor_lock_date = None
    cur_day = None
    cur_day_pnl = 0.0

    eval_pass_date = None
    first_payout_date = None
    first_payout_net = 0.0
    payouts: list[tuple] = []
    breached = False
    breach_reason = ""
    max_dll_used = 0.0
    max_mll_used = 0.0

    def _eod_process(day_obj) -> None:
        nonlocal bal, eod_high_bal, mll_floor, floor_lock_date
        nonlocal first_payout_date, first_payout_net, day_start_bal, cur_day_pnl
        if bal > eod_high_bal:
            eod_high_bal = bal
        new_floor = min(init_cap, eod_high_bal - mll_amt)
        if new_floor > mll_floor:
            mll_floor = new_floor
        if phase == "MASTER" and floor_lock_date is None and mll_floor >= init_cap - 1e-6:
            floor_lock_date = day_obj

        if phase == "MASTER" and bal >= unlock_bal - 1e-6 and cur_day_pnl >= 200.0 - 1e-6:
            req_gross = min(1000.0, bal - init_cap)
            net_pay = round(req_gross * 0.85, 2)
            bal -= req_gross
            payouts.append((day_obj, net_pay, round(req_gross, 2)))
            if first_payout_date is None:
                first_payout_date = day_obj
                first_payout_net = net_pay

        day_start_bal = bal
        cur_day_pnl = 0.0

    for _, row in df.iterrows():
        d_out = row["exit_day"]
        if cur_day is not None and d_out > cur_day:
            _eod_process(cur_day)
        cur_day = d_out

        pnl = bal * float(row["ret_frac"])
        bal += pnl
        cur_day_pnl += pnl

        dll_amt = day_start_bal * 0.01
        day_loss = max(0.0, day_start_bal - bal)
        max_dll_used = max(max_dll_used, (day_loss / dll_amt) * 100.0)
        mll_room = max(eod_high_bal - mll_floor, 1e-6)
        max_mll_used = max(max_mll_used, max(0.0, (eod_high_bal - bal) / mll_room * 100.0))

        if day_loss >= dll_amt - 1e-6:
            breached, breach_reason = True, f"DLL_1% ({phase} {d_out})"
            break
        if bal <= mll_floor + 1e-6:
            breached, breach_reason = True, f"MLL_3%_EOD ({phase} {d_out})"
            break

        if phase == "EVAL" and (bal - init_cap) >= eval_target - 1e-6:
            eval_pass_date = d_out
            phase = "MASTER"
            bal = init_cap
            day_start_bal = init_cap
            eod_high_bal = init_cap
            mll_floor = init_cap - mll_amt
            cur_day_pnl = 0.0

    if not breached and cur_day is not None:
        _eod_process(cur_day)

    funded_gap = _calc_funded_max_gap(df, eval_pass_date)
    yr1_cutoff = start_date + pd.Timedelta(days=365)
    yr1_net = round(sum(p[1] for p in payouts if p[0] <= yr1_cutoff), 2)
    tot_net = round(sum(p[1] for p in payouts), 2)

    if breached:
        verdict = f"FAIL ({breach_reason})"
        keep_note = "Breached (Resettable 7% off within 7d)"
    elif payouts:
        verdict = "PASS & PAID"
        inact_warn = f" | WARN: {funded_gap}d gap>30d" if funded_gap > 30 else ""
        keep_note = f"Master {eval_pass_date}; $100K floor locked {floor_lock_date} (>=1 trd/30d; no O/N{inact_warn})"
    elif eval_pass_date:
        verdict = "MASTER (BUILDING TO +3%)"
        lock_txt = f"Floor locked {floor_lock_date}" if floor_lock_date else "Floor still trailing (<+3%)"
        keep_note = f"Master {eval_pass_date}; {lock_txt} (>=1 trd/30d; no O/N)"
    else:
        verdict = "IN_EVAL (NOT YET PASSED)"
        keep_note = "Not yet funded"

    return {
        "Timeframe": timeframe, "Firm": "FundingPips_Labs001", "Plan": plan_label, "EA_Name": ea_name, "Verdict": verdict,
        "Funded_Date": str(eval_pass_date) if eval_pass_date else "-",
        "Days_to_Funded": (eval_pass_date - start_date).days if eval_pass_date else "-",
        "1st_Pay_Date": str(first_payout_date) if first_payout_date else "-",
        "Days_to_1stPay": (first_payout_date - start_date).days if first_payout_date else "-",
        "1st_Pay_$": first_payout_net, "Yr1_Pay_$": yr1_net, "Total_Pay_$": tot_net,
        "N_Payouts": len(payouts), "Max_DLL_%": round(max_dll_used, 1), "Max_MLL_%": round(max_mll_used, 1),
        "Keep_Funded_Status": keep_note,
    }


def evaluate_fp_zero_objectives(
    trades_df: pd.DataFrame,
    ea_name: str,
    init_cap: float = 10_000.0,
    timeframe: str = "M5",
) -> dict:
    plan_label = f"FP_ZERO_{int(init_cap // 1000)}K"
    if trades_df.empty:
        return {"Timeframe": timeframe, "Firm": "FundingPips_Zero", "Plan": plan_label, "EA_Name": ea_name, "Verdict": "NO_TRADES"}

    df = trades_df.copy().sort_values("mt5_exit_utc").reset_index(drop=True)
    df["ret_frac"] = _compute_ret_frac(df, init_cap)
    df["entry_day"] = (df["mt5_entry_utc"] + pd.Timedelta(hours=3)).dt.date
    df["exit_day"] = (df["mt5_exit_utc"] + pd.Timedelta(hours=3)).dt.date

    start_date = df["entry_day"].iloc[0]
    end_date = df["exit_day"].iloc[-1]
    mll_amt = init_cap * 0.05
    cushion_bal = init_cap * 1.03
    min_req_gross = init_cap * 0.01
    prof_day_thresh = init_cap * 0.0025
    max_trade_loss = init_cap * 0.01

    bal = init_cap
    day_start_bal = init_cap
    peak_bal = init_cap
    mll_floor = init_cap - mll_amt
    floor_lock_date = None
    cur_day = None
    day_pnl_map: dict = {}
    cum_profit = 0.0
    max_win_trade = 0.0
    max_loss_trade = 0.0

    last_payout_day = start_date
    first_payout_date = None
    first_payout_net = 0.0
    payouts: list[tuple] = []
    breached = False
    breach_reason = ""
    max_dll_used = 0.0
    max_mll_used = 0.0

    def _try_payout(as_of_day) -> None:
        nonlocal bal, last_payout_day, first_payout_date, first_payout_net
        if (as_of_day - last_payout_day).days < 14:
            return
        withdrawable_gross = bal - cushion_bal
        if withdrawable_gross < min_req_gross - 1e-6:
            return
        best_day = max(day_pnl_map.values()) if day_pnl_map else 0.0
        if cum_profit <= 0 or (best_day / cum_profit) > 0.15 + 1e-9:
            return
        win_start = as_of_day - pd.Timedelta(days=30)
        n_prof_30d = sum(1 for d, p in day_pnl_map.items() if win_start < d <= as_of_day and p >= prof_day_thresh - 1e-6)
        if n_prof_30d < 7:
            return
        if max_loss_trade > max_win_trade + 1e-6:
            return

        net_pay = round(withdrawable_gross * 0.95, 2)
        bal -= withdrawable_gross
        payouts.append((as_of_day, net_pay, round(withdrawable_gross, 2)))
        last_payout_day = as_of_day
        if first_payout_date is None:
            first_payout_date = as_of_day
            first_payout_net = net_pay

    for _, row in df.iterrows():
        d_out = row["exit_day"]
        if cur_day is not None and d_out > cur_day:
            _try_payout(cur_day)
            day_start_bal = bal
        cur_day = d_out

        pnl = bal * float(row["ret_frac"])
        bal += pnl
        cum_profit += pnl
        day_pnl_map[d_out] = day_pnl_map.get(d_out, 0.0) + pnl

        if pnl > max_win_trade:
            max_win_trade = pnl
        if pnl < 0 and abs(pnl) > max_loss_trade:
            max_loss_trade = abs(pnl)

        if bal > peak_bal:
            peak_bal = bal
            new_floor = min(init_cap, peak_bal - mll_amt)
            if new_floor > mll_floor:
                mll_floor = new_floor
            if floor_lock_date is None and mll_floor >= init_cap - 1e-6:
                floor_lock_date = d_out

        dll_amt = day_start_bal * 0.03
        day_loss = max(0.0, day_start_bal - bal)
        max_dll_used = max(max_dll_used, (day_loss / dll_amt) * 100.0)
        mll_room = max(peak_bal - mll_floor, 1e-6)
        max_mll_used = max(max_mll_used, max(0.0, (peak_bal - bal) / mll_room * 100.0))

        if pnl <= -max_trade_loss - 1e-6:
            breached, breach_reason = True, f"MAX_RISK_1% ({d_out})"
            break
        if day_loss >= dll_amt - 1e-6:
            breached, breach_reason = True, f"DLL_3% ({d_out})"
            break
        if bal <= mll_floor + 1e-6:
            breached, breach_reason = True, f"MLL_5%_TRAIL ({d_out})"
            break

    if not breached and cur_day is not None:
        _try_payout(end_date)

    funded_gap = _calc_funded_max_gap(df, start_date)
    yr1_cutoff = start_date + pd.Timedelta(days=365)
    yr1_net = round(sum(p[1] for p in payouts if p[0] <= yr1_cutoff), 2)
    tot_net = round(sum(p[1] for p in payouts), 2)

    best_day = max(day_pnl_map.values()) if day_pnl_map else 0.0
    cons_pct = round((best_day / cum_profit * 100.0), 1) if cum_profit > 0 else 999.0
    max_30d_prof = 0
    for d in sorted(day_pnl_map.keys()):
        ws = d - pd.Timedelta(days=30)
        cnt = sum(1 for dd, pp in day_pnl_map.items() if ws < dd <= d and pp >= prof_day_thresh - 1e-6)
        if cnt > max_30d_prof:
            max_30d_prof = cnt

    if breached:
        verdict = f"FAIL ({breach_reason})"
        keep_note = "Breached (Resettable 20% off within 7d)"
    elif payouts:
        verdict = "PASS & PAID"
        inact_warn = f" | WARN: {funded_gap}d gap>30d" if funded_gap > 30 else ""
        lock_txt = f"Floor locked {floor_lock_date}" if floor_lock_date else "Floor trailing"
        keep_note = f"Instant Master Day 1; {lock_txt}; Cons={cons_pct}% | Max7d/30d={max_30d_prof}{inact_warn}"
    else:
        blockers = []
        if bal < cushion_bal + min_req_gross:
            blockers.append(f"Bal<+4%(${bal:,.0f})")
        if cons_pct > 15.0:
            blockers.append(f"Cons={cons_pct}%>15%")
        if max_30d_prof < 7:
            blockers.append(f"Max7d/30d={max_30d_prof}/7")
        if max_loss_trade > max_win_trade:
            blockers.append("MaxLoss>MaxWin")
        blk_str = ", ".join(blockers) if blockers else "Gates never aligned on same 14d cycle"
        verdict = "ACTIVE (PAYOUT BLOCKED)"
        lock_txt = f"Floor locked {floor_lock_date}" if floor_lock_date else "Floor trailing"
        keep_note = f"Instant Master Day 1; {lock_txt} | Blocked: {blk_str}"

    return {
        "Timeframe": timeframe, "Firm": "FundingPips_Zero", "Plan": plan_label, "EA_Name": ea_name, "Verdict": verdict,
        "Funded_Date": f"{start_date} (D1)", "Days_to_Funded": 0,
        "1st_Pay_Date": str(first_payout_date) if first_payout_date else "-",
        "Days_to_1stPay": (first_payout_date - start_date).days if first_payout_date else "-",
        "1st_Pay_$": first_payout_net, "Yr1_Pay_$": yr1_net, "Total_Pay_$": tot_net,
        "N_Payouts": len(payouts), "Max_DLL_%": round(max_dll_used, 1), "Max_MLL_%": round(max_mll_used, 1),
        "Keep_Funded_Status": keep_note,
    }


def _evaluate_by_firm(firm: str, trades_df: pd.DataFrame, ea_name: str, deposit: float, timeframe: str) -> list[dict]:
    out = []
    if firm == "FTMO_1Step_10K":
        out.append(evaluate_ftmo_objectives(trades_df, ea_name=ea_name, init_cap=deposit, mode="1STEP", timeframe=timeframe))
    elif firm == "FTMO_2Step_10K":
        out.append(evaluate_ftmo_objectives(trades_df, ea_name=ea_name, init_cap=deposit, mode="2STEP", timeframe=timeframe))
    elif firm in ("FTMO_Instant_5K", "FTMO_Instant_10K"):
        out.append(evaluate_ftmo_instant_objectives(trades_df, ea_name=ea_name, init_cap=deposit, timeframe=timeframe))
    elif firm == "FTMO":
        for mode in ("1STEP", "2STEP"):
            out.append(evaluate_ftmo_objectives(trades_df, ea_name=ea_name, init_cap=deposit, mode=mode, timeframe=timeframe))
        for inst_cap in (5_000.0, 10_000.0):
            out.append(evaluate_ftmo_instant_objectives(trades_df, ea_name=ea_name, init_cap=inst_cap, timeframe=timeframe))
    elif firm == "FundingPips_Labs001":
        out.append(evaluate_labs001_objectives(trades_df, ea_name=ea_name, init_cap=deposit, timeframe=timeframe))
    elif firm == "FundingPips_Zero":
        out.append(evaluate_fp_zero_objectives(trades_df, ea_name=ea_name, init_cap=deposit, timeframe=timeframe))
    return out


class PythonLogIndex:
    def __init__(self, reports_dir: Path, from_date: str, to_date: str) -> None:
        self.t0 = pd.Timestamp(from_date.replace(".", "-"), tz="UTC")
        self.t1 = pd.Timestamp(to_date.replace(".", "-"), tz="UTC") + pd.Timedelta(days=1)
        self.tables_by_tf: dict[str, list[tuple[str, pd.DataFrame]]] = {"M5": [], "M15": []}

        for tf in ("M5", "M15"):
            cand_names = [
                f"{tf}_ECON_VOL_FULL_5Y_TRADE_LOG.csv",
                f"{tf}_ECON_VOL_HOLDOUT_TRADE_LOG.csv",
            ]
            if self.t0 >= pd.Timestamp("2025-12-10", tz="UTC"):
                cand_names.reverse()

            for fn in cand_names:
                p = reports_dir / fn
                if p.exists():
                    df = pd.read_csv(p, low_memory=False)
                    if "run_label" in df.columns and "dt" in df.columns:
                        df["_entry_utc"] = pd.to_datetime(df["dt"], utc=True, errors="coerce")
                        self.tables_by_tf[tf].append((fn, df))

    def total_loaded(self) -> int:
        return sum(len(v) for v in self.tables_by_tf.values())

    def get_trades(self, run_label: str, timeframe: str = "M5") -> tuple[str, pd.DataFrame]:
        if not run_label:
            return "", pd.DataFrame()
        tf = timeframe.upper()
        for fn, df in self.tables_by_tf.get(tf, []):
            sub = df[(df["run_label"].astype(str) == run_label) & (df["_entry_utc"] >= self.t0) & (df["_entry_utc"] < self.t1)]
            if not sub.empty:
                sub = sub.sort_values("_entry_utc").reset_index(drop=True)
                side_col = "trade_direction" if "trade_direction" in sub.columns else "side"
                out = pd.DataFrame({
                    "py_entry_utc": sub["_entry_utc"],
                    "py_exit_utc": pd.to_datetime(sub["exit_dt"], utc=True, errors="coerce"),
                    "py_side": sub[side_col].astype(str).str.upper(),
                    "py_lots": pd.to_numeric(sub["lots"], errors="coerce"),
                    "py_entry_px": pd.to_numeric(sub["entry_price"], errors="coerce"),
                    "py_exit_px": pd.to_numeric(sub["exit_price"], errors="coerce"),
                    "py_net_pnl": pd.to_numeric(sub["net_pnl"], errors="coerce"),
                    "py_exit_reason": sub["exit_reason"].astype(str).str.upper(),
                })
                return fn, out
        return "", pd.DataFrame()


def diff_trades(py_df: pd.DataFrame, mt5_df: pd.DataFrame, tol_minutes: int = 5) -> pd.DataFrame:
    mt5_core = mt5_df[mt5_df["mt5_exit_reason"] != "HEARTBEAT"].copy().reset_index(drop=True) if not mt5_df.empty else pd.DataFrame()
    used_mt5: set[int] = set()
    rows = []

    for _, pr in py_df.iterrows():
        best_j = None
        best_dt = pd.Timedelta(minutes=tol_minutes + 1)
        for j, mr in mt5_core.iterrows():
            if j in used_mt5:
                continue
            dt_diff = abs(mr["mt5_entry_utc"] - pr["py_entry_utc"])
            if dt_diff <= pd.Timedelta(minutes=tol_minutes) and dt_diff < best_dt:
                best_dt = dt_diff
                best_j = j

        if best_j is not None:
            used_mt5.add(best_j)
            mr = mt5_core.iloc[best_j]
            side_match = (pr["py_side"] == mr["mt5_side"])
            py_ex, mt5_ex = pr["py_exit_reason"], mr["mt5_exit_reason"]
            exit_match = (
                (py_ex == mt5_ex)
                or (mt5_ex == "BE_OR_TSL" and py_ex in ("BE", "TSL"))
                or (mt5_ex == "FLATTEN" and "FLAT" in py_ex)
            )
            status = "MATCH" if (side_match and exit_match) else ("SIDE_MISMATCH" if not side_match else "EXIT_MISMATCH")
            rows.append({
                "status": status,
                "py_entry_utc": pr["py_entry_utc"], "mt5_entry_utc": mr["mt5_entry_utc"],
                "entry_dt_diff_min": round((mr["mt5_entry_utc"] - pr["py_entry_utc"]).total_seconds() / 60.0, 2),
                "py_side": pr["py_side"], "mt5_side": mr["mt5_side"],
                "py_entry_px": pr["py_entry_px"], "mt5_entry_px": mr["mt5_entry_px"],
                "entry_px_diff": round(mr["mt5_entry_px"] - pr["py_entry_px"], 2),
                "py_exit_reason": py_ex, "mt5_exit_reason": mt5_ex,
                "py_pnl_per_001": round(pr["py_net_pnl"] / max(pr["py_lots"] / 0.01, 1e-6), 2),
                "mt5_pnl_per_001": round(mr["mt5_net_pnl"] / max(mr["mt5_lots"] / 0.01, 1e-6), 2),
            })
        else:
            rows.append({
                "status": "PYTHON_ONLY",
                "py_entry_utc": pr["py_entry_utc"], "mt5_entry_utc": pd.NaT, "entry_dt_diff_min": np.nan,
                "py_side": pr["py_side"], "mt5_side": "",
                "py_entry_px": pr["py_entry_px"], "mt5_entry_px": np.nan, "entry_px_diff": np.nan,
                "py_exit_reason": pr["py_exit_reason"], "mt5_exit_reason": "",
                "py_pnl_per_001": round(pr["py_net_pnl"] / max(pr["py_lots"] / 0.01, 1e-6), 2),
                "mt5_pnl_per_001": np.nan,
            })

    for j, mr in mt5_core.iterrows():
        if j not in used_mt5:
            rows.append({
                "status": "MT5_ONLY",
                "py_entry_utc": pd.NaT, "mt5_entry_utc": mr["mt5_entry_utc"], "entry_dt_diff_min": np.nan,
                "py_side": "", "mt5_side": mr["mt5_side"],
                "py_entry_px": np.nan, "mt5_entry_px": mr["mt5_entry_px"], "entry_px_diff": np.nan,
                "py_exit_reason": "", "mt5_exit_reason": mr["mt5_exit_reason"],
                "py_pnl_per_001": np.nan,
                "mt5_pnl_per_001": round(mr["mt5_net_pnl"] / max(mr["mt5_lots"] / 0.01, 1e-6), 2),
            })

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["_sort_ts"] = out["py_entry_utc"].fillna(out["mt5_entry_utc"])
    return out.sort_values("_sort_ts").drop(columns=["_sort_ts"]).reset_index(drop=True)


def _calc_max_gap_days(trades_df: pd.DataFrame) -> int:
    if trades_df.empty:
        return 0
    dates = sorted(trades_df["mt5_entry_utc"].dt.date.unique())
    return max(((dates[i] - dates[i - 1]).days for i in range(1, len(dates))), default=0)


def _exit_mix_str(trades_df: pd.DataFrame) -> str:
    if trades_df.empty:
        return "-"
    core = trades_df[trades_df["mt5_exit_reason"] != "HEARTBEAT"]
    if core.empty:
        return "-"
    n = len(core)
    tp = (core["mt5_exit_reason"] == "TP").sum() / n * 100.0
    be = (core["mt5_exit_reason"] == "BE_OR_TSL").sum() / n * 100.0
    sl = (core["mt5_exit_reason"] == "SL").sum() / n * 100.0
    tm = (core["mt5_exit_reason"] == "TIME").sum() / n * 100.0
    return f"{tp:.0f}/{be:.0f}/{sl:.0f}/{tm:.0f}"


def main() -> None:
    t_start = time.time()
    BATCH_OUT_DIR.mkdir(parents=True, exist_ok=True)
    BATCH_HTM_DIR.mkdir(parents=True, exist_ok=True)
    BATCH_DIFF_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 102)
    print("GOLDREGIME_X — MULTI-TF (M5 + M15) MT5 COMPILER, TESTER, PARITY & COMBINED PROP-FIRM AUDITOR (v46)")
    print(f"Started    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Window     : {FROM_DATE} -> {TO_DATE} | Symbol: {SYMBOL} | Model: {MODEL} | Offset: UTC+{BROKER_UTC_OFFSET_HOURS:g}")
    print(f"Timeframes : {', '.join(TIMEFRAMES_TO_RUN)} | Firms: {', '.join(FIRMS_TO_RUN)}")
    print("=" * 102)

    mt5_dir = find_mt5_install_dir(MT5_INSTALL_DIR)
    mt5_data = find_mt5_data_dir(MT5_DATA_DIR)
    print(f"[MT5] Install : {mt5_dir}")
    print(f"[MT5] DataDir : {mt5_data}")

    sync_tester_news_calendar(mt5_data)

    jobs = discover_eas(BASE_DIR, TIMEFRAMES_TO_RUN, FIRMS_TO_RUN)
    tf_counts = pd.Series([j["timeframe"] for j in jobs]).value_counts().to_dict()
    print(f"[DISCOVERED] {len(jobs)} EA(s) ready: {tf_counts}\n")

    print("--- PHASE 1: COMPILING ALL EAs ---")
    compiled_jobs = []
    summary_rows = []
    prop_rows = []
    trades_store: dict[tuple[str, str], list[dict]] = {}

    for idx, job in enumerate(jobs, start=1):
        try:
            ex5_rel = compile_ea(mt5_dir, mt5_data, job["timeframe"], job["firm"], job["mq5_path"])
            job["ex5_rel"] = ex5_rel
            compiled_jobs.append(job)
            print(f"  [{idx:2d}/{len(jobs)}] [COMPILE OK] [{job['timeframe']}] {job['firm']}\\{job['ea_name']}.ex5")
        except Exception as exc:
            print(f"  [{idx:2d}/{len(jobs)}] [COMPILE FAIL] [{job['timeframe']}] {job['firm']}\\{job['ea_name']}: {exc}")
            summary_rows.append({
                "Timeframe": job["timeframe"], "Firm": job["firm"], "EA_Name": job["ea_name"],
                "Deposit_$": job["deposit"], "Status": f"COMPILE_FAIL: {str(exc)[:80]}",
            })

    if not compiled_jobs:
        raise RuntimeError("No EAs compiled successfully. Aborting batch test.")

    ensure_mt5_closed()
    py_index = PythonLogIndex(REPORTS_DIR, FROM_DATE, TO_DATE)
    print(f"\n[PYTHON LOGS] Loaded {py_index.total_loaded()} notebook trade log(s) across M5/M15 for parity diffing.")

    print("\n--- PHASE 2: HEADLESS MT5 BACKTESTING, PARITY DIFFING & SOLO PROP-FIRM AUDIT ---")
    for idx, job in enumerate(compiled_jobs, start=1):
        ea_t0 = time.time()
        tf = job["timeframe"]
        firm = job["firm"]
        ea_name = job["ea_name"]
        deposit = job["deposit"]
        tol_min = PARITY_TOLERANCE_MINUTES_BY_TF.get(tf, 5)
        print(f"\n[{idx}/{len(compiled_jobs)}] [{tf}] {firm} | {ea_name} (Deposit=${deposit:,.0f})")

        try:
            rep_rel = f"reports\\batch_{tf}_{firm}_{ea_name}"
            rep_path = run_headless_tester(
                mt5_dir=mt5_dir, mt5_data=mt5_data, ex5_rel=job["ex5_rel"],
                symbol=SYMBOL, period=tf, from_date=FROM_DATE, to_date=TO_DATE,
                deposit=deposit, leverage=LEVERAGE, model=MODEL, report_rel_stem=rep_rel,
            )

            local_htm = BATCH_HTM_DIR / f"{tf}__{firm}__{ea_name}{rep_path.suffix}"
            shutil.copy2(rep_path, local_htm)

            mt5_sum, mt5_trades = parse_mt5_report(rep_path, broker_utc_offset_h=BROKER_UTC_OFFSET_HOURS, timeframe=tf)
            hb_count = int((mt5_trades["mt5_exit_reason"] == "HEARTBEAT").sum()) if not mt5_trades.empty else 0
            core_mt5 = mt5_trades[mt5_trades["mt5_exit_reason"] != "HEARTBEAT"] if not mt5_trades.empty else pd.DataFrame()
            max_gap = _calc_max_gap_days(mt5_trades)
            exit_mix = _exit_mix_str(mt5_trades)

            py_src, py_trades = py_index.get_trades(job["py_run_label"], timeframe=tf)
            overlap_pct, exact_pct, med_px_diff = np.nan, np.nan, np.nan
            n_match, n_exmis, n_pyonly, n_mt5only = 0, 0, 0, 0
            py_n = len(py_trades)
            if not py_trades.empty and not core_mt5.empty:
                diff_df = diff_trades(py_trades, mt5_trades, tol_minutes=tol_min)
                diff_csv = BATCH_DIFF_DIR / f"{tf}__{firm}__{ea_name}__diff.csv"
                diff_df.to_csv(diff_csv, index=False)

                vc = diff_df["status"].value_counts()
                n_match = int(vc.get("MATCH", 0))
                n_exmis = int(vc.get("EXIT_MISMATCH", 0))
                n_pyonly = int(vc.get("PYTHON_ONLY", 0))
                n_mt5only = int(vc.get("MT5_ONLY", 0))
                matched = diff_df[diff_df["status"].isin(["MATCH", "EXIT_MISMATCH"])]
                overlap_pct = round(100.0 * len(matched) / max(py_n, 1), 1)
                exact_pct = round(100.0 * n_match / max(py_n, 1), 1)
                if not matched.empty:
                    med_px_diff = round(float(matched["entry_px_diff"].median()), 2)

            ea_props = _evaluate_by_firm(firm, mt5_trades, ea_name=ea_name, deposit=deposit, timeframe=tf)
            prop_rows.extend(ea_props)

            net_pnl = mt5_sum.get("net_profit", np.nan)
            ret_pct = round(100.0 * net_pnl / deposit, 2) if pd.notna(net_pnl) and deposit > 0 else np.nan
            pf = mt5_sum.get("profit_factor", np.nan)
            wr = mt5_sum.get("win_rate_pct", np.nan)
            eq_dd_pct = mt5_sum.get("eq_dd_pct", np.nan)
            rec_f = mt5_sum.get("recovery_factor", np.nan)
            hq = mt5_sum.get("history_quality", "")
            elapsed = time.time() - ea_t0

            if not mt5_trades.empty:
                trades_store.setdefault((firm, tf), []).append({
                    "ea_name": ea_name, "deposit": deposit,
                    "pf": float(pf) if pd.notna(pf) else 0.0,
                    "net_pnl": float(net_pnl) if pd.notna(net_pnl) else 0.0,
                    "trades_df": mt5_trades,
                })

            print(
                f"  -> OK ({elapsed:.1f}s) | Quality={hq} | Trades={len(core_mt5)} (Py={py_n}) | "
                f"Win={wr:.1f}% | PF={pf:.2f} | Net=${net_pnl:,.2f} ({ret_pct:+.2f}%) | "
                f"EqDD={eq_dd_pct:.2f}% | MaxGap={max_gap}d | HB={hb_count} | "
                f"Parity={overlap_pct}% (Exact={exact_pct}%, PyOnly={n_pyonly}, MT5Only={n_mt5only})"
            )
            for pr in ea_props:
                print(
                    f"     [PROP] {pr['Plan']}: {pr['Verdict']} | Funded={pr['Funded_Date']} ({pr['Days_to_Funded']}d) | "
                    f"1stPay={pr['1st_Pay_Date']} ({pr['Days_to_1stPay']}d, ${pr['1st_Pay_$']:,.2f}) | "
                    f"Yr1=${pr['Yr1_Pay_$']:,.2f} | Total=${pr['Total_Pay_$']:,.2f}"
                )

            summary_rows.append({
                "Timeframe": tf, "Firm": firm, "EA_Name": ea_name, "Deposit_$": int(deposit),
                "Hist_Qual": hq, "MT5_Trades": len(core_mt5), "Py_Trades": py_n, "Win_%": wr,
                "PF": round(pf, 2) if pd.notna(pf) else np.nan,
                "Net_PnL_$": round(net_pnl, 2) if pd.notna(net_pnl) else np.nan,
                "Return_%": ret_pct, "Max_EqDD_%": eq_dd_pct,
                "Rec_Factor": round(rec_f, 2) if pd.notna(rec_f) else np.nan,
                "MaxGap_d": max_gap, "Heartbeats": hb_count, "Exit_TP/BE/SL/Tm": exit_mix,
                "Parity_Overlap_%": overlap_pct, "Exact_Match_%": exact_pct,
                "Match_N": n_match, "ExitMis_N": n_exmis, "PyOnly_N": n_pyonly, "MT5Only_N": n_mt5only,
                "Med_PxDiff": med_px_diff, "Py_Run_Label": job["py_run_label"], "Status": "OK",
            })

        except Exception as exc:
            print(f"  -> [TEST FAIL] {exc}")
            summary_rows.append({
                "Timeframe": tf, "Firm": firm, "EA_Name": ea_name,
                "Deposit_$": int(deposit), "Status": f"TEST_FAIL: {str(exc)[:100]}",
            })

    combined_rows = []
    if RUN_COMBINED_M5_M15_PORTFOLIO:
        print("\n--- PHASE 3: COMBINED M5 + M15 SAME-ACCOUNT PROP-FIRM PORTFOLIO AUDIT ---")
        prop_firms = [f for f in FIRMS_TO_RUN if f != "Personal_FixedLot"]
        for firm in prop_firms:
            m5_list = sorted(trades_store.get((firm, "M5"), []), key=lambda d: (d["pf"], d["net_pnl"]), reverse=True)[:COMBINED_TOP_N_PER_TF]
            m15_list = sorted(trades_store.get((firm, "M15"), []), key=lambda d: (d["pf"], d["net_pnl"]), reverse=True)[:COMBINED_TOP_N_PER_TF]
            if not m5_list or not m15_list:
                continue

            deposit = float(FIRM_DEPOSITS.get(firm, DEFAULT_DEPOSIT))
            for m5_item in m5_list:
                for m15_item in m15_list:
                    for s5, s15 in COMBINED_RISK_SCALES:
                        comb_df, cmeta = merge_m5_m15_trades(
                            m5_item["trades_df"], m15_item["trades_df"],
                            init_cap=deposit, m5_scale=s5, m15_scale=s15,
                        )
                        scale_lbl = f"{s5:.2f}xM5+{s15:.2f}xM15"
                        combo_name = f"{m5_item['ea_name']}  +  {m15_item['ea_name']}"
                        c_props = _evaluate_by_firm(firm, comb_df, ea_name=combo_name, deposit=deposit, timeframe="M5+M15")
                        for pr in c_props:
                            pr["Risk_Scale"] = scale_lbl
                            pr["M5_EA"] = m5_item["ea_name"]
                            pr["M15_EA"] = m15_item["ea_name"]
                            pr["M5_Trades"] = cmeta["m5_trades"]
                            pr["M15_Trades"] = cmeta["m15_trades"]
                            pr["Overlap_Trades"] = cmeta["overlap_trades"]
                            pr["MaxGap_d"] = _calc_max_gap_days(comb_df)
                            combined_rows.append(pr)

        if combined_rows:
            print(f"[PORTFOLIO] Evaluated {len(combined_rows)} combined M5+M15 same-account prop-firm scenarios.")
        else:
            print("[PORTFOLIO] Skipped (requires both M5 and M15 EAs to be present for at least one prop-firm folder).")

    res_df = pd.DataFrame(summary_rows)
    if "PF" in res_df.columns and "Return_%" in res_df.columns:
        res_df = res_df.sort_values(["Timeframe", "Firm", "PF", "Return_%"], ascending=[True, True, False, False]).reset_index(drop=True)

    summary_csv = BATCH_OUT_DIR / "MT5_BATCH_AUDIT_SUMMARY.csv"
    res_df.to_csv(summary_csv, index=False)

    disp_cols = [
        c for c in [
            "Timeframe", "Firm", "EA_Name", "Deposit_$", "MT5_Trades", "Py_Trades", "Win_%", "PF",
            "Net_PnL_$", "Return_%", "Max_EqDD_%", "MaxGap_d", "Heartbeats",
            "Exit_TP/BE/SL/Tm", "Parity_Overlap_%", "Exact_Match_%", "PyOnly_N", "MT5Only_N", "Status"
        ] if c in res_df.columns
    ]
    table_txt = res_df[disp_cols].to_string(index=False)

    prop_csv = BATCH_OUT_DIR / "MT5_PROP_OBJECTIVES_REPORT.csv"
    prop_section_txt = ""
    if prop_rows:
        prop_df = pd.DataFrame(prop_rows)
        prop_df = prop_df.sort_values(["Plan", "Timeframe", "Total_Pay_$", "Max_MLL_%"], ascending=[True, True, False, True]).reset_index(drop=True)
        prop_df.to_csv(prop_csv, index=False)

        prop_cols = [
            "Timeframe", "Plan", "EA_Name", "Verdict", "Funded_Date", "Days_to_Funded",
            "1st_Pay_Date", "Days_to_1stPay", "1st_Pay_$", "Yr1_Pay_$",
            "Total_Pay_$", "N_Payouts", "Max_DLL_%", "Max_MLL_%", "Keep_Funded_Status"
        ]
        prop_table_txt = prop_df[[c for c in prop_cols if c in prop_df.columns]].to_string(index=False)
        prop_section_txt = (
            "\n" + "=" * 102 + "\n"
            "SOLO EA PROP-FIRM OBJECTIVES, PAYOUT TIMELINE & FUNDED RETENTION AUDIT (M5 & M15)\n"
            + "=" * 102 + "\n" + prop_table_txt + "\n"
        )

    combined_csv = BATCH_OUT_DIR / "MT5_COMBINED_M5_M15_PORTFOLIO_REPORT.csv"
    combined_section_txt = ""
    if combined_rows:
        comb_df_out = pd.DataFrame(combined_rows)
        comb_df_out = comb_df_out.sort_values(["Plan", "Total_Pay_$", "Max_MLL_%"], ascending=[True, False, True]).reset_index(drop=True)
        comb_df_out.to_csv(combined_csv, index=False)

        comb_cols = [
            "Plan", "Risk_Scale", "Verdict", "Funded_Date", "Days_to_Funded",
            "1st_Pay_Date", "Days_to_1stPay", "1st_Pay_$", "Yr1_Pay_$",
            "Total_Pay_$", "N_Payouts", "Max_DLL_%", "Max_MLL_%", "Overlap_Trades", "MaxGap_d",
            "M5_EA", "M15_EA"
        ]
        comb_table_txt = comb_df_out[[c for c in comb_cols if c in comb_df_out.columns]].to_string(index=False)
        combined_section_txt = (
            "\n" + "=" * 102 + "\n"
            "COMBINED M5 + M15 SAME-ACCOUNT PROP-FIRM PORTFOLIO AUDIT (FUNDING SPEED, 1ST PAYOUT & BREACH CHECK)\n"
            + "=" * 102 + "\n" + comb_table_txt + "\n"
        )

    total_sec = time.time() - t_start
    report_txt = (
        f"GOLDREGIME_X — MULTI-TF (M5 + M15) MT5 BATCH AUDIT REPORT (v46)\n"
        f"Generated  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Window     : {FROM_DATE} -> {TO_DATE} | Symbol: {SYMBOL} | Model: {MODEL} | Offset: UTC+{BROKER_UTC_OFFSET_HOURS:g}\n"
        f"Timeframes : {', '.join(TIMEFRAMES_TO_RUN)}\n"
        f"Elapsed    : {total_sec:.1f}s ({len(compiled_jobs)}/{len(jobs)} EAs compiled)\n\n"
        f"{table_txt}\n{prop_section_txt}{combined_section_txt}"
    )
    report_txt_path = BATCH_OUT_DIR / "MT5_BATCH_AUDIT_REPORT.txt"
    report_txt_path.write_text(report_txt, encoding="utf-8")

    print("\n" + "=" * 102)
    print(f"BATCH COMPLETE IN {total_sec:.1f}s — DETAILED MT5 LEADERBOARD")
    print("=" * 102)
    print(table_txt)
    if prop_section_txt:
        print(prop_section_txt)
    if combined_section_txt:
        print(combined_section_txt)
    print("\n[SAVED] Summary CSV       ->", summary_csv)
    if prop_rows:
        print("[SAVED] Solo Prop Report  ->", prop_csv)
    if combined_rows:
        print("[SAVED] Combined M5+M15   ->", combined_csv)
    print("[SAVED] Text Report       ->", report_txt_path)
    print("[SAVED] HTML Reports      ->", BATCH_HTM_DIR)
    print("[SAVED] Parity Diffs      ->", BATCH_DIFF_DIR)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[FATAL ERROR] {exc}", file=sys.stderr)
        sys.exit(1)