# Strategy_Tester2.ipynb — Audit Export (Part 4/10)

## Cell 4 [Code | exec=2]

```python
# Load the user's exported MT5 high-impact USD economic calendar.
# MT5 calendar functions use trade-server time; this export has no timezone column.
# Its 08:30 ET anchors indicate UTC+2 for 99%+ of rows, verified below. Treat the
# offset as explicit configuration, not an automatic guess; change it only if the
# exporter/broker's historical server-time convention differs.
_calendar_path_candidates = [
    CALENDAR_CSV_PATH,
    _Path.cwd() / "data" / "raw" / "US_High_Impact_Calendar.csv",
    _Path.cwd().parent / "data" / "raw" / "US_High_Impact_Calendar.csv",
]
_calendar_path_candidates = list(dict.fromkeys(_Path(x) for x in _calendar_path_candidates))
CALENDAR_FILE = next((x for x in _calendar_path_candidates if x.exists()), None)
if CALENDAR_FILE is None:
    raise FileNotFoundError("US_High_Impact_Calendar.csv not found. Checked: " + ", ".join(map(str, _calendar_path_candidates)))
_calendar_raw = pd.read_csv(CALENDAR_FILE)
_calendar_raw.columns = [str(c).strip() for c in _calendar_raw.columns]
_required_calendar_cols = {"Time", "Event_Name", "Impact"}
_missing_calendar_cols = _required_calendar_cols - set(_calendar_raw.columns)
if _missing_calendar_cols:
    raise ValueError(f"Calendar CSV is missing required columns: {sorted(_missing_calendar_cols)}")
_calendar_raw["_time_source"] = pd.to_datetime(_calendar_raw["Time"].astype(str).str.strip(),
                                                  format="%Y.%m.%d %H:%M", errors="coerce")
_bad_calendar_rows = int(_calendar_raw["_time_source"].isna().sum())
if _bad_calendar_rows:
    raise ValueError(f"Calendar has {_bad_calendar_rows} invalid Time values; correct the CSV before running")
_calendar_raw["Impact"] = _calendar_raw["Impact"].astype(str).str.strip().str.upper()
_calendar_raw = _calendar_raw.loc[_calendar_raw["Impact"].eq("HIGH")].copy()
if _calendar_raw.empty:
    raise ValueError("Calendar CSV contains no rows marked HIGH impact")

# Validate the assumed source offset against standard 08:30 ET releases.
_anchor_names = _calendar_raw["Event_Name"].astype(str).str.contains(
    r"Nonfarm Payrolls|Unemployment Rate|CPI m/m|Core CPI m/m", case=False, regex=True)
_anchor = _calendar_raw.loc[_anchor_names].copy()
if _anchor.empty:
    raise ValueError("No known 08:30 ET anchor events found to validate calendar timezone")
_anchor_dates = _anchor["_time_source"].dt.strftime("%Y-%m-%d") + " 08:30"
_anchor_utc_naive = (pd.to_datetime(_anchor_dates).dt.tz_localize("America/New_York")
                     .dt.tz_convert("UTC").dt.tz_localize(None))
_anchor_offsets = (_anchor["_time_source"].reset_index(drop=True) - _anchor_utc_naive.reset_index(drop=True)).dt.total_seconds() / 3600.0
_anchor_match_rate = float(np.isclose(_anchor_offsets, CALENDAR_SOURCE_UTC_OFFSET_HOURS, atol=1/60).mean())
_anchor_median_offset = float(_anchor_offsets.median())
print(f"[NEWS CALENDAR] {CALENDAR_FILE}; {len(_calendar_raw):,} HIGH-impact events; source offset UTC{CALENDAR_SOURCE_UTC_OFFSET_HOURS:+g}; known 08:30 ET anchors match={_anchor_match_rate:.1%} (median offset={_anchor_median_offset:+g}h)")
if abs(_anchor_median_offset - CALENDAR_SOURCE_UTC_OFFSET_HOURS) > (1/60) or _anchor_match_rate < CALENDAR_MIN_ANCHOR_MATCH_RATE:
    raise ValueError("Calendar source timezone validation failed. Confirm the CSV Time timezone and set CALENDAR_SOURCE_UTC_OFFSET_HOURS explicitly.")
if _anchor_match_rate < 1.0:
    print(f"[NEWS CALENDAR WARNING] {int((~np.isclose(_anchor_offsets, CALENDAR_SOURCE_UTC_OFFSET_HOURS, atol=1/60)).sum())} anchor rows disagree with the configured offset; the known 08:30 ET rows are corrected from the release date, and the affected source rows are printed below.")

_calendar_raw["event_utc"] = (_calendar_raw["_time_source"] - pd.to_timedelta(CALENDAR_SOURCE_UTC_OFFSET_HOURS, unit="h")).dt.tz_localize("UTC")
# Known monthly BLS releases are scheduled at 08:30 ET. Use the event's calendar date
# and the named ET zone as a correction anchor when the MT5 export's historical server
# time is off by an hour (this file has two such delayed-release rows).
_calendar_raw["_is_0830_anchor"] = _calendar_raw["Event_Name"].astype(str).str.contains(
    r"Nonfarm Payrolls|Unemployment Rate|CPI m/m|Core CPI m/m", case=False, regex=True)
if _calendar_raw["_is_0830_anchor"].any():
    _anchor_idx = _calendar_raw.index[_calendar_raw["_is_0830_anchor"]]
    _anchor_date = _calendar_raw.loc[_anchor_idx, "_time_source"].dt.strftime("%Y-%m-%d") + " 08:30"
    _expected = (pd.to_datetime(_anchor_date).dt.tz_localize("America/New_York")
                 .dt.tz_convert("UTC"))
    _expected_by_index = pd.Series(_expected.array, index=_anchor_idx)
    _anchor_utc_actual = _calendar_raw.loc[_anchor_idx, "event_utc"]
    _anchor_bad = (_anchor_utc_actual.reset_index(drop=True) - _expected.reset_index(drop=True)).abs() > pd.Timedelta(minutes=1)
    _corrected_count = int(_anchor_bad.sum())
    if _corrected_count:
        _corrected_idx = _anchor_idx[_anchor_bad.to_numpy()]
        print(f"[NEWS CALENDAR] Correcting {_corrected_count} known 08:30 ET anchor timestamp(s) to their scheduled Eastern Time release; rows:")
        print(_calendar_raw.loc[_corrected_idx, ["Time", "Event_Name"]].to_string(index=False))
        _calendar_raw.loc[_corrected_idx, "event_utc"] = _expected_by_index.loc[_corrected_idx].array
_calendar_raw["event_type"] = _calendar_raw["Event_Name"].astype(str).str.strip()
EVENT_CALENDAR = (_calendar_raw[["event_utc", "event_type", "Impact"] +
    (["Event_ID"] if "Event_ID" in _calendar_raw.columns else [])]
    .sort_values("event_utc").reset_index(drop=True))
EVENT_TIMES_UTC = EVENT_CALENDAR["event_utc"].dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
if len(EVENT_TIMES_UTC) == 0 or not np.all(EVENT_TIMES_UTC[1:] >= EVENT_TIMES_UTC[:-1]):
    raise ValueError("Calendar event timestamps are empty or not sorted after UTC conversion")
print(f"[NEWS CALENDAR] UTC coverage: {EVENT_CALENDAR['event_utc'].min()} through {EVENT_CALENDAR['event_utc'].max()}; event types={EVENT_CALENDAR['event_type'].nunique()}")

# Register DUAL_SESSION_HYBRID mask (trades 08:00-17:00 UTC with Overlap TP & 17:00-21:00 UTC with Late-NY TP)
if "DUAL_SESSION_HYBRID" not in SESSION_MASKS:
    SESSION_MASKS["DUAL_SESSION_HYBRID"] = SESSION_MASKS["LONDON_NY"]
IN_OVERLAP_MASK = SESSION_MASKS["LONDON_PLUS_OVERLAP"]

def _run_policy_backtest(
    session_filtered=True,
    session_mode="LONDON_PLUS_OVERLAP",
    use_m15_filter=True,
    use_asian_filter=True,
    use_triple_barrier=True,
    sl_atr_mult=1.5,
    tp_atr_mult=2.5,
    late_ny_tp_atr_mult=None,
    max_hold_bars=12,
    be_trigger_r=1.0,
    be_lock_r=0.15,
    trail_atr_mult=None,
    cooldown_bars=3,
    risk_gate_pct=None,
    max_peak_drawdown_pct=None,
    daily_loss_limit_pct=None,
    gap_allowance_atr=0.25,
    simulation_start_idx=0,
    simulation_end_idx=None,
    event_post_pause_minutes=None,
    event_pre_pause_minutes=15,
    flatten_before_events=False,
    event_flatten_lead_minutes=5,
    indicator_mode=None,
    fixed_lot_size=None,
    risk_per_trade_pct=None,
    dd_throttle_pct=15.0,
    dd_throttle_factor=0.5,
    max_lots=5.0,
    flatten_daily_close_et=True,
    use_m15_sweep_complement=False,
    m15_sweep_only=False,
    use_h1_filter=False,
    use_orb_complement=False,
    orb_only=False,
    adaptive_low_atr_tp_mult=None,
    adaptive_atr_threshold=3.50,
):
    """Fixed Valetax minimum-lot simulation with ATR_REL_VOL and optional delayed ATR TSL.

    Break-even updates occur only after a completed bar reaches the trigger and
    protect subsequent bars. Without triple barrier, BE-on is a lock-only exit
    (no initial SL or TP); this makes the ablation semantics explicit.
    """
    l_sig = long_signal_base.copy()
    s_sig = short_signal_base.copy()
    if indicator_mode is None: indicator_mode = globals().get("PRIMARY_INDICATOR_MODE", "ATR_REL_VOL_ADX")
    if indicator_mode not in INDICATOR_FILTERS: raise ValueError(f"Unknown indicator_mode={indicator_mode!r}")
    _il,_is=INDICATOR_FILTERS[indicator_mode]
    if _il is not None: l_sig &= _il; s_sig &= _is
    if session_filtered:
        if session_mode not in SESSION_MASKS:
            raise ValueError(f"Unknown session_mode={session_mode!r}; choose from {tuple(SESSION_MASKS)}")
        _session_mask = SESSION_MASKS[session_mode]
        l_sig &= _session_mask; s_sig &= _session_mask
    if use_m15_filter:
        l_sig &= (M15_REG == 1); s_sig &= (M15_REG == -1)
    if use_h1_filter and "H1_REG" in globals():
        l_sig &= (H1_REG == 1); s_sig &= (H1_REG == -1)
    if use_asian_filter:
        l_sig &= ASIAN_L; s_sig &= ASIAN_S

    sig = np.where(l_sig, 1, np.where(s_sig, -1, 0))
    if (m15_sweep_only or use_m15_sweep_complement) and "M15_SWEEP_L" in globals():
        _sw_l = M15_SWEEP_L.copy()
        _sw_s = M15_SWEEP_S.copy()
        if session_filtered:
            _sw_l &= _session_mask; _sw_s &= _session_mask
        _sw_sig = np.where(_sw_l, 1, np.where(_sw_s, -1, 0))
        sig = _sw_sig if m15_sweep_only else np.where(sig != 0, sig, _sw_sig)
    if (orb_only or use_orb_complement) and "ORB_L" in globals():
        _ol = ORB_L.copy(); _os = ORB_S.copy()
        if use_h1_filter and "H1_REG" in globals():
            _ol &= (H1_REG == 1); _os &= (H1_REG == -1)
        _osig = np.where(_ol, 1, np.where(_os, -1, 0))
        sig = _osig if orb_only else np.where(sig != 0, sig, _osig)
    sig[IS_MARKET_LOCKED] = 0  # Hard lock: strictly eliminate weekends, Fri >= 15:30 ET, and major holidays
    if flatten_daily_close_et:
        sig[(ET_MIN >= DAILY_CLOSE_BLOCK_ET_MIN) & (ET_MIN < 18 * 60)] = 0
    if event_post_pause_minutes is not None:
        _sig_times = pd.to_datetime(SIGNAL_DTS, utc=True).tz_localize(None).to_numpy(dtype="datetime64[ns]")
        _event_pos = np.searchsorted(EVENT_TIMES_UTC, _sig_times, side="left")
        _event_prev = np.maximum(_event_pos - 1, 0)
        _event_next = np.minimum(_event_pos, len(EVENT_TIMES_UTC) - 1)
        _delta_prev = np.abs((_sig_times - EVENT_TIMES_UTC[_event_prev]).astype("timedelta64[s]").astype(np.int64))
        _delta_next = np.abs((EVENT_TIMES_UTC[_event_next] - _sig_times).astype("timedelta64[s]").astype(np.int64))
        _near_event = np.minimum(_delta_prev, _delta_next) <= int(max(event_pre_pause_minutes, event_post_pause_minutes) * 60)
        # Check direction-specific intervals so pre/post widths are independently configurable.
        _before = (_event_pos < len(EVENT_TIMES_UTC)) & ((EVENT_TIMES_UTC[_event_next] - _sig_times).astype("timedelta64[s]").astype(np.int64) >= 0) & ((EVENT_TIMES_UTC[_event_next] - _sig_times).astype("timedelta64[s]").astype(np.int64) <= int(event_pre_pause_minutes * 60))
        _after = (_sig_times >= EVENT_TIMES_UTC[0]) & (( _sig_times - EVENT_TIMES_UTC[_event_prev]).astype("timedelta64[s]").astype(np.int64) >= 0) & ((_sig_times - EVENT_TIMES_UTC[_event_prev]).astype("timedelta64[s]").astype(np.int64) <= int(event_post_pause_minutes * 60))
        sig[_before | _after] = 0
    n_bars = len(sig)
    simulation_start_idx = max(0, int(simulation_start_idx))
    simulation_end_idx = n_bars if simulation_end_idx is None else min(n_bars, int(simulation_end_idx))
    if simulation_end_idx <= simulation_start_idx:
        raise ValueError("simulation_end_idx must exceed simulation_start_idx")
    records = []
    next_free_idx = 0
    censored_tail_signals = 0
    risk_gate_skips = 0
    peak_drawdown_halt_skips = 0
    daily_loss_halt_skips = 0
    account_balance = INITIAL_ACCOUNT_BALANCE_USD
    leverage_tier = None
    run_peak_equity = INITIAL_ACCOUNT_BALANCE_USD
    current_utc_day = None
    day_start_balance = INITIAL_ACCOUNT_BALANCE_USD
    daily_halted = False
    peak_halted = False
    candidate_indices = np.flatnonzero((sig != 0) & (np.arange(n_bars) >= simulation_start_idx) & (np.arange(n_bars) < simulation_end_idx))

    for idx in candidate_indices:
        if idx < next_free_idx:
            continue
        ts_day = pd.Timestamp(DTS[idx]).date()
        if ts_day != current_utc_day:
            current_utc_day = ts_day
            day_start_balance = account_balance
            daily_halted = False
        if account_balance > run_peak_equity:
            run_peak_equity = account_balance
        if max_peak_drawdown_pct is not None and run_peak_equity > 0:
            if 100.0 * (run_peak_equity - account_balance) / run_peak_equity >= float(max_peak_drawdown_pct):
                peak_halted = True
        if peak_halted:
            peak_drawdown_halt_skips += 1
            continue
        if daily_loss_limit_pct is not None and day_start_balance > 0:
            if 100.0 * (day_start_balance - account_balance) / day_start_balance >= float(daily_loss_limit_pct):
                daily_halted = True
        if daily_halted:
            daily_loss_halt_skips += 1
            continue
        entry_idx = idx + 1
        if IS_MARKET_LOCKED[entry_idx] or (flatten_daily_close_et and DAILY_CLOSE_BLOCK_ET_MIN <= ET_MIN[entry_idx] < 18 * 60):
            continue
        if entry_idx + max_hold_bars >= simulation_end_idx:
            censored_tail_signals += 1
            continue
        direction = int(sig[idx])
        entry_price = OPENS[entry_idx]
        atr_val = ATRS[idx]
        spread_cost = BROKER_SPREAD_USD_PER_OZ
        if np.isnan(entry_price) or np.isnan(atr_val) or atr_val <= 0 or account_balance <= 0:
            continue

        # Dual-Session Hybrid TP routing: 08:00-17:00 UTC uses tp_atr_mult; 17:00-21:00 UTC uses late_ny_tp_atr_mult
        _eff_tp_mult = (float(late_ny_tp_atr_mult)
                        if (late_ny_tp_atr_mult is not None and not IN_OVERLAP_MASK[idx])
                        else float(tp_atr_mult))
        if adaptive_low_atr_tp_mult is not None and atr_val < float(adaptive_atr_threshold):
            _eff_tp_mult = min(_eff_tp_mult, float(adaptive_low_atr_tp_mult))
        sl_dist = float(sl_atr_mult) * atr_val
        if risk_per_trade_pct is not None:
            _dd_now = (100.0 * (run_peak_equity - account_balance) / run_peak_equity) if run_peak_equity > 0 else 0.0
            _eff_risk_pct = float(risk_per_trade_pct) * (float(dd_throttle_factor) if (dd_throttle_pct is not None and _dd_now >= float(dd_throttle_pct)) else 1.0)
            _unit_risk = (sl_dist + spread_cost) * BROKER_CONTRACT_SIZE_OZ_PER_LOT
            _raw_lots = (account_balance * (_eff_risk_pct / 100.0)) / _unit_risk if _unit_risk > 0 else FIXED_LOT_SIZE
            lots = max(BROKER_MIN_LOT, min(float(max_lots), BROKER_MAX_LOT, float(np.floor(_raw_lots / BROKER_LOT_STEP) * BROKER_LOT_STEP)))
            lots = round(lots, 2)
            qty_oz = lots * BROKER_CONTRACT_SIZE_OZ_PER_LOT
        else:
            lots = round(float(fixed_lot_size), 2) if fixed_lot_size is not None else FIXED_LOT_SIZE
            qty_oz = lots * BROKER_CONTRACT_SIZE_OZ_PER_LOT
        if risk_gate_pct is not None and use_triple_barrier:
            gap_allowance = float(gap_allowance_atr) * atr_val
            execution_allowance = ((BROKER_ENTRY_SLIPPAGE_POINTS + BROKER_EXIT_SLIPPAGE_POINTS) * BROKER_TICK_SIZE)
            planned_loss_usd = ((sl_dist + gap_allowance + spread_cost + execution_allowance) * qty_oz
                                + BROKER_COMMISSION_USD_PER_LOT * lots)
            if account_balance <= 0 or 100.0 * planned_loss_usd / account_balance > float(risk_gate_pct):
                risk_gate_skips += 1
                continue
        effective_leverage, leverage_tier = _valetax_effective_leverage(
            account_balance, DTS[entry_idx], leverage_tier
        )
        if effective_leverage <= 0:
            continue
        margin_used = entry_price * qty_oz / effective_leverage
        curr_sl = (entry_price - sl_dist) if direction == 1 else (entry_price + sl_dist)
        be_active = False
        tsl_active = False
        best_fav_px = entry_price
        margin_call_observed = False
        max_adverse_move_usd = 0.0
        exit_idx = entry_idx + max_hold_bars - 1
        exit_price = CLOSES[exit_idx]
        exit_reason = "TIME"

        trade_peak_equity = account_balance
        if use_triple_barrier:
            tp_dist = _eff_tp_mult * atr_val
            tp_price = (entry_price + tp_dist) if direction == 1 else (entry_price - tp_dist)
            be_trigger_dist = min(float(be_trigger_r)*sl_dist,0.80*tp_dist) if be_trigger_r is not None else None
        else:
            tp_price = None
            be_trigger_dist = float(be_trigger_r)*sl_dist if be_trigger_r is not None else None
            # No initial barrier in time-only ablations.
            curr_sl = None

        for step in range(max_hold_bars):
            bar = entry_idx + step
            bar_day = pd.Timestamp(DTS[bar]).date()
            if bar_day != current_utc_day:
                # If a position crosses UTC midnight, carry the floating account
                # equity at the last pre-midnight close into the new day's base.
                # No-position date starts use realized balance.
                if bar > entry_idx:
                    prior_close_mark = max(0.0, account_balance + qty_oz * (
                        direction * (CLOSES[bar - 1] - entry_price) - spread_cost
                    ))
                    day_start_balance = prior_close_mark
                else:
                    day_start_balance = account_balance
                current_utc_day = bar_day
                daily_halted = False
            bar_high, bar_low = HIGHS[bar], LOWS[bar]
            # Hard lock: force-flatten on major holidays, Sat/Sun, or Friday >= 16:30 ET
            if IS_HOLIDAY[bar]:
                exit_idx, exit_price, exit_reason = bar, OPENS[bar], "HOLIDAY_FLAT"
                break
            if (ET_DOW[bar] in (5, 6)) or (ET_DOW[bar] == 4 and ET_MIN[bar] >= WEEKEND_FLATTEN_ET_MIN):
                exit_idx, exit_price, exit_reason = bar, OPENS[bar], "WEEKEND_FLAT"
                break
            if flatten_daily_close_et and (DAILY_CLOSE_FLATTEN_ET_MIN <= ET_MIN[bar] < 18 * 60):
                exit_idx, exit_price, exit_reason = bar, OPENS[bar], "DAILY_CLOSE_FLAT"
                break
            if flatten_before_events and len(EVENT_TIMES_UTC):
                _bar_time = np.datetime64(pd.Timestamp(DTS[bar]).to_datetime64(), "ns")
                _next_event_idx = np.searchsorted(EVENT_TIMES_UTC, _bar_time, side="left")
                if _next_event_idx < len(EVENT_TIMES_UTC):
                    _mins_to_event = (EVENT_TIMES_UTC[_next_event_idx] - _bar_time).astype("timedelta64[s]").astype(int) / 60.0
                    if 0 <= _mins_to_event <= float(event_flatten_lead_minutes):
                        exit_idx, exit_price, exit_reason = bar, OPENS[bar], "NEWS_FLAT"
                        break
            if direction == 1:
                hit_sl = curr_sl is not None and bar_low <= curr_sl
                hit_tp = use_triple_barrier and bar_high >= tp_price
            else:
                hit_sl = curr_sl is not None and bar_high >= curr_sl
                hit_tp = use_triple_barrier and bar_low <= tp_price

            if hit_sl and hit_tp:
                exit_idx, exit_price = bar, curr_sl
                exit_reason = "TSL" if tsl_active else ("BE" if be_active else "SL")
                break
            if hit_sl:
                exit_idx, exit_price = bar, curr_sl
                exit_reason = "TSL" if tsl_active else ("BE" if be_active else "SL")
                break
            if hit_tp:
                exit_idx, exit_price, exit_reason = bar, tp_price, "TP"
                break

            # Conservative adverse mark for margin checks while position is open.
            adverse_px = bar_low if direction == 1 else bar_high
            adverse_pnl_usd = qty_oz * (direction * (adverse_px - entry_price) - spread_cost)
            if -adverse_pnl_usd > max_adverse_move_usd:
                max_adverse_move_usd = -adverse_pnl_usd
            adverse_equity = account_balance + adverse_pnl_usd
            adverse_margin = max(adverse_px * qty_oz / effective_leverage, 1e-12)
            margin_level_pct = adverse_equity / adverse_margin * 100.0
            if margin_level_pct <= BROKER_MARGIN_CALL_LEVEL_PCT:
                margin_call_observed = True
            if margin_level_pct <= BROKER_STOP_OUT_LEVEL_PCT:
                exit_idx, exit_price, exit_reason = bar, adverse_px, "MARGIN_STOP_OUT"
                break

            # Track the same close-sampled equity high-water mark used by this notebook.
            close_mark = max(0.0, account_balance + qty_oz * (direction * (CLOSES[bar] - entry_price) - spread_cost))
            trade_peak_equity = max(trade_peak_equity, close_mark)
            if daily_loss_limit_pct is not None and day_start_balance > 0:
                if 100.0 * (day_start_balance - close_mark) / day_start_balance >= float(daily_loss_limit_pct):
                    daily_halted = True
            # Completed-bar MFE updates BE/TSL for subsequent bars only.
            if direction==1: best_fav_px=max(best_fav_px,bar_high); favorable=best_fav_px-entry_price
            else: best_fav_px=min(best_fav_px,bar_low); favorable=entry_price-best_fav_px
            if be_trigger_dist is not None and not be_active and favorable>=be_trigger_dist:
                _be_px=entry_price+float(be_lock_r)*sl_dist if direction==1 else entry_price-float(be_lock_r)*sl_dist
                curr_sl=_be_px if curr_sl is None else (max(curr_sl,_be_px) if direction==1 else min(curr_sl,_be_px)); be_active=True
            if trail_atr_mult is not None and be_active and favorable>=sl_dist:
                _td=float(trail_atr_mult)*atr_val; _cand=best_fav_px-_td if direction==1 else best_fav_px+_td
                if curr_sl is None or (direction==1 and _cand>curr_sl) or (direction==-1 and _cand<curr_sl): curr_sl=_cand; tsl_active=True

        if not use_triple_barrier and exit_reason == "TIME" and exit_idx == entry_idx + max_hold_bars - 1:
            # The original fixed-time ablation exits at the next bar's open.
            exit_idx = entry_idx + max_hold_bars
            exit_price = OPENS[exit_idx]
        gross_pnl = direction * (exit_price - entry_price) * qty_oz
        commission_cost = (BROKER_COMMISSION_USD_PER_LOT * lots)
        slippage_cost = ((BROKER_ENTRY_SLIPPAGE_POINTS + BROKER_EXIT_SLIPPAGE_POINTS)
                         * BROKER_TICK_SIZE * qty_oz)
        net_pnl = gross_pnl - spread_cost * qty_oz - commission_cost - slippage_cost
        raw_account_pnl = net_pnl  # USD account currency scaled by actual qty_oz
        balance_before = account_balance
        # Match the source notebook's hard-insolvency floor at zero account equity.
        account_net_pnl = max(-balance_before, raw_account_pnl)
        if raw_account_pnl < -balance_before:
            exit_reason = "INSOLVENCY_STOP"
        account_balance = max(0.0, balance_before + account_net_pnl)
        run_peak_equity = max(run_peak_equity, trade_peak_equity, account_balance)
        if daily_loss_limit_pct is not None and day_start_balance > 0:
            if 100.0 * (day_start_balance - account_balance) / day_start_balance >= float(daily_loss_limit_pct):
                daily_halted = True
        bars_held = int(exit_idx - entry_idx + 1)
        next_free_idx = exit_idx + cooldown_bars
        trade_dir_str = "LONG" if direction == 1 else "SHORT"
        trade_loss_pct_acct = (max(0.0, -account_net_pnl) / balance_before * 100.0) if balance_before > 0 else 0.0
        intratrade_dd_usd = min(balance_before, max(0.0, max_adverse_move_usd, -account_net_pnl))
        intratrade_dd_pct_acct = (intratrade_dd_usd / balance_before * 100.0) if balance_before > 0 else 0.0
        records.append({
            "trade_direction": trade_dir_str, "side": trade_dir_str, "dir": direction,
            "signal_idx": idx, "entry_idx": entry_idx, "exit_idx": exit_idx,
            "signal_dt": SIGNAL_DTS[idx], "dt": DTS[entry_idx], "exit_dt": DTS[exit_idx],
            "entry_price": entry_price, "signal_close": CLOSES[idx],
            "exit_price": exit_price, "atr_at_signal": atr_val,
            "initial_stop_distance": sl_dist,
            "initial_stop_price": ((entry_price - sl_dist) if direction == 1 else (entry_price + sl_dist)) if use_triple_barrier else np.nan,
            "target_price": ((entry_price + _eff_tp_mult * atr_val) if direction == 1 else (entry_price - _eff_tp_mult * atr_val)) if use_triple_barrier else np.nan,
            "be_trigger_r": be_trigger_r, "be_lock_r": be_lock_r, "trail_atr_mult": trail_atr_mult,
            "be_activated": bool(be_active), "tsl_activated": bool(tsl_active),
            "stop_price_at_exit": exit_price if exit_reason in {"BE", "TSL", "SL", "MARGIN_STOP_OUT", "INSOLVENCY_STOP"} else np.nan,
            "bars_held": bars_held, "exit_reason": exit_reason,
            "spread_usd": spread_cost, "commission_usd": commission_cost,
            "slippage_usd": slippage_cost, "gross_pnl": gross_pnl, "net_pnl": net_pnl,
            "lots": lots, "qty_oz": qty_oz, "margin_used_usd": margin_used,
            "effective_leverage": effective_leverage, "leverage_tier": leverage_tier,
            "margin_call_observed": margin_call_observed,
            "account_balance_before": balance_before, "account_net_pnl": account_net_pnl,
            "account_balance_after": account_balance,
            "trade_loss_pct_of_account": round(trade_loss_pct_acct, 4),
            "intratrade_max_dd_usd": round(intratrade_dd_usd, 4),
            "intratrade_max_dd_pct": round(intratrade_dd_pct_acct, 4),
        })

    trades = pd.DataFrame(records)
    if trades.empty:
        trades.attrs["censored_tail_signals"] = censored_tail_signals
        trades.attrs["risk_gate_skips"] = risk_gate_skips
        trades.attrs["peak_drawdown_halt_skips"] = peak_drawdown_halt_skips
        trades.attrs["daily_loss_halt_skips"] = daily_loss_halt_skips
        trades.attrs["equity_curve"] = pd.DataFrame()
        return trades

    trades["cum_pnl"] = trades["net_pnl"].cumsum()
    # Match Strategy_Tester: account equity is sampled once per M5 bar at close,
    # then MaxDD is running peak equity minus current equity. With no overlap,
    # the active position mark is balance-before + floating PnL after full spread.
    equity_values = np.full(n_bars, INITIAL_ACCOUNT_BALANCE_USD, dtype=float)
    realized_balance = INITIAL_ACCOUNT_BALANCE_USD
    previous_exit = -1
    for tr in trades.itertuples(index=False):
        entry_bar, exit_bar = int(tr.entry_idx), int(tr.exit_idx)
        equity_values[previous_exit + 1:entry_bar] = realized_balance
        for bar in range(entry_bar, exit_bar):
            floating = tr.dir * (CLOSES[bar] - tr.entry_price) * tr.qty_oz - tr.spread_usd * tr.qty_oz
            equity_values[bar] = max(0.0, tr.account_balance_before + floating)
        equity_values[exit_bar] = max(0.0, tr.account_balance_after)
        realized_balance = max(0.0, tr.account_balance_after)
        previous_exit = exit_bar
    equity_values[previous_exit + 1:] = realized_balance
    equity_curve = pd.DataFrame({"bar_idx": np.arange(n_bars), "dt": DTS, "equity_usd": equity_values})
    equity_curve["peak_equity_usd"] = equity_curve["equity_usd"].cummax()
    equity_curve["drawdown_usd"] = equity_curve["peak_equity_usd"] - equity_curve["equity_usd"]
    equity_curve["drawdown_pct"] = np.where(
        equity_curve["peak_equity_usd"] > 0,
        equity_curve["drawdown_usd"] / equity_curve["peak_equity_usd"] * 100.0,
        np.nan,
    )
    trades["equity_at_exit"] = trades["exit_idx"].map(dict(zip(equity_curve["bar_idx"], equity_curve["equity_usd"])))
    trades["peak_equity_at_exit"] = trades["exit_idx"].map(dict(zip(equity_curve["bar_idx"], equity_curve["peak_equity_usd"])))
    trades["drawdown_usd_at_exit"] = trades["peak_equity_at_exit"] - trades["equity_at_exit"]
    trades["drawdown_pct_at_exit"] = np.where(
        trades["peak_equity_at_exit"] > 0,
        trades["drawdown_usd_at_exit"] / trades["peak_equity_at_exit"] * 100.0,
        np.nan,
    )
    trades["dd"] = trades["drawdown_usd_at_exit"]
    trades.attrs["censored_tail_signals"] = censored_tail_signals
    trades.attrs["risk_gate_skips"] = risk_gate_skips
    trades.attrs["peak_drawdown_halt_skips"] = peak_drawdown_halt_skips
    trades.attrs["daily_loss_halt_skips"] = daily_loss_halt_skips
    trades.attrs["equity_curve"] = equity_curve
    return trades


# ---------------------------------------------------------------------------
# A. Rolling-window walk-forward: train only on recent window before each test fold
# ---------------------------------------------------------------------------
_WF_INDICATOR_MODE = globals().get("PRIMARY_INDICATOR_MODE", "ATR_REL_VOL_ADX")
WF_POLICY_SESSION_MODE = "LONDON_NY"  # LONDON_NY gives ~295 trades/yr & stronger 2024 WFO survival vs LONDON_PLUS_OVERLAP (~160/yr)
WF_ROLLING_TRAIN_MONTHS = 18  # Prevent stale low-volatility regimes from poisoning recent WFO folds
_WF_MIN_TRAIN_TRADES = 25
_policy_n = RESEARCH_END_IDX
_dts_index = pd.DatetimeIndex(bt["dt"].iloc[:_policy_n])
def _rolling_train_start(train_end_idx, months=WF_ROLLING_TRAIN_MONTHS):
    end_ts = _dts_index[train_end_idx - 1]
    start_ts = end_ts - pd.DateOffset(months=int(months))
    return int(_dts_index.searchsorted(start_ts, side="left"))
_wf_cuts = [int(_policy_n * 0.50), int(_policy_n * 0.65), int(_policy_n * 0.80), _policy_n]
_policy_folds = [
    ("WF1", _rolling_train_start(_wf_cuts[0]), _wf_cuts[0], _wf_cuts[1]),
    ("WF2", _rolling_train_start(_wf_cuts[1]), _wf_cuts[1], _wf_cuts[2]),
    ("WF3", _rolling_train_start(_wf_cuts[2]), _wf_cuts[2], _wf_cuts[3]),
]
if any(train_end <= train_start or test_end <= train_end for _, train_start, train_end, test_end in _policy_folds):
    raise ValueError("Not enough bars for the predeclared rolling walk-forward folds")
print(f"[WALK-FORWARD CONFIG] mode=ROLLING ({WF_ROLLING_TRAIN_MONTHS}m train); session={WF_POLICY_SESSION_MODE}; indicator={_WF_INDICATOR_MODE}; MIN_ATR_FILTER=${MIN_ATR_FILTER:.2f}")

# Tuple: (name, risk_gate_pct, peak_dd_halt_pct, daily_loss_pct, be_trigger_r, trail_atr_mult, risk_per_trade_pct)
_policy_defs = [
    ("BASE_BE_OFF", None, None, None, None, None, None),
    ("BASE_BE_ON", None, None, None, 1.0, None, None),
    ("BASE_BE_ON_TSL_135", None, None, None, 1.0, 1.35, None),
    ("BASE_BE_ON_TSL_150", None, None, None, 1.0, 1.50, None),
    ("DYN_RISK_15PCT_THROTTLE_BE_ON", None, None, None, 1.0, None, 1.5),
    ("DYN_RISK_20PCT_THROTTLE_BE_ON", None, None, None, 1.0, None, 2.0),
    ("DYN_RISK_20PCT_THROTTLE_TSL_150", None, None, None, 1.0, 1.50, 2.0),
    ("RISK_05PCT_BE_ON", 5.0, None, None, 1.0, None, None),
    ("RISK_10PCT_BE_ON", 10.0, None, None, 1.0, None, None),
    ("PEAK_DD_HALT_20PCT_BE_ON", None, 20.0, None, 1.0, None, None),
    ("DAILY_LOSS_HALT_05PCT_BE_ON", None, None, 5.0, 1.0, None, None),
    ("COMBINED_RISK10_DD20_DAILY5_BE_ON", 10.0, 20.0, 5.0, 1.0, None, None),
]
_POLICY_TRADE_LOGS = []
_POLICY_RESULTS = []
_POLICY_CURVES = []
_POLICY_TRAIN_SELECTIONS = []
_GRID_OOS_RESULTS = []
_GRID_OOS_TRADE_LOGS = []

for _fold_id, _train_start, _train_end, _test_end in _policy_folds:
    _fold_train_grid = []
    _WF_SL_CANDIDATES = [s for s in SL_GRID if s >= 1.5]  # Exclude tight SL < 1.5x ATR to prevent M5 whipsaws
    _WF_TP_CANDIDATES = [t for t in TP_GRID if t >= 2.0]  # Exclude sub-1:1 R:R targets
    _raw_score_mat = np.full((len(_WF_SL_CANDIDATES), len(_WF_TP_CANDIDATES)), np.nan, dtype=float)
    for _si, _sl in enumerate(_WF_SL_CANDIDATES):
        for _ti, _tp in enumerate(_WF_TP_CANDIDATES):
            _train_trades = _run_policy_backtest(
                session_filtered=True, session_mode=WF_POLICY_SESSION_MODE, indicator_mode=_WF_INDICATOR_MODE, use_m15_filter=True, use_asian_filter=True,
                use_triple_barrier=True, sl_atr_mult=_sl, tp_atr_mult=_tp,
                max_hold_bars=MAX_HOLD, be_trigger_r=1.0, be_lock_r=0.15,
                simulation_start_idx=_train_start, simulation_end_idx=_train_end,
            )
            _train_stats = _summarize(_train_trades, f"{_fold_id} train {_sl}/{_tp}")
            _fold_train_grid.append({"Fold": _fold_id, "SL_ATR": _sl, "TP_ATR": _tp,
                                     "Trades": _train_stats["Trades"],
                                     "Profit Factor": _train_stats["Profit Factor"],
                                     "MaxDD": _train_stats["%Max DD"],
                                     "Sharpe (trade-level, nonannualized)": _train_stats["Sharpe (trade-level, nonannualized)"]})
            if _train_stats["Trades"] >= _WF_MIN_TRAIN_TRADES:
                _pf_val = float(_train_stats["Profit Factor"]) if np.isfinite(_train_stats["Profit Factor"]) else 0.01
                _sh_val = float(_train_stats["Sharpe (trade-level, nonannualized)"]) if np.isfinite(_train_stats["Sharpe (trade-level, nonannualized)"]) else -5.0
                _dd_pen = 0.02 * float(_train_stats["%Max DD"])
                _raw_score_mat[_si, _ti] = _sh_val + 2.0 * np.log(max(_pf_val, 0.05)) - _dd_pen

    # Neighborhood Plateau Scoring (3x3 smoothing) instead of fragile single-point argmax.
    # Require positive plateau score (> 0.0); otherwise fall back to structural prior (SL=2.0, TP=2.5).
    _fold_best_score = -np.inf
    _fold_best_pair = (2.0, 2.5)
    _fallback_used = True
    for _si, _sl in enumerate(_WF_SL_CANDIDATES):
        for _ti, _tp in enumerate(_WF_TP_CANDIDATES):
            if not np.isfinite(_raw_score_mat[_si, _ti]):
                continue
            _r0, _r1 = max(0, _si - 1), min(len(_WF_SL_CANDIDATES), _si + 2)
            _c0, _c1 = max(0, _ti - 1), min(len(_WF_TP_CANDIDATES), _ti + 2)
            _patch = _raw_score_mat[_r0:_r1, _c0:_c1]
            _valid_patch = _patch[np.isfinite(_patch)]
            _plateau_score = 0.50 * _raw_score_mat[_si, _ti] + 0.50 * float(np.mean(_valid_patch))
            if _plateau_score > _fold_best_score:
                _fold_best_score = _plateau_score
                _cand_pair = (_sl, _tp)
    if np.isfinite(_fold_best_score) and _fold_best_score > 0.0:
        _fold_best_pair = _cand_pair
        _fallback_used = False
    _fold_sl, _fold_tp = _fold_best_pair
    _fold_start_dt = pd.Timestamp(DTS[_train_end])
    _fold_end_dt = pd.Timestamp(DTS[_test_end - 1])
    _POLICY_TRAIN_SELECTIONS.append({
        "Fold": _fold_id, "Train start": str(pd.Timestamp(DTS[_train_start])),
        "Train end exclusive": str(_fold_start_dt), "Test start": str(_fold_start_dt),
        "Test end": str(_fold_end_dt), "Selected SL_ATR": _fold_sl,
        "Selected TP_ATR": _fold_tp, "Training plateau score": round(float(_fold_best_score), 4) if np.isfinite(_fold_best_score) else np.nan,
        "Selection fallback used": _fallback_used,
    })
    if _fallback_used:
        print(f"[WALK-FORWARD FALLBACK] {_fold_id}: no positive training plateau (best={_fold_best_score:.3f} <= 0); structural prior SL=2.0, TP=2.5 used.")
    print(f"[WALK-FORWARD] {_fold_id}: train ends before {_fold_start_dt}; test {_fold_start_dt} through {_fold_end_dt}; frozen SL={_fold_sl:.2f}, TP={_fold_tp:.2f}")

    # -----------------------------------------------------------------------
    # B. Evaluate all ATR pairs under both session filters on this test fold.
    # Ranking across these test folds is retrospective; use future holdout below.
    # -----------------------------------------------------------------------
    for _grid_session in ("LONDON_NY", "LONDON_PLUS_OVERLAP"):
        for _grid_sl in SL_GRID:
            for _grid_tp in TP_GRID:
                for _grid_be_name, _grid_be_trigger in (("BE_OFF", None), ("BE_ON", 1.0)):
                    _grid_label = f"{_fold_id}_{_grid_session}_GRID_SL{_grid_sl:.2f}_TP{_grid_tp:.2f}_{_grid_be_name}"
                    _grid_trades = _run_policy_backtest(
                        session_filtered=True, session_mode=_grid_session, indicator_mode=_WF_INDICATOR_MODE,
                        use_m15_filter=True, use_asian_filter=True,
                        use_triple_barrier=True, sl_atr_mult=_grid_sl, tp_atr_mult=_grid_tp,
                        max_hold_bars=MAX_HOLD, be_trigger_r=_grid_be_trigger, be_lock_r=0.15,
                        simulation_start_idx=_train_end, simulation_end_idx=_test_end,
                    )
                    _grid_row = _summarize(_grid_trades, _grid_label)
                    _grid_row.update({"Fold": _fold_id, "Session filter": _grid_session,
                                      "SL_ATR": _grid_sl, "TP_ATR": _grid_tp,
                                      "BE": _grid_be_name, "OOS start": str(_fold_start_dt),
                                      "OOS end": str(_fold_end_dt)})
                    _GRID_OOS_RESULTS.append(_grid_row)
                    if not _grid_trades.empty:
                        _grid_log = _grid_trades.copy(); _grid_log.attrs = {}
                        _grid_log.insert(0, "run_label", _grid_label)
                        _grid_log.insert(1, "run_type", "WALK_FORWARD_OOS_ATR_GRID")
                        _grid_log["fold"] = _fold_id
                        _grid_log["session_filter"] = _grid_session
                        _grid_log["run_sl_atr"] = _grid_sl
                        _grid_log["run_tp_atr"] = _grid_tp
                        _grid_log["be_mode"] = _grid_be_name
                        _grid_log["oos_start"] = str(_fold_start_dt)
                        _grid_log["oos_end"] = str(_fold_end_dt)
                        _GRID_OOS_TRADE_LOGS.append(_grid_log)

    # -----------------------------------------------------------------------
    # C. Paired BE and risk-management comparisons on this untouched test fold
    # -----------------------------------------------------------------------
    for _policy_name, _risk_pct, _peak_pct, _daily_pct, _be, _tsl, _dyn_risk in _policy_defs:
        _label = f"{_fold_id}_{_policy_name}"
        _test_trades = _run_policy_backtest(
            session_filtered=True, use_m15_filter=True, use_asian_filter=True,
            use_triple_barrier=True, sl_atr_mult=_fold_sl, tp_atr_mult=_fold_tp,
            max_hold_bars=MAX_HOLD, be_trigger_r=_be, be_lock_r=0.15, trail_atr_mult=_tsl,
            session_mode=WF_POLICY_SESSION_MODE, indicator_mode=_WF_INDICATOR_MODE,
            risk_gate_pct=_risk_pct, max_peak_drawdown_pct=_peak_pct,
            daily_loss_limit_pct=_daily_pct, gap_allowance_atr=0.25,
            simulation_start_idx=_train_end, simulation_end_idx=_test_end,
            risk_per_trade_pct=_dyn_risk, dd_throttle_pct=15.0, dd_throttle_factor=0.5,
        )
        _row = _summarize(_test_trades, _label)
        _row.update({"Fold": _fold_id, "TSL Exits (%)": round((_test_trades["exit_reason"]=="TSL").mean()*100,2) if not _test_trades.empty else 0.0,
                     "Risk gate (% current equity)": _risk_pct,
                     "Peak-DD halt (%)": _peak_pct, "Daily loss halt (%)": _daily_pct,
                     "Risk-gate skips": _test_trades.attrs.get("risk_gate_skips", 0),
                     "Peak-DD-halt skips": _test_trades.attrs.get("peak_drawdown_halt_skips", 0),
                     "Daily-halt skips": _test_trades.attrs.get("daily_loss_halt_skips", 0),
                     "OOS start": str(_fold_start_dt), "OOS end": str(_fold_end_dt),
                     "Selected SL_ATR": _fold_sl, "Selected TP_ATR": _fold_tp})
        _POLICY_RESULTS.append(_row)
        _fold_curve = _test_trades.attrs.get("equity_curve", pd.DataFrame())
        if not _fold_curve.empty:
            _curve = _fold_curve.loc[(_fold_curve["bar_idx"] >= _train_end) & (_fold_curve["bar_idx"] < _test_end)].copy()
            _curve["Fold"] = _fold_id
            _curve["Policy"] = _label
            _POLICY_CURVES.append(_curve)
        if not _test_trades.empty:
            _log = _test_trades.copy(); _log.attrs = {}
            _log.insert(0, "run_label", _label); _log.insert(1, "run_type", "WALK_FORWARD_OOS_POLICY")
            _log["fold"] = _fold_id; _log["run_sl_atr"] = _fold_sl; _log["run_tp_atr"] = _fold_tp
            _log["risk_gate_pct"] = _risk_pct; _log["peak_drawdown_halt_pct"] = _peak_pct
            _log["daily_loss_halt_pct"] = _daily_pct
            _log["oos_start"] = str(_fold_start_dt); _log["oos_end"] = str(_fold_end_dt)
            _POLICY_TRADE_LOGS.append(_log)

# Independent event-risk policies on each untouched walk-forward fold, using the fold-frozen ATR pair.
_NEWS_POLICY_ROWS = []
_NEWS_POLICY_LOGS = []
for _fold_id, _train_start, _train_end, _test_end in _policy_folds:
    _sel = next((r for r in _POLICY_TRAIN_SELECTIONS if r["Fold"] == _fold_id), None)
    _sl_news, _tp_news = (_sel["Selected SL_ATR"], _sel["Selected TP_ATR"]) if _sel else (2.0, 2.5)
    # Tuple: (name, pre_pause_min, post_pause_min, flatten_before_events, flatten_lead_min)
    _news_variants = [("NO_NEWS_CONTROL", 0, None, False, 5),
                      ("FP_ZERO_FLAT10M_PAUSE10M", 20, 15, True, 15),
                      ("ENTRY_PAUSE_30M", 15, 30, False, 5), ("ENTRY_PAUSE_60M", 15, 60, False, 5),
                      ("FLATTEN_5M_BEFORE_30M_PAUSE", 15, 30, True, 5),
                      ("FLATTEN_5M_BEFORE_60M_PAUSE", 15, 60, True, 5),
                      ("FLATTEN_ONLY_5M_PRE", 15, None, True, 5)]
    for _name, _pre, _post, _flatten, _lead in _news_variants:
        _label = f"{_fold_id}_{_name}"
        _nt = _run_policy_backtest(session_filtered=True, session_mode=WF_POLICY_SESSION_MODE, indicator_mode=_WF_INDICATOR_MODE,
            use_m15_filter=True, use_asian_filter=True, use_triple_barrier=True,
            sl_atr_mult=_sl_news, tp_atr_mult=_tp_news, max_hold_bars=MAX_HOLD,
            be_trigger_r=1.0, be_lock_r=0.15, trail_atr_mult=1.50, simulation_start_idx=_train_end,
            simulation_end_idx=_test_end, event_post_pause_minutes=_post,
            event_pre_pause_minutes=_pre, flatten_before_events=_flatten, event_flatten_lead_minutes=_lead)
        _nr = _summarize(_nt, _label)
        _nr.update({"Fold": _fold_id, "TSL Exits (%)": round((_nt["exit_reason"]=="TSL").mean()*100,2) if not _nt.empty else 0.0, "News policy": _name, "Pre-event entry pause (min)": _pre,
                    "Post-event entry pause (min)": _post, "Flatten open trade before event": _flatten,
                    "Flatten lead (min)": _lead, "Selected SL_ATR": _sl_news, "Selected TP_ATR": _tp_news,
                    "Calendar events in fold": int(EVENT_CALENDAR["event_utc"].between(DTS[_train_end], DTS[_test_end-1]).sum())})
        _NEWS_POLICY_ROWS.append(_nr)
        if not _nt.empty:
            _nl = _nt.copy(); _nl.attrs = {}
            _nl.insert(0, "run_label", _label); _nl.insert(1, "run_type", "WALK_FORWARD_NEWS_POLICY")
            _nl["fold"] = _fold_id; _nl["news_policy"] = _name
            _NEWS_POLICY_LOGS.append(_nl)
_NEWS_POLICY_RESULTS = pd.DataFrame(_NEWS_POLICY_ROWS)
print("\n=== EVENT-CALENDAR NEWS POLICIES (WALK-FORWARD TEST FOLDS) ===")
print(_NEWS_POLICY_RESULTS[["Fold", "News policy", "Trades", "Net PnL (USD)", "%Net PnL",
      "Max DD (USD)", "%Max DD", "Profit Factor", "Ann. Sharpe", "Insolvency Stops", "TSL Exits (%)", "Calendar events in fold"]].to_string(index=False))
_NEWS_POLICY_RESULTS.to_csv(REPORT_DIR / "M5_WALK_FORWARD_NEWS_POLICY_SUMMARY.csv", index=False)
(pd.concat(_NEWS_POLICY_LOGS, ignore_index=True, sort=False) if _NEWS_POLICY_LOGS else pd.DataFrame()).to_csv(
    REPORT_DIR / "M5_WALK_FORWARD_NEWS_POLICY_TRADE_LOG.csv", index=False)
EVENT_CALENDAR.to_csv(REPORT_DIR / "M5_SCHEDULED_EVENT_CALENDAR_UTC.csv", index=False)

# Full 5-Year News Policy Comparison: BOTH LONDON_PLUS_OVERLAP (2.0/4.0) AND LONDON_NY (2.0/2.5, >=200 T/yr)
_FULL5Y_NEWS_ROWS = []; _FULL5Y_NEWS_LOGS = []
_full5y_specs = [
    # (prefix, session_mode, sl, tp, late_ny_tp, name, pre_m, post_m, flatten, lead_m)
    ("OVERLAP", "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, "NO_NEWS_CONTROL", 0, None, False, 5),
    ("OVERLAP", "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, "FP_ZERO_FLAT10M_PAUSE10M", 20, 15, True, 15),
    ("OVERLAP", "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, "ENTRY_PAUSE_30M", 15, 30, False, 5),
    ("OVERLAP", "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, "ENTRY_PAUSE_60M", 15, 60, False, 5),
    ("OVERLAP", "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, "FLATTEN_5M_BEFORE_60M_PAUSE", 15, 60, True, 5),
    ("OVERLAP", "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, "FLATTEN_15M_BEFORE_60M_PAUSE", 20, 60, True, 15),
    ("LDN_NY",  "LONDON_NY",           2.0, 2.5, None, "NO_NEWS_CONTROL", 0, None, False, 5),
    ("LDN_NY",  "LONDON_NY",           2.0, 2.5, None, "FP_ZERO_FLAT10M_PAUSE10M", 20, 15, True, 15),
    ("LDN_NY",  "LONDON_NY",           2.0, 2.5, None, "ENTRY_PAUSE_60M", 15, 60, False, 5),
    ("LDN_NY",  "LONDON_NY",           2.0, 2.5, None, "FLATTEN_15M_BEFORE_60M_PAUSE", 20, 60, True, 15),
    ("HYBRID",  "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  "NO_NEWS_CONTROL", 0, None, False, 5),
    ("HYBRID",       "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5,  "FP_ZERO_FLAT10M_PAUSE10M", 20, 15, True, 15),
]
for _pref, _ses5, _sl5, _tp5, _lny_tp5, _name, _pre5, _post5, _flatten5, _lead5 in _full5y_specs:
    _fnt = _run_policy_backtest(
        session_filtered=True, session_mode=_ses5, indicator_mode=_WF_INDICATOR_MODE,
        use_m15_filter=True, use_asian_filter=True, use_triple_barrier=True,
        sl_atr_mult=_sl5, tp_atr_mult=_tp5, late_ny_tp_atr_mult=_lny_tp5, max_hold_bars=MAX_HOLD,
        be_trigger_r=1.0, be_lock_r=0.15, trail_atr_mult=1.50,
        simulation_start_idx=0, simulation_end_idx=len(bt),
        event_post_pause_minutes=_post5, event_pre_pause_minutes=_pre5,
        flatten_before_events=_flatten5, event_flatten_lead_minutes=_lead5,
        use_m15_sweep_complement=(_pref == "HYBRID_SWEEP"),
    )
    _lbl5 = f"FULL_5Y_NEWS_{_name}" if _pref == "OVERLAP" else (f"FULL_5Y_LDN_NY_{_name}" if _pref == "LDN_NY" else (f"FULL_5Y_DUAL_HYBRID_SWEEP_{_name}" if _pref == "HYBRID_SWEEP" else f"FULL_5Y_DUAL_HYBRID_{_name}"))
    _fnr = _summarize(_fnt, _lbl5)
    _fnr["Session"] = _ses5; _fnr["News policy"] = _name
    _FULL5Y_NEWS_ROWS.append(_fnr)
    if not _fnt.empty:
        _fnl = _fnt.copy(); _fnl.attrs = {}
        _fnl.insert(0, "run_label", _lbl5); _fnl.insert(1, "run_type", "FULL_5Y_NEWS_POLICY")
        _fnl["session_filter"] = _ses5
        _FULL5Y_NEWS_LOGS.append(_fnl)
_FULL5Y_NEWS_DF = pd.DataFrame(_FULL5Y_NEWS_ROWS)
print("\n=== FULL 5-YEAR EVENT-CALENDAR NEWS POLICY AUDIT (OVERLAP 2.0/4.0 & LDN_NY 2.0/2.5 + TSL 1.50x) ===")
print(_FULL5Y_NEWS_DF[["Strategy", "Session", "Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Net PnL", "Max DD (USD)", "%Max DD"]].to_string(index=False))
_FULL5Y_NEWS_DF.drop(columns=[c for c in _FULL5Y_NEWS_DF.columns if "$/oz" in c], errors="ignore").to_csv(REPORT_DIR / "M5_FULL_5Y_NEWS_POLICY_SUMMARY.csv", index=False)
(pd.concat(_FULL5Y_NEWS_LOGS, ignore_index=True, sort=False) if _FULL5Y_NEWS_LOGS else pd.DataFrame()).to_csv(REPORT_DIR / "M5_FULL_5Y_NEWS_POLICY_TRADE_LOG.csv", index=False)

_POLICY_RESULTS = pd.DataFrame(_POLICY_RESULTS)
_POLICY_TRAIN_SELECTIONS = pd.DataFrame(_POLICY_TRAIN_SELECTIONS)
_GRID_OOS_RESULTS = pd.DataFrame(_GRID_OOS_RESULTS)
_GRID_OOS_LEADERBOARD = pd.DataFrame()
if not _GRID_OOS_RESULTS.empty:
    _GRID_OOS_LEADERBOARD = (
        _GRID_OOS_RESULTS.groupby(["Session filter", "SL_ATR", "TP_ATR", "BE"], as_index=False)
        .agg(Fold_Count=("Fold", "nunique"), Trades=("Trades", "sum"),
             Positive_Folds=("Net PnL (USD)", lambda x: int((x > 0).sum())),
             Sum_Net_PnL_USD=("Net PnL (USD)", "sum"),
             Mean_Net_PnL_USD=("Net PnL (USD)", "mean"),
             Worst_Fold_Net_PnL_USD=("Net PnL (USD)", "min"),
             Mean_Ann_Sharpe=("Ann. Sharpe", "mean"),
             Mean_Fold_MaxDD_USD=("Max DD (USD)", "mean"),
             Worst_Fold_MaxDD_USD=("Max DD (USD)", "max"),
             Worst_Fold_MaxDD_Pct=("%Max DD", "max"))
        .sort_values(["Positive_Folds", "Mean_Net_PnL_USD", "Worst_Fold_Net_PnL_USD"],
                     ascending=[False, False, False])
        .reset_index(drop=True)
    )
print("\n=== WALK-FORWARD TRAIN-ONLY PARAMETER SELECTION ===")
print(_POLICY_TRAIN_SELECTIONS.to_string(index=False))
print("\n=== WALK-FORWARD UNTOUCHED TEST-FOLD POLICY RESULTS (ACCOUNT USD) ===")
print(_POLICY_RESULTS[["Fold", "Strategy", "Trades", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Net PnL",
                       "Max DD (USD)", "%Max DD", "TSL Exits (%)", "Risk-gate skips",
                       "Peak-DD-halt skips", "Daily-halt skips"]].to_string(index=False))
if not _POLICY_RESULTS.empty:
    _pol_agg = _POLICY_RESULTS.copy()
    _pol_agg["Policy_Name"] = _pol_agg["Strategy"].str.split("_", n=1).str[1]
    _pol_summary = (
        _pol_agg.groupby("Policy_Name", as_index=False)
        .agg(Folds=("Fold", "nunique"), Trades=("Trades", "sum"),
             Pos_Folds=("Net PnL (USD)", lambda s: int((s > 0).sum())),
             Mean_Ann_Sharpe=("Ann. Sharpe", "mean"),
             Sum_Net_PnL_USD=("Net PnL (USD)", "sum"),
             Worst_Fold_PnL=("Net PnL (USD)", "min"),
             Worst_Fold_MaxDD_Pct=("%Max DD", "max"))
        .sort_values(["Pos_Folds", "Sum_Net_PnL_USD"], ascending=[False, False])
    )
    print("\n=== COMBINED 3-FOLD OOS POLICY SUMMARY (AGGREGATED) ===")
    print(_pol_summary.round(2).to_string(index=False))
print("\n=== ATR GRID ACROSS ALL THREE TEST FOLDS: RETROSPECTIVE RANKING ===")
print("Choosing from this leaderboard uses historical test folds; only the separate prospective holdout is untouched.")
print(_GRID_OOS_LEADERBOARD.head(20).to_string(index=False))
_policy_summary_path = REPORT_DIR / "M5_WALK_FORWARD_POLICY_SUMMARY.csv"
_policy_selection_path = REPORT_DIR / "M5_WALK_FORWARD_TRAIN_SELECTIONS.csv"
_policy_trade_path = REPORT_DIR / "M5_WALK_FORWARD_POLICY_TRADE_LOG.csv"
_grid_summary_path = REPORT_DIR / "M5_WALK_FORWARD_ATR_GRID_SUMMARY.csv"
_grid_leaderboard_path = REPORT_DIR / "M5_WALK_FORWARD_ATR_GRID_LEADERBOARD.csv"
_grid_trade_path = REPORT_DIR / "M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv"
# Do not export per-ounce ledger metrics in account summary files.
_account_only_policy_results = _POLICY_RESULTS.drop(
    columns=[c for c in _POLICY_RESULTS.columns if "$/oz" in c], errors="ignore")
_account_only_grid_results = _GRID_OOS_RESULTS.drop(
    columns=[c for c in _GRID_OOS_RESULTS.columns if "$/oz" in c], errors="ignore")
_account_only_policy_results.to_csv(_policy_summary_path, index=False)
_POLICY_TRAIN_SELECTIONS.to_csv(_policy_selection_path, index=False)
(pd.concat(_POLICY_TRADE_LOGS, ignore_index=True, sort=False) if _POLICY_TRADE_LOGS else pd.DataFrame()).to_csv(_policy_trade_path, index=False)
_account_only_grid_results.to_csv(_grid_summary_path, index=False)
_GRID_OOS_LEADERBOARD.to_csv(_grid_leaderboard_path, index=False)
(pd.concat(_GRID_OOS_TRADE_LOGS, ignore_index=True, sort=False) if _GRID_OOS_TRADE_LOGS else pd.DataFrame()).to_csv(_grid_trade_path, index=False)
print(f"[REPORTS] Wrote policy summary/selection/log and ATR-grid summary/leaderboard/log under {REPORT_DIR}")

# ATR grid heatmaps show mean account Net PnL across folds for session/BE comparisons.
if not _GRID_OOS_RESULTS.empty:
    _grid_plot_data = _GRID_OOS_RESULTS.groupby(["Session filter", "BE", "SL_ATR", "TP_ATR"], as_index=False)["Net PnL (USD)"].mean()
    _grid_fig,_axs=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    _panels=[(0,0,"LONDON_NY","BE_OFF"),(0,1,"LONDON_NY","BE_ON"),(1,0,"LONDON_PLUS_OVERLAP","BE_OFF"),(1,1,"LONDON_PLUS_OVERLAP","BE_ON")]
    for _r,_c,_session,_be in _panels:
        _sub=_grid_plot_data[(_grid_plot_data["Session filter"]==_session)&(_grid_plot_data["BE"]==_be)]
        _pivot=_sub.pivot(index="SL_ATR",columns="TP_ATR",values="Net PnL (USD)"); _ax=_axs[_r,_c]
        if not _pivot.empty:
            _im=_ax.imshow(_pivot.values,aspect="auto",cmap="RdYlGn")
            _ax.set_xticks(range(len(_pivot.columns)),labels=[str(x) for x in _pivot.columns]); _ax.set_yticks(range(len(_pivot.index)),labels=[str(x) for x in _pivot.index])
            for _i in range(_pivot.shape[0]):
                for _j in range(_pivot.shape[1]):
                    _v=_pivot.iloc[_i,_j]
                    if pd.notna(_v): _ax.text(_j,_i,f"{_v:.0f}",ha="center",va="center",fontsize=6)
            _grid_fig.colorbar(_im,ax=_ax,fraction=.046,pad=.04)
        _ax.set_title(f"{_session} | {_be}"); _ax.set_xlabel("TP ATR"); _ax.set_ylabel("SL ATR")
    _grid_fig.suptitle("Walk-forward ATR grid: mean account Net PnL by fold"); plt.show(); plt.close(_grid_fig)

# ---------------------------------------------------------------------------
# D. Prospective unseen-data check
# ---------------------------------------------------------------------------
# D. Prospective unseen-data check: frozen SL=2 / TP=4; both session filters
# ---------------------------------------------------------------------------
_HOLDOUT_START_IDX = int(bt["dt"].searchsorted(FINAL_VALIDATION_START_UTC, side="left"))
_HOLDOUT_END_IDX = int(bt["dt"].searchsorted(bt["dt"].max(), side="right"))
_HOLDOUT_AVAILABLE_END_UTC = pd.Timestamp(bt["dt"].iloc[_HOLDOUT_END_IDX - 1]) if _HOLDOUT_END_IDX else None
_HOLDOUT_BARS = max(0, _HOLDOUT_END_IDX - _HOLDOUT_START_IDX)
_MIN_HOLDOUT_BARS = MIN_PROSPECTIVE_HOLDOUT_BARS
_HOLDOUT_RESULTS = []
_HOLDOUT_TRADE_LOGS = []
_HOLDOUT_CURVES = []
print(f"\n[UNTOUCHED {HOLDOUT_MONTHS}-MONTH CHRONOLOGICAL HOLDOUT] start={FINAL_VALIDATION_START_UTC}; end={_HOLDOUT_AVAILABLE_END_UTC}; bars={_HOLDOUT_BARS:,}")
_holdout_configs = [
    # Tuple: (name, session_mode, sl_atr, tp_atr, late_ny_tp_atr, risk_pct, trail_atr_mult, pre_m, post_m, flatten_lead_min)
    ("FIXED_001_SL2.0_TP2.5_LDN_NY", "LONDON_NY", 2.0, 2.5, None, None, None, 0, None, None),
    ("FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150", "LONDON_NY", 2.0, 2.5, None, None, 1.50, 0, None, None),
    ("FIXED_001_SL2.0_TP2.5_LDN_NY_NEWS60M", "LONDON_NY", 2.0, 2.5, None, None, None, 15, 60, None),
    ("FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150_FLAT15M", "LONDON_NY", 2.0, 2.5, None, None, 1.50, 20, 60, 15),
    ("FIXED_001_SL2.0_TP4.0_OVERLAP", "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, None, None, 0, None, None),
    ("FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150", "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, None, 1.50, 0, None, None),
    ("FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_NEWS60M", "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, None, 1.50, 15, 60, None),
    ("FIXED_001_SL2.0_TP4.0_OVERLAP_TSL150_FLAT15M", "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, None, 1.50, 20, 60, 15),
    ("DYN_2.0PCT_DD15_SL2.0_TP2.5_LDN_NY", "LONDON_NY", 2.0, 2.5, None, 2.0, None, 0, None, None),
    ("DYN_2.0PCT_DD15_SL2.0_TP4.0_OVERLAP_TSL150", "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, 2.0, 1.50, 0, None, None),
    # Dual-Session Hybrid (08-17 UTC Overlap TP=4.0 + 17-21 UTC Late NY TP=2.5) + FundingPips Zero +/-10m News
    ("FIXED_001_DUAL_HYBRID_40_25_TSL150", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 0, None, None),
    ("FIXED_001_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 20, 15, 15),
    ("DYN_2.0PCT_DD15_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, 2.0, 1.50, 20, 15, 15),
    # Fixed-Lot 0.02 & 0.03 Scaling Ablations (standard 0.01 & %risk DYN ablations left intact)
    ("FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150", "LONDON_NY", 2.0, 2.5, None, None, 1.50, 0, None, None),
    ("FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150", "LONDON_NY", 2.0, 2.5, None, None, 1.50, 0, None, None),
    ("FIXED_002_SL2.0_TP4.0_OVERLAP_TSL150", "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, None, 1.50, 0, None, None),
    ("FIXED_003_SL2.0_TP4.0_OVERLAP_TSL150", "LONDON_PLUS_OVERLAP", 2.0, 4.0, None, None, 1.50, 0, None, None),
    ("FIXED_002_DUAL_HYBRID_40_25_TSL150", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 0, None, None),
    ("FIXED_003_DUAL_HYBRID_40_25_TSL150", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 0, None, None),
    ("FIXED_002_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 20, 15, 15),
    ("FIXED_003_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 20, 15, 15),
    # PROMOTED REMEDY #1: M5 + H1 Macro Trend Filter (0.01 / 0.02 / 0.03 + FP_NEWS10M + DYN 2.0%)
    ("FIXED_001_DUAL_HYBRID_H1_TREND_TSL150", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 0, None, None),
    ("FIXED_002_DUAL_HYBRID_H1_TREND_TSL150", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 0, None, None),
    ("FIXED_003_DUAL_HYBRID_H1_TREND_TSL150", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 0, None, None),
    ("FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 20, 15, 15),
    ("DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, 2.0, 1.50, 20, 15, 15),
    # PROMOTED REMEDY #2: M5 + London/NY 15m ORB + H1 Macro Trend Filter (0.01 / 0.02 / 0.03 + FP_NEWS10M + DYN 2.0%)
    ("FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 0, None, None),
    ("FIXED_002_DUAL_HYBRID_ORB_H1_TREND_TSL150", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 0, None, None),
    ("FIXED_003_DUAL_HYBRID_ORB_H1_TREND_TSL150", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 0, None, None),
    ("FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 20, 15, 15),
    ("DYN_2.0PCT_DD15_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, 2.0, 1.50, 20, 15, 15),
    # PROMOTED REMEDY #3: M5 + Adaptive Low-ATR TP 2.5x + 18-Bar Hold (0.01 / 0.02 / 0.03 + FP_NEWS10M + DYN 2.0%)
    ("FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 0, None, None),
    ("FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 0, None, None),
    ("FIXED_003_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 0, None, None),
    ("FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, None, 1.50, 20, 15, 15),
    ("DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M", "DUAL_SESSION_HYBRID", 2.0, 4.0, 2.5, 2.0, 1.50, 20, 15, 15),
]
for _hname, _hses, _hsl, _htp, _hlny_tp, _hrisk, _htsl, _hpre, _hpost, _hflat_lead in _holdout_configs:
    _holdout_label = f"HOLDOUT_12M_{_hname}"
    _hflot = (0.03 if "FIXED_003" in _hname else (0.02 if "FIXED_002" in _hname else None))
    _is_sw_only = "M15_SWEEP_ONLY" in _hname
    _is_sw_comp = ("_SWEEP" in _hname) and (not _is_sw_only)
    _h_use_h1 = "H1_TREND" in _hname
    _h_use_orb = "_ORB_" in _hname
    _h_adap_tp = 2.5 if "ADAP_TP2.5" in _hname else None
    _h_max_hold = 18 if "HOLD18" in _hname else MAX_HOLD
    _holdout_trades = _run_policy_backtest(
        session_filtered=True, session_mode=_hses, indicator_mode=_WF_INDICATOR_MODE,
        use_m15_filter=True, use_asian_filter=True, use_triple_barrier=True,
        sl_atr_mult=_hsl, tp_atr_mult=_htp, late_ny_tp_atr_mult=_hlny_tp, max_hold_bars=_h_max_hold,
        be_trigger_r=1.0, be_lock_r=0.15, trail_atr_mult=_htsl,
        event_pre_pause_minutes=_hpre,
        event_post_pause_minutes=_hpost,
        flatten_before_events=(_hflat_lead is not None),
        event_flatten_lead_minutes=(_hflat_lead if _hflat_lead is not None else 5),
        simulation_start_idx=_HOLDOUT_START_IDX, simulation_end_idx=_HOLDOUT_END_IDX,
        fixed_lot_size=_hflot, risk_per_trade_pct=_hrisk, dd_throttle_pct=15.0, dd_throttle_factor=0.5,
        use_m15_sweep_complement=_is_sw_comp, m15_sweep_only=_is_sw_only,
        use_h1_filter=_h_use_h1, use_orb_complement=_h_use_orb,
        adaptive_low_atr_tp_mult=_h_adap_tp, adaptive_atr_threshold=3.50,
    )
    _holdout_row = _summarize(_holdout_trades, _holdout_label)
    _holdout_row.update({"Session filter": _hses, "Frozen SL_ATR": _hsl, "Frozen TP_ATR": _htp,
                         "Late_NY_TP_ATR": (_hlny_tp if _hlny_tp is not None else np.nan),
                         "Avg Lot": round(float(_holdout_trades["lots"].mean()), 3) if not _holdout_trades.empty else 0.0,
                         "Holdout start": str(pd.Timestamp(DTS[_HOLDOUT_START_IDX])),
                         "Holdout end": str(_HOLDOUT_AVAILABLE_END_UTC), "Holdout bars": _HOLDOUT_BARS})
    _HOLDOUT_RESULTS.append(_holdout_row)
    _hc = _holdout_trades.attrs.get("equity_curve", pd.DataFrame())
    if not _hc.empty:
        _hc = _hc.loc[_hc["bar_idx"] >= _HOLDOUT_START_IDX].copy()
        _hc["Policy"] = _holdout_label
        _HOLDOUT_CURVES.append(_hc)
    if not _holdout_trades.empty:
        _hl = _holdout_trades.copy(); _hl.attrs = {}
        _hl.insert(0, "run_label", _holdout_label)
        _hl.insert(1, "run_type", "CHRONOLOGICAL_12M_HOLDOUT")
        _hl["session_filter"] = _hses; _hl["run_sl_atr"] = _hsl; _hl["run_tp_atr"] = _htp
        _HOLDOUT_TRADE_LOGS.append(_hl)
_HOLDOUT_RESULTS = pd.DataFrame(_HOLDOUT_RESULTS)
print(f"\n=== UNTOUCHED {HOLDOUT_MONTHS}-MONTH CHRONOLOGICAL HOLDOUT RESULTS (ACCOUNT USD) ===")
_holdout_cols = ["Strategy", "Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Net PnL", "Max DD (USD)", "%Max DD", "Avg Lot"]
print(_HOLDOUT_RESULTS[_holdout_cols].to_string(index=False))

# Separate Detailed Holdout Breakdown: PnL, Sharpe, Trades, Long/Short Split, MaxDD & Worst Single-Trade DD (% of Account)
_HOLDOUT_DETAIL_ROWS = []
for _hl_df in _HOLDOUT_TRADE_LOGS:
    _hl_lbl = str(_hl_df["run_label"].iloc[0])
    _hmatch = _HOLDOUT_RESULTS[_HOLDOUT_RESULTS["Strategy"] == _hl_lbl].iloc[0]
    _l_mask = _hl_df["trade_direction"] == "LONG"
    _s_mask = _hl_df["trade_direction"] == "SHORT"
    _HOLDOUT_DETAIL_ROWS.append({
        "Strategy": _hl_lbl,
        "Net PnL (USD)": _hmatch["Net PnL (USD)"],
        "%Net PnL": _hmatch["%Net PnL"],
        "Ann. Sharpe": _hmatch["Ann. Sharpe"],
        "Sharpe": _hmatch["Sharpe (trade-level, nonannualized)"],
        "Trades": int(len(_hl_df)),
        "Long Trades": int(_l_mask.sum()),
        "Short Trades": int(_s_mask.sum()),
        "Long PnL (USD)": round(float(_hl_df.loc[_l_mask, "account_net_pnl"].sum()), 2),
        "Short PnL (USD)": round(float(_hl_df.loc[_s_mask, "account_net_pnl"].sum()), 2),
        "Max DD (USD)": _hmatch["Max DD (USD)"],
        "%Max DD": _hmatch["%Max DD"],
        "Worst Trade Loss (% Acct)": round(float(_hl_df["trade_loss_pct_of_account"].max()), 2),
        "Worst Trade Intra-DD (% Acct)": round(float(_hl_df["intratrade_max_dd_pct"].max()), 2),
    })
_HOLDOUT_DETAIL_DF = pd.DataFrame(_HOLDOUT_DETAIL_ROWS)
if not _HOLDOUT_DETAIL_DF.empty:
    print(f"\n=== UNTOUCHED {HOLDOUT_MONTHS}-MONTH HOLDOUT: DIRECTIONAL & WORST-TRADE RISK BREAKDOWN ===")
    print(_HOLDOUT_DETAIL_DF.to_string(index=False))
    _HOLDOUT_DETAIL_DF.to_csv(REPORT_DIR / "M5_HOLDOUT_12M_DETAILED_BREAKDOWN.csv", index=False)

_HOLDOUT_RESULTS.drop(columns=[c for c in _HOLDOUT_RESULTS.columns if "$/oz" in c], errors="ignore").to_csv(
    REPORT_DIR / "M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_SUMMARY.csv", index=False)
(pd.concat(_HOLDOUT_TRADE_LOGS, ignore_index=True, sort=False) if _HOLDOUT_TRADE_LOGS else pd.DataFrame()).to_csv(
    REPORT_DIR / "M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv", index=False)
if _HOLDOUT_CURVES:
    _hf,_hax=plt.subplots(figsize=(12,4.5),constrained_layout=True)
    for _hc in _HOLDOUT_CURVES:
        _v=_plot_thin(_hc); _hax.plot(_v["dt"],_v["equity_usd"],lw=1.1,label=str(_v["Policy"].iloc[0]))
    _hax.set_title(f"Untouched {HOLDOUT_MONTHS}-Month Chronological Holdout: Equity Curve"); _hax.set_xlabel("UTC time"); _hax.set_ylabel("Equity (USD)")
    _hax.grid(alpha=.2); _hax.legend(fontsize=7,ncol=2); _hf.autofmt_xdate(); plt.show(); plt.close(_hf)
print(f"[HOLDOUT REPORTS] Saved summary and trade log under {REPORT_DIR}")

# Dedicated High-Frequency (>= 200 Trades/Yr) ML-Readiness Audit & Export (for HMM + XGBoost & Cell 3)
HIGH_FREQ_MIN_HOLDOUT_TRADES = 200
_hf_summary = _HOLDOUT_RESULTS[_HOLDOUT_RESULTS["Trades"] >= HIGH_FREQ_MIN_HOLDOUT_TRADES].copy()
_hf_logs = [df for df in _HOLDOUT_TRADE_LOGS if len(df) >= HIGH_FREQ_MIN_HOLDOUT_TRADES]
if not _hf_summary.empty:
    _dev_counts = []
    for _, _r in _hf_summary.iterrows():
        _lbl_r = str(_r["Strategy"])
        _is_fp10 = "FP_NEWS10M" in _lbl_r
        _is_flat = ("FLAT15M" in _lbl_r) or _is_fp10
        _is_news = ("NEWS60M" in _lbl_r) or _is_flat
        _tsl_r = 1.50 if "TSL150" in _lbl_r else None
        _lny_r = (float(_r["Late_NY_TP_ATR"]) if ("Late_NY_TP_ATR" in _r and pd.notna(_r["Late_NY_TP_ATR"])) else None)
        _is_sw_only_r = "M15_SWEEP_ONLY" in _lbl_r
        _is_sw_comp_r = ("_SWEEP" in _lbl_r) and (not _is_sw_only_r)
        _dev_flot = (0.03 if "FIXED_003" in _lbl_r else (0.02 if "FIXED_002" in _lbl_r else None))
        _dev_h1 = "H1_TREND" in _lbl_r
        _dev_orb = "_ORB_" in _lbl_r
        _dev_adap = 2.5 if "ADAP_TP2.5" in _lbl_r else None
        _dev_hold = 18 if "HOLD18" in _lbl_r else MAX_HOLD
        _dev_t = _run_policy_backtest(
            session_filtered=True, session_mode=str(_r["Session filter"]), fixed_lot_size=_dev_flot,
            indicator_mode=_WF_INDICATOR_MODE, use_m15_filter=True, use_asian_filter=True,
            use_triple_barrier=True, sl_atr_mult=float(_r["Frozen SL_ATR"]),
            tp_atr_mult=float(_r["Frozen TP_ATR"]), late_ny_tp_atr_mult=_lny_r, max_hold_bars=_dev_hold,
            be_trigger_r=1.0, be_lock_r=0.15, trail_atr_mult=_tsl_r,
            event_pre_pause_minutes=(20 if (_is_fp10 or _is_flat) else (15 if _is_news else 0)),
            event_post_pause_minutes=(15 if _is_fp10 else (60 if _is_news else None)),
            flatten_before_events=_is_flat, event_flatten_lead_minutes=(15 if (_is_fp10 or _is_flat) else 5),
            simulation_start_idx=0, simulation_end_idx=_HOLDOUT_START_IDX,
            use_m15_sweep_complement=_is_sw_comp_r, m15_sweep_only=_is_sw_only_r,
            use_h1_filter=_dev_h1, use_orb_complement=_dev_orb,
            adaptive_low_atr_tp_mult=_dev_adap, adaptive_atr_threshold=3.50,
        )
        _dev_counts.append(len(_dev_t))
    _hf_summary["Dev_48M_Trades (ML Train Pool)"] = _dev_counts
    _hf_summary["Total_5Y_Trades"] = _hf_summary["Dev_48M_Trades (ML Train Pool)"] + _hf_summary["Trades"]
    print(f"\n=== HIGH-FREQUENCY (>= {HIGH_FREQ_MIN_HOLDOUT_TRADES} TRADES/YR) ML-READINESS AUDIT (HMM + XGBOOST CANDIDATES) ===")
    print(_hf_summary[["Strategy", "Dev_48M_Trades (ML Train Pool)", "Trades", "Total_5Y_Trades", "Win Rate (%)", "Profit Factor", "Ann. Sharpe", "Net PnL (USD)", "%Max DD"]].to_string(index=False))
    _hf_summary.drop(columns=[c for c in _hf_summary.columns if "$/oz" in c], errors="ignore").to_csv(
        REPORT_DIR / "M5_HIGH_FREQ_200PLUS_HOLDOUT_SUMMARY.csv", index=False
    )
    (pd.concat(_hf_logs, ignore_index=True, sort=False) if _hf_logs else pd.DataFrame()).to_csv(
        REPORT_DIR / "M5_HIGH_FREQ_200PLUS_HOLDOUT_TRADE_LOG.csv", index=False
    )
    print(f"[HIGH-FREQ 200+ EXPORT] Saved {len(_hf_summary)} strategies (>=200 trades/yr) for Cell 3 & future HMM/XGBoost.")

# OOS equity and drawdown views: independent curves per fold start at $500.
if _POLICY_CURVES:
    _policy_plot = pd.concat(_POLICY_CURVES, ignore_index=True)
    _policy_colors = {"BASE_BE_OFF":"#78909C", "BASE_BE_ON":"#00E676", "BASE_BE_ON_TSL_135":"#00BFA5", "BASE_BE_ON_TSL_150":"#00C853", "DYN_RISK_15PCT_THROTTLE_BE_ON":"#FF6D00", "DYN_RISK_20PCT_THROTTLE_BE_ON":"#D50000", "DYN_RISK_20PCT_THROTTLE_TSL_150":"#880E4F",
                      "RISK_05PCT_BE_ON":"#29B6F6", "RISK_10PCT_BE_ON":"#42A5F5",
                      "RISK_15PCT_BE_ON":"#1E88E5", "PEAK_DD_HALT_20PCT_BE_ON":"#FFCA28",
                      "DAILY_LOSS_HALT_05PCT_BE_ON":"#EF5350",
                      "COMBINED_RISK10_DD20_DAILY5_BE_ON":"#AB47BC"}
    _wf_fig,(_eq,_dd)=plt.subplots(2,1,figsize=(13,8),sharex=True,gridspec_kw={"height_ratios":[2,1]},constrained_layout=True)
    if isinstance(_POLICY_CURVES,pd.DataFrame): _policy_plot=_POLICY_CURVES.copy()
    elif isinstance(_POLICY_CURVES,pd.Series): _policy_plot=_POLICY_CURVES.to_frame().T
    else: _policy_plot=pd.concat([x.to_frame().T if isinstance(x,pd.Series) else x for x in _POLICY_CURVES],ignore_index=True,sort=False)
    for (_fold,_policy),_curve in _policy_plot.groupby(["Fold","Policy"],sort=False,dropna=False):
        _policy=str(_policy); _suffix=_policy.split("_",1)[1] if "_" in _policy else _policy; _color=_policy_colors.get(_suffix,"#78909C")
        _curve=_plot_thin(_curve); _eq.plot(_curve["dt"],_curve["equity_usd"],color=_color,lw=.75,label=f"{_fold} {_policy}"); _dd.plot(_curve["dt"],-_curve["drawdown_usd"],color=_color,lw=.65)
    _eq.set_title("Out-of-sample equity; folds are separate accounts"); _eq.set_ylabel("USD"); _eq.grid(alpha=.2); _eq.legend(fontsize=5,ncol=2)
    _dd.set_title("Walk-forward drawdown from running peak"); _dd.set_ylabel("USD"); _dd.grid(alpha=.2)
    _wf_fig.autofmt_xdate(); plt.show(); plt.close(_wf_fig)
```

### Cell 4 Output

```text
[NEWS CALENDAR] C:\GoldRegime_X\data\raw\US_High_Impact_Calendar.csv; 3,086 HIGH-impact events; source offset UTC+2; known 08:30 ET anchors match=99.3% (median offset=+2h)
[NEWS CALENDAR WARNING] 2 anchor rows disagree with the configured offset; the known 08:30 ET rows are corrected from the release date, and the affected source rows are printed below.
[NEWS CALENDAR] Correcting 2 known 08:30 ET anchor timestamp(s) to their scheduled Eastern Time release; rows:
            Time        Event_Name
2025.11.20 14:30 Unemployment Rate
2025.11.20 14:30  Nonfarm Payrolls
[NEWS CALENDAR] UTC coverage: 2021-01-04 14:45:00+00:00 through 2026-12-30 15:30:00+00:00; event types=37
[WALK-FORWARD CONFIG] mode=ROLLING (18m train); session=LONDON_NY; indicator=ATR_REL_VOL_ADX; MIN_ATR_FILTER=$2.10
[WALK-FORWARD] WF1: train ends before 2023-11-29 21:05:00+00:00; test 2023-11-29 21:05:00+00:00 through 2024-07-11 08:40:00+00:00; frozen SL=1.50, TP=3.00
[WALK-FORWARD] WF2: train ends before 2024-07-11 08:45:00+00:00; test 2024-07-11 08:45:00+00:00 through 2025-02-19 23:25:00+00:00; frozen SL=1.50, TP=3.00
[WALK-FORWARD] WF3: train ends before 2025-02-19 23:30:00+00:00; test 2025-02-19 23:30:00+00:00 through 2025-12-11 21:45:00+00:00; frozen SL=1.50, TP=2.00

=== EVENT-CALENDAR NEWS POLICIES (WALK-FORWARD TEST FOLDS) ===
Fold                 News policy  Trades  Net PnL (USD)  %Net PnL  Max DD (USD)  %Max DD  Profit Factor  Ann. Sharpe  Insolvency Stops  TSL Exits (%)  Calendar events in fold
 WF1             NO_NEWS_CONTROL      94          41.06      8.21         30.08     5.57           1.24         1.06                 0          17.02                      315
 WF1    FP_ZERO_FLAT10M_PAUSE10M      84          -3.17     -0.63         42.37     8.19           0.98        -0.09                 0          17.86                      315
 WF1             ENTRY_PAUSE_30M      81          26.52      5.30         28.78     5.59           1.18         0.77                 0          19.75                      315
 WF1             ENTRY_PAUSE_60M      67           8.33      1.67         24.74     4.74           1.07         0.28                 0          19.40                      315
 WF1 FLATTEN_5M_BEFORE_30M_PAUSE      81          23.06      4.61         31.91     6.20           1.15         0.67                 0          18.52                      315
 WF1 FLATTEN_5M_BEFORE_60M_PAUSE      67           4.87      0.97         24.74     4.76           1.04         0.17                 0          17.91                      315
 WF1         FLATTEN_ONLY_5M_PRE      97          37.38      7.48         31.27     5.85           1.22         0.97                 0          16.49                      315
 WF2             NO_NEWS_CONTROL      85          36.33      7.27         26.29     5.06           1.22         1.00                 0          16.47                      307
 WF2    FP_ZERO_FLAT10M_PAUSE10M      77          20.37      4.07         33.80     6.50           1.14         0.61                 0          18.18                      307
 WF2             ENTRY_PAUSE_30M      74          -8.43     -1.69         33.80     6.50           0.95        -0.26                 0          14.86                      307
 WF2             ENTRY_PAUSE_60M      65         -17.50     -3.50         40.32     7.76           0.87        -0.58                 0          13.85                      307
 WF2 FLATTEN_5M_BEFORE_30M_PAUSE      74          -4.91     -0.98         33.80     6.50           0.97        -0.15                 0          14.86                      307
 WF2 FLATTEN_5M_BEFORE_60M_PAUSE      65         -13.99     -2.80         40.32     7.76           0.90        -0.47                 0          13.85                      307
 WF2         FLATTEN_ONLY_5M_PRE      87          37.76      7.55         26.29     5.06           1.24         1.06                 0          16.09                      307
 WF3             NO_NEWS_CONTROL     142         -19.37     -3.87        113.53    19.74           0.96        -0.22                 0           2.82                      387
 WF3    FP_ZERO_FLAT10M_PAUSE10M     127         -36.08     -7.22         98.53    17.52           0.91        -0.47                 0           2.36                      387
 WF3             ENTRY_PAUSE_30M     122          -8.64     -1.73         85.24    14.82           0.98        -0.11                 0           2.46                      387
 WF3             ENTRY_PAUSE_60M     116          -1.02     -0.20         95.86    16.12           1.00        -0.01                 0           2.59                      387
 WF3 FLATTEN_5M_BEFORE_30M_PAUSE     122         -22.47     -4.49         85.24    15.18           0.94        -0.29                 0           2.46                      387
 WF3 FLATTEN_5M_BEFORE_60M_PAUSE     116         -14.85     -2.97         95.86    16.50           0.96        -0.20                 0           2.59                      387
 WF3         FLATTEN_ONLY_5M_PRE     144         -25.14     -5.03        108.67    18.99           0.95        -0.29                 0           2.08                      387

=== FULL 5-YEAR EVENT-CALENDAR NEWS POLICY AUDIT (OVERLAP 2.0/4.0 & LDN_NY 2.0/2.5 + TSL 1.50x) ===
                                    Strategy             Session  Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Net PnL  Max DD (USD)  %Max DD
                FULL_5Y_NEWS_NO_NEWS_CONTROL LONDON_PLUS_OVERLAP     663         54.75           1.34         1.12         717.25    143.45        281.39    35.19
       FULL_5Y_NEWS_FP_ZERO_FLAT10M_PAUSE10M LONDON_PLUS_OVERLAP     584         53.77           1.24         0.77         456.62     91.32        261.07    36.43
                FULL_5Y_NEWS_ENTRY_PAUSE_30M LONDON_PLUS_OVERLAP     569         53.60           1.28         0.89         544.56    108.91        255.56    35.66
                FULL_5Y_NEWS_ENTRY_PAUSE_60M LONDON_PLUS_OVERLAP     504         52.78           1.27         0.78         458.11     91.62        244.22    36.35
    FULL_5Y_NEWS_FLATTEN_5M_BEFORE_60M_PAUSE LONDON_PLUS_OVERLAP     504         52.98           1.26         0.74         434.29     86.86        244.22    36.67
   FULL_5Y_NEWS_FLATTEN_15M_BEFORE_60M_PAUSE LONDON_PLUS_OVERLAP     497         52.72           1.22         0.66         376.71     75.34        248.63    37.72
              FULL_5Y_LDN_NY_NO_NEWS_CONTROL           LONDON_NY     795         55.22           1.30         1.21         779.20    155.84        283.21    33.27
     FULL_5Y_LDN_NY_FP_ZERO_FLAT10M_PAUSE10M           LONDON_NY     708         54.94           1.27         1.02         606.91    121.38        246.85    30.85
              FULL_5Y_LDN_NY_ENTRY_PAUSE_60M           LONDON_NY     618         54.05           1.27         0.96         573.47    114.69        244.91    32.38
 FULL_5Y_LDN_NY_FLATTEN_15M_BEFORE_60M_PAUSE           LONDON_NY     611         54.01           1.24         0.84         480.50     96.10        247.36    33.42
         FULL_5Y_DUAL_HYBRID_NO_NEWS_CONTROL DUAL_SESSION_HYBRID     791         55.25           1.35         1.26         884.20    176.84        274.72    33.10
FULL_5Y_DUAL_HYBRID_FP_ZERO_FLAT10M_PAUSE10M DUAL_SESSION_HYBRID     705         54.89           1.29         1.01         652.04    130.41        252.88    33.02

=== WALK-FORWARD TRAIN-ONLY PARAMETER SELECTION ===
Fold               Train start       Train end exclusive                Test start                  Test end  Selected SL_ATR  Selected TP_ATR  Training plateau score  Selection fallback used
 WF1 2022-05-29 22:00:00+00:00 2023-11-29 21:05:00+00:00 2023-11-29 21:05:00+00:00 2024-07-11 08:40:00+00:00              1.5              3.0                  2.2345                    False
 WF2 2023-01-11 08:40:00+00:00 2024-07-11 08:45:00+00:00 2024-07-11 08:45:00+00:00 2025-02-19 23:25:00+00:00              1.5              3.0                  1.7223                    False
 WF3 2023-08-20 23:00:00+00:00 2025-02-19 23:30:00+00:00 2025-02-19 23:30:00+00:00 2025-12-11 21:45:00+00:00              1.5              2.0                  1.0655                    False

=== WALK-FORWARD UNTOUCHED TEST-FOLD POLICY RESULTS (ACCOUNT USD) ===
Fold                              Strategy  Trades  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Net PnL  Max DD (USD)  %Max DD  TSL Exits (%)  Risk-gate skips  Peak-DD-halt skips  Daily-halt skips
 WF1                       WF1_BASE_BE_OFF      93           1.17         0.81          33.66      6.73         44.75     8.15           0.00                0                   0                 0
 WF1                        WF1_BASE_BE_ON      93           1.16         0.70          26.92      5.38         35.73     6.62           0.00                0                   0                 0
 WF1                WF1_BASE_BE_ON_TSL_135      94           1.17         0.80          29.61      5.92         36.08     6.78          25.53                0                   0                 0
 WF1                WF1_BASE_BE_ON_TSL_150      94           1.24         1.06          41.06      8.21         30.08     5.57          17.02                0                   0                 0
 WF1     WF1_DYN_RISK_15PCT_THROTTLE_BE_ON      93           1.21         0.91          38.97      7.79         34.09     6.16           0.00                0                   0                 0
 WF1     WF1_DYN_RISK_20PCT_THROTTLE_BE_ON      93           1.04         0.19          10.53      2.11         75.34    13.65           0.00                0                   0                 0
 WF1   WF1_DYN_RISK_20PCT_THROTTLE_TSL_150      94           1.10         0.49          27.34      5.47         73.46    13.32          17.02                0                   0                 0
 WF1                  WF1_RISK_05PCT_BE_ON      93           1.16         0.70          26.92      5.38         35.73     6.62           0.00                0                   0                 0
 WF1                  WF1_RISK_10PCT_BE_ON      93           1.16         0.70          26.92      5.38         35.73     6.62           0.00                0                   0                 0
 WF1          WF1_PEAK_DD_HALT_20PCT_BE_ON      93           1.16         0.70          26.92      5.38         35.73     6.62           0.00                0                   0                 0
 WF1       WF1_DAILY_LOSS_HALT_05PCT_BE_ON      93           1.16         0.70          26.92      5.38         35.73     6.62           0.00                0                   0                 0
 WF1 WF1_COMBINED_RISK10_DD20_DAILY5_BE_ON      93           1.16         0.70          26.92      5.38         35.73     6.62           0.00                0                   0                 0
 WF2                       WF2_BASE_BE_OFF      83           1.08         0.38          14.61      2.92         46.06     8.86           0.00                0                   0                 0
 WF2                        WF2_BASE_BE_ON      85           1.18         0.78          28.36      5.67         35.96     6.92           0.00                0                   0                 0
 WF2                WF2_BASE_BE_ON_TSL_135      85           1.26         1.17          42.71      8.54         23.99     4.61          20.00                0                   0                 0
 WF2                WF2_BASE_BE_ON_TSL_150      85           1.22         1.00          36.33      7.27         26.29     5.06          16.47                0                   0                 0
 WF2     WF2_DYN_RISK_15PCT_THROTTLE_BE_ON      85           1.18         0.78          28.36      5.67         35.96     6.92           0.00                0                   0                 0
 WF2     WF2_DYN_RISK_20PCT_THROTTLE_BE_ON      85           1.18         0.78          43.13      8.63         52.86    10.17           0.00                0                   0                 0
 WF2   WF2_DYN_RISK_20PCT_THROTTLE_TSL_150      85           1.19         0.86          46.05      9.21         43.20     8.31          16.47                0                   0                 0
 WF2                  WF2_RISK_05PCT_BE_ON      85           1.18         0.78          28.36      5.67         35.96     6.92           0.00                0                   0                 0
 WF2                  WF2_RISK_10PCT_BE_ON      85           1.18         0.78          28.36      5.67         35.96     6.92           0.00                0                   0                 0
 WF2          WF2_PEAK_DD_HALT_20PCT_BE_ON      85           1.18         0.78          28.36      5.67         35.96     6.92           0.00                0                   0                 0
 WF2       WF2_DAILY_LOSS_HALT_05PCT_BE_ON      85           1.18         0.78          28.36      5.67         35.96     6.92           0.00                0                   0                 0
 WF2 WF2_COMBINED_RISK10_DD20_DAILY5_BE_ON      85           1.18         0.78          28.36      5.67         35.96     6.92           0.00                0                   0                 0
 WF3                       WF3_BASE_BE_OFF     141           0.97        -0.17         -15.31     -3.06        120.65    20.58           0.00                0                   0                 0
 WF3                        WF3_BASE_BE_ON     142           0.95        -0.25         -21.93     -4.39        113.98    19.89           0.00                0                   0                 0
 WF3                WF3_BASE_BE_ON_TSL_135     142           0.96        -0.21         -18.18     -3.64        112.70    19.59           7.04                0                   0                 0
 WF3                WF3_BASE_BE_ON_TSL_150     142           0.96        -0.22         -19.37     -3.87        113.53    19.74           2.82                0                   0                 0
 WF3     WF3_DYN_RISK_15PCT_THROTTLE_BE_ON     142           0.95        -0.25         -21.93     -4.39        113.98    19.89           0.00                0                   0                 0
 WF3     WF3_DYN_RISK_20PCT_THROTTLE_BE_ON     142           0.95        -0.25         -21.93     -4.39        113.98    19.89           0.00                0                   0                 0
 WF3   WF3_DYN_RISK_20PCT_THROTTLE_TSL_150     142           0.96        -0.22         -19.37     -3.87        113.53    19.74           2.82                0                   0                 0
 WF3                  WF3_RISK_05PCT_BE_ON     141           0.95        -0.29         -24.75     -4.95        111.17    19.59           0.00                2                   0                 0
 WF3                  WF3_RISK_10PCT_BE_ON     142           0.95        -0.25         -21.93     -4.39        113.98    19.89           0.00                0                   0                 0
 WF3          WF3_PEAK_DD_HALT_20PCT_BE_ON     142           0.95        -0.25         -21.93     -4.39        113.98    19.89           0.00                0                   0                 0
 WF3       WF3_DAILY_LOSS_HALT_05PCT_BE_ON     142           0.95        -0.25         -21.93     -4.39        113.98    19.89           0.00                0                   0                 0
 WF3 WF3_COMBINED_RISK10_DD20_DAILY5_BE_ON     142           0.95        -0.25         -21.93     -4.39        113.98    19.89           0.00                0                   0                 0

=== COMBINED 3-FOLD OOS POLICY SUMMARY (AGGREGATED) ===
                      Policy_Name  Folds  Trades  Pos_Folds  Mean_Ann_Sharpe  Sum_Net_PnL_USD  Worst_Fold_PnL  Worst_Fold_MaxDD_Pct
               BASE_BE_ON_TSL_150      3     321          2             0.61            58.02          -19.37                 19.74
               BASE_BE_ON_TSL_135      3     321          2             0.59            54.14          -18.18                 19.59
  DYN_RISK_20PCT_THROTTLE_TSL_150      3     321          2             0.38            54.02          -19.37                 19.74
    DYN_RISK_15PCT_THROTTLE_BE_ON      3     320          2             0.48            45.40          -21.93                 19.89
                       BASE_BE_ON      3     320          2             0.41            33.35          -21.93                 19.89
COMBINED_RISK10_DD20_DAILY5_BE_ON      3     320          2             0.41            33.35          -21.93                 19.89
      DAILY_LOSS_HALT_05PCT_BE_ON      3     320          2             0.41            33.35          -21.93                 19.89
         PEAK_DD_HALT_20PCT_BE_ON      3     320          2             0.41            33.35          -21.93                 19.89
                 RISK_10PCT_BE_ON      3     320          2             0.41            33.35          -21.93                 19.89
                      BASE_BE_OFF      3     317          2             0.34            32.96          -15.31                 20.58
    DYN_RISK_20PCT_THROTTLE_BE_ON      3     320          2             0.24            31.73          -21.93                 19.89
                 RISK_05PCT_BE_ON      3     319          2             0.40            30.53          -24.75                 19.59

=== ATR GRID ACROSS ALL THREE TEST FOLDS: RETROSPECTIVE RANKING ===
Choosing from this leaderboard uses historical test folds; only the separate prospective holdout is untouched.
     Session filter  SL_ATR  TP_ATR     BE  Fold_Count  Trades  Positive_Folds  Sum_Net_PnL_USD  Mean_Net_PnL_USD  Worst_Fold_Net_PnL_USD  Mean_Ann_Sharpe  Mean_Fold_MaxDD_USD  Worst_Fold_MaxDD_USD  Worst_Fold_MaxDD_Pct
          LONDON_NY    2.00     2.0  BE_ON           3     322               3           103.14         34.380000                   18.16         0.650000            63.723333                121.67                 18.52
          LONDON_NY    1.75     2.5  BE_ON           3     318               3           102.33         34.110000                   16.89         0.586667            62.273333                117.54                 17.57
          LONDON_NY    2.00     1.5  BE_ON           3     329               3            98.38         32.793333                    9.20         0.676667            66.916667                123.20                 18.63
          LONDON_NY    2.00     2.5  BE_ON           3     317               3            96.43         32.143333                   19.98         0.536667            75.373333                143.58                 20.75
          LONDON_NY    2.00     1.5 BE_OFF           3     325               3            90.95         30.316667                   10.12         0.680000            66.170000                120.96                 18.88
          LONDON_NY    1.75     3.0  BE_ON           3     317               3            86.71         28.903333                   15.76         0.463333            68.546667                123.84                 18.47
          LONDON_NY    2.00     2.0 BE_OFF           3     321               3            84.40         28.133333                   19.48         0.553333            69.883333                134.32                 20.60
          LONDON_NY    2.00     3.0  BE_ON           3     316               3            81.96         27.320000                   10.32         0.426667            84.633333                157.71                 22.47
          LONDON_NY    2.00     2.5 BE_OFF           3     316               3            73.11         24.370000                    5.74         0.423333            80.376667                148.48                 21.79
          LONDON_NY    1.25     2.5  BE_ON           3     325               3            61.55         20.516667                   18.88         0.466667            55.730000                105.75                 16.96
          LONDON_NY    1.25     4.0  BE_ON           3     324               3            61.10         20.366667                    2.35         0.340000            63.233333                105.75                 16.46
... [65 middle output lines omitted; full data in reports_part_*.md] ...
                             HOLDOUT_12M_FIXED_001_DUAL_HYBRID_40_25_TSL150         693.97    138.79         2.58    2.57     261          118           143          152.20           541.76        160.73    30.44                      13.23                          18.25
                  HOLDOUT_12M_FIXED_001_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M         486.21     97.24         1.93    1.92     243          112           131           48.69           437.51        177.72    33.86                      13.69                          18.89
            HOLDOUT_12M_DYN_2.0PCT_DD15_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M         495.30     99.06         1.95    1.94     243          112           131           60.57           434.73        177.72    33.86                      13.69                          18.89
                            HOLDOUT_12M_FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150        1131.37    226.27         2.33    2.32     261          118           143          223.38           907.99        344.34    62.24                      30.14                          41.59
                            HOLDOUT_12M_FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150        1697.06    339.41         2.33    2.32     261          118           143          335.06          1361.99        516.52    89.07                      50.97                          78.92
                           HOLDOUT_12M_FIXED_002_SL2.0_TP4.0_OVERLAP_TSL150        1107.27    221.45         2.25    2.25     197           96           101          123.92           983.35        356.64    63.03                      28.69                          39.58
                           HOLDOUT_12M_FIXED_003_SL2.0_TP4.0_OVERLAP_TSL150        1660.90    332.18         2.25    2.25     197           96           101          185.87          1475.03        534.97    89.35                      46.94                          78.77
                             HOLDOUT_12M_FIXED_002_DUAL_HYBRID_40_25_TSL150        1387.94    277.59         2.58    2.57     261          118           143          304.41          1083.53        321.47    58.12                      28.64                          39.52
                             HOLDOUT_12M_FIXED_003_DUAL_HYBRID_40_25_TSL150        2081.90    416.38         2.58    2.57     261          118           143          456.61          1625.29        482.20    83.40                      46.83                          68.40
                  HOLDOUT_12M_FIXED_002_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M         972.41    194.48         1.93    1.92     243          112           131           97.39           875.02        355.44    64.65                      30.90                          42.64
                  HOLDOUT_12M_FIXED_003_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M        1458.62    291.72         1.93    1.92     243          112           131          146.08          1312.54        533.15    92.78                      60.75                          85.37
                          HOLDOUT_12M_FIXED_001_DUAL_HYBRID_H1_TREND_TSL150         530.87    106.17         2.44    2.43     164           62           102           73.53           457.34        103.27    19.25                       8.09                          11.61
                          HOLDOUT_12M_FIXED_002_DUAL_HYBRID_H1_TREND_TSL150        1061.73    212.35         2.44    2.43     164           62           102          147.06           914.68        206.54    36.82                      15.34                          24.72
                          HOLDOUT_12M_FIXED_003_DUAL_HYBRID_H1_TREND_TSL150        1592.60    318.52         2.44    2.43     164           62           102          220.58          1372.02        309.81    52.91                      21.89                          39.65
               HOLDOUT_12M_FIXED_001_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M         350.88     70.18         1.72    1.72     153           59            94           33.53           317.35        116.58    22.25                       9.26                          12.01
         HOLDOUT_12M_DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M         343.00     68.60         1.68    1.67     153           59            94           33.53           309.47        116.58    22.25                       9.26                          12.01
                      HOLDOUT_12M_FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150         476.92     95.38         1.75    1.75     295          127           168          -36.08           513.00        179.03    32.53                      10.03                          13.05
                      HOLDOUT_12M_FIXED_002_DUAL_HYBRID_ORB_H1_TREND_TSL150         953.83    190.77         1.75    1.75     295          127           168          -72.16          1026.00        358.06    59.61                      22.34                          32.29
                      HOLDOUT_12M_FIXED_003_DUAL_HYBRID_ORB_H1_TREND_TSL150        1430.75    286.15         1.75    1.75     295          127           168         -108.24          1538.99        537.09    82.50                      37.79                          63.50
           HOLDOUT_12M_FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M         224.25     44.85         0.85    0.85     275          120           155          -79.76           304.01        287.87    53.26                      15.52                          15.52
     HOLDOUT_12M_DYN_2.0PCT_DD15_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M         224.25     44.85         0.85    0.85     275          120           155          -79.76           304.01        287.87    53.26                      15.52                          15.52
                 HOLDOUT_12M_FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150         713.81    142.76         2.50    2.49     255          114           141          157.48           556.33        214.16    40.92                      11.95                          20.13
                 HOLDOUT_12M_FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150        1427.63    285.53         2.50    2.49     255          114           141          314.97          1112.66        428.33    78.36                      30.19                          50.97
                 HOLDOUT_12M_FIXED_003_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150        -500.00   -100.00        -3.49   -1.75      25           13            12           23.56          -523.56        569.95   100.00                     100.00                         100.00
      HOLDOUT_12M_FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M         454.59     90.92         1.70    1.70     238          108           130           57.90           396.69        229.84    43.92                      12.37                          20.84
HOLDOUT_12M_DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M         478.97     95.79         1.77    1.77     238          108           130           78.87           400.10        229.84    43.92                      12.37                          20.84

[HOLDOUT REPORTS] Saved summary and trade log under c:\GoldRegime_X\pipeline_verification_bundle\reports

=== HIGH-FREQUENCY (>= 200 TRADES/YR) ML-READINESS AUDIT (HMM + XGBOOST CANDIDATES) ===
                                                                   Strategy  Dev_48M_Trades (ML Train Pool)  Trades  Total_5Y_Trades  Win Rate (%)  Profit Factor  Ann. Sharpe  Net PnL (USD)  %Max DD
                                   HOLDOUT_12M_FIXED_001_SL2.0_TP2.5_LDN_NY                             533     261              794         56.32           1.43         2.24         543.32    32.69
                            HOLDOUT_12M_FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150                             534     261              795         56.32           1.45         2.33         565.69    32.69
                           HOLDOUT_12M_FIXED_001_SL2.0_TP2.5_LDN_NY_NEWS60M                             396     221              617         54.30           1.36         1.75         404.10    32.44
                    HOLDOUT_12M_FIXED_001_SL2.0_TP2.5_LDN_NY_TSL150_FLAT15M                             391     220              611         54.09           1.31         1.57         346.93    32.86
                             HOLDOUT_12M_DYN_2.0PCT_DD15_SL2.0_TP2.5_LDN_NY                             533     261              794         56.32           1.42         2.22         546.09    32.69
                             HOLDOUT_12M_FIXED_001_DUAL_HYBRID_40_25_TSL150                             530     261              791         56.32           1.55         2.58         693.97    30.44
                  HOLDOUT_12M_FIXED_001_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M                             462     243              705         55.14           1.40         1.93         486.21    33.86
            HOLDOUT_12M_DYN_2.0PCT_DD15_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M                             462     243              705         55.14           1.41         1.95         495.30    33.86
                            HOLDOUT_12M_FIXED_002_SL2.0_TP2.5_LDN_NY_TSL150                             534     261              795         56.32           1.45         2.33        1131.37    62.24
                            HOLDOUT_12M_FIXED_003_SL2.0_TP2.5_LDN_NY_TSL150                             534     261              795         56.32           1.45         2.33        1697.06    89.07
                             HOLDOUT_12M_FIXED_002_DUAL_HYBRID_40_25_TSL150                             530     261              791         56.32           1.55         2.58        1387.94    58.12
                             HOLDOUT_12M_FIXED_003_DUAL_HYBRID_40_25_TSL150                             530     261              791         56.32           1.55         2.58        2081.90    83.40
                  HOLDOUT_12M_FIXED_002_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M                             462     243              705         55.14           1.40         1.93         972.41    64.65
                  HOLDOUT_12M_FIXED_003_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M                             462     243              705         55.14           1.40         1.93        1458.62    92.78
                      HOLDOUT_12M_FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150                             535     295              830         51.86           1.31         1.75         476.92    32.53
                      HOLDOUT_12M_FIXED_002_DUAL_HYBRID_ORB_H1_TREND_TSL150                             535     295              830         51.86           1.31         1.75         953.83    59.61
                      HOLDOUT_12M_FIXED_003_DUAL_HYBRID_ORB_H1_TREND_TSL150                             535     295              830         51.86           1.31         1.75        1430.75    82.50
           HOLDOUT_12M_FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M                             470     275              745         50.55           1.15         0.85         224.25    53.26
     HOLDOUT_12M_DYN_2.0PCT_DD15_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M                             470     275              745         50.55           1.15         0.85         224.25    53.26
                 HOLDOUT_12M_FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150                             523     255              778         53.73           1.52         2.50         713.81    40.92
                 HOLDOUT_12M_FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150                             523     255              778         53.73           1.52         2.50        1427.63    78.36
      HOLDOUT_12M_FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M                             457     238              695         52.94           1.35         1.70         454.59    43.92
HOLDOUT_12M_DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M                             457     238              695         52.94           1.37         1.77         478.97    43.92
[HIGH-FREQ 200+ EXPORT] Saved 23 strategies (>=200 trades/yr) for Cell 3 & future HMM/XGBoost.
```

---
