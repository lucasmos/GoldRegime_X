# Reports Audit Summary (Part 6/6)

### M5_MONTE_CARLO_RESHUFFLING_AUDIT.csv (TOP 60 OF 3,960 ROWS | 1818.4 KB)

```csv
Source Log,Strategy Group,Lot Size,PnL Field,Method,Block Length (trades),Trades,Long Trades,Short Trades,Long PnL (USD),Short PnL (USD),Long Win Rate (%),Short Win Rate (%),Simulations,Loss Rate (%),Avg Win (USD),Avg Loss (USD),Max Consecutive Losses,Trade PnL Lag1 Autocorrelation,Trade PnL Skewness,Trade PnL Excess Kurtosis,Historical Net PnL (USD),Historical Trade Sharpe,Historical Ann. Sharpe,Median MC Ann. Sharpe,P05 MC Ann. Sharpe,Logged Account Net PnL (USD),Historical Trade-Close MaxDD (%),Median Terminal Equity (USD),P05 Terminal Equity (USD),P95 Terminal Equity (USD),P(ending above start) (%),Ruin Probability (%),Median Trade-Close MaxDD (%),P95 Trade-Close MaxDD (%),P(Trade-Close DD < 15%) (%),P(Trade-Close DD < 30%) (%),Costs,Caveat
M5_WALK_FORWARD_POLICY_TRADE_LOG.csv,WF2_BASE_BE_ON_TSL_135 | WF2,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,85,41,44,24.19,18.52,56.1,52.27,5000,45.88,4.4462,-4.1492,4,0.0203,0.3,-0.7292,42.71,0.9,1.17,1.18,0.02,42.71,3.76,542.77,500.84,588.44,95.54,0.0,4.2,6.43,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF2_LONDON_NY_GRID_SL1.50_TP2.50_BE_ON | WF2 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,85,41,44,20.33,18.66,56.1,52.27,5000,45.88,4.3654,-4.1492,4,0.0177,0.2004,-1.0715,38.99,0.83,1.08,1.05,-0.22,38.99,3.62,537.62,492.15,589.07,91.2,0.0,4.18,6.74,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP3.50_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,96,53,43,15.24,40.48,58.49,65.12,5000,38.54,3.1226,-3.4734,5,0.0652,1.4157,2.3657,55.72,1.19,1.53,1.52,0.2,55.72,3.97,555.02,507.25,604.38,97.04,0.0,4.34,6.89,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF2_LONDON_NY_GRID_SL1.50_TP2.00_BE_ON | WF2 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,86,41,45,16.25,20.13,56.1,51.11,5000,46.51,4.3689,-4.1147,4,-0.0642,-0.072,-1.3254,36.38,0.81,1.06,1.05,-0.19,36.38,4.19,535.81,493.23,582.4,91.34,0.0,4.33,6.97,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP2.50_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,96,53,43,9.89,31.34,58.49,65.12,5000,38.54,2.8769,-3.4734,5,0.0748,0.7795,0.1228,41.23,1.01,1.29,1.3,0.06,41.23,4.18,541.24,502.02,580.82,95.94,0.0,4.48,7.07,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.25_TP1.50_BE_ON | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,85,45,40,25.88,6.88,64.44,52.5,5000,41.18,3.5177,-4.0893,4,-0.0647,-0.0852,-1.1927,32.76,0.83,1.07,1.04,-0.21,32.76,4.84,531.66,493.41,574.3,91.38,0.0,4.35,7.17,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_NEWS_POLICY_TRADE_LOG.csv,WF2_NO_NEWS_CONTROL | WF2,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,85,41,44,22.06,14.27,56.1,52.27,5000,45.88,4.3075,-4.1492,4,0.0173,0.3423,-0.6677,36.33,0.77,1.0,0.97,-0.2,36.33,4.2,534.77,492.62,583.1,90.94,0.0,4.53,7.18,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.25_TP1.50_BE_OFF | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,84,45,39,21.29,13.78,57.78,48.72,5000,46.43,4.3163,-4.0813,4,-0.0427,-0.1017,-1.4442,35.06,0.85,1.09,1.08,-0.23,35.06,5.14,534.73,492.83,579.23,91.0,0.0,4.5,7.19,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.00_TP1.50_BE_ON | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,IID_PERMUTATION,,86,46,40,19.51,22.58,58.7,65.0,5000,38.37,3.0804,-3.6717,4,0.0479,0.1212,-1.1329,42.1,1.17,1.5,1.5,1.5,42.1,4.99,542.1,542.1,542.1,100.0,0.0,4.55,7.21,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_POLICY_TRADE_LOG.csv,WF2_BASE_BE_ON_TSL_150 | WF2,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,85,41,44,22.06,14.27,56.1,52.27,5000,45.88,4.3075,-4.1492,4,0.0173,0.3423,-0.6677,36.33,0.77,1.0,0.97,-0.18,36.33,4.2,535.04,493.14,583.6,91.16,0.0,4.55,7.31,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP4.00_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,95,53,42,0.5,43.43,58.49,66.67,5000,37.89,2.798,-3.3653,5,0.1642,1.322,1.8375,43.93,1.03,1.32,1.3,-0.2,43.93,4.4,543.38,493.86,599.88,92.0,0.0,4.58,7.41,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP3.00_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,96,53,43,8.86,33.73,58.49,65.12,5000,38.54,2.8999,-3.4734,5,0.0826,1.1323,1.3184,42.58,0.98,1.26,1.26,-0.03,42.58,4.38,542.23,498.85,585.19,94.54,0.0,4.59,7.46,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_NEWS_POLICY_TRADE_LOG.csv,WF1_ENTRY_PAUSE_30M | WF1,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,81,45,36,-12.29,38.82,60.0,61.11,5000,39.51,3.5454,-4.6001,4,0.0007,0.5264,0.0217,26.52,0.6,0.77,0.74,-0.43,26.52,4.3,525.77,486.12,569.45,85.28,0.0,4.56,7.46,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_NEWS_POLICY_TRADE_LOG.csv,WF1_ENTRY_PAUSE_60M | WF1,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,67,35,32,-8.17,16.5,60.0,59.38,5000,40.3,3.1774,-4.3987,4,-0.0534,0.6676,0.6998,8.33,0.22,0.28,0.31,-0.68,8.33,4.04,509.22,481.57,535.01,72.12,0.0,4.59,7.49,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF2_LONDON_NY_GRID_SL1.50_TP2.50_BE_OFF | WF2 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,84,40,44,26.34,19.59,50.0,47.73,5000,51.19,5.308,-3.993,4,0.0012,0.1713,-1.2754,45.93,0.94,1.23,1.21,-0.2,45.93,4.56,544.94,492.79,604.36,92.06,0.0,4.53,7.5,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP2.00_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,97,54,43,16.66,30.94,57.41,65.12,5000,39.18,3.0324,-3.4555,5,0.1869,0.5877,-0.38,47.6,1.17,1.51,1.52,-0.12,47.6,4.67,547.54,496.21,598.8,93.38,0.0,4.37,7.57,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP1.50_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,IID_PERMUTATION,,99,55,44,21.48,23.95,56.36,63.64,5000,40.4,3.1147,-3.4583,5,0.0899,0.165,-1.1212,45.43,1.19,1.53,1.53,1.53,45.43,5.18,545.43,545.43,545.43,100.0,0.0,4.83,7.62,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.25_TP1.50_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,98,54,44,32.09,7.58,62.96,52.27,5000,41.84,3.5079,-3.9092,5,0.0017,-0.0719,-1.1792,39.67,0.95,1.23,1.27,-0.01,39.67,5.0,540.46,499.56,577.83,94.86,0.0,4.67,7.71,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.00_TP2.00_BE_ON | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,IID_PERMUTATION,,85,46,39,7.53,28.37,58.7,66.67,5000,37.65,2.884,-3.6549,4,0.1127,0.587,-0.3119,35.9,0.94,1.21,1.21,1.21,35.9,5.53,535.9,535.9,535.9,100.0,0.0,4.98,7.78,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.00_TP1.50_BE_ON | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,10.0,86,46,40,19.51,22.58,58.7,65.0,5000,38.37,3.0804,-3.6717,4,0.0479,0.1212,-1.1329,42.1,1.17,1.5,1.54,-0.27,42.1,4.99,542.99,492.35,592.15,91.9,0.0,3.98,7.79,99.94,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.00_TP1.50_BE_ON | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,5.0,86,46,40,19.51,22.58,58.7,65.0,5000,38.37,3.0804,-3.6717,4,0.0479,0.1212,-1.1329,42.1,1.17,1.5,1.5,-0.32,42.1,4.99,542.0,491.09,594.46,90.68,0.0,4.12,7.8,99.96,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.50_TP1.50_BE_OFF | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,83,45,38,19.51,25.55,60.0,55.26,5000,42.17,4.3073,-4.6198,4,-0.1103,-0.3318,-1.2377,45.06,1.03,1.32,1.33,-0.04,45.06,4.98,544.71,498.37,595.0,94.36,0.0,4.85,7.85,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP2.00_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,IID_PERMUTATION,,97,54,43,16.66,30.94,57.41,65.12,5000,39.18,3.0324,-3.4555,5,0.1869,0.5877,-0.38,47.6,1.17,1.51,1.51,1.51,47.6,4.67,547.6,547.6,547.6,100.0,0.0,4.95,7.88,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.25_TP1.50_BE_ON | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,10.0,85,45,40,25.88,6.88,64.44,52.5,5000,41.18,3.5177,-4.0893,4,-0.0647,-0.0852,-1.1927,32.76,0.83,1.07,1.07,-0.36,32.76,4.84,532.57,488.97,580.52,88.5,0.0,4.52,7.88,99.98,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_NEWS_POLICY_TRADE_LOG.csv,WF1_FLATTEN_5M_BEFORE_60M_PAUSE | WF1,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,67,35,32,-11.63,16.5,57.14,59.38,5000,41.79,3.2205,-4.3119,4,-0.0595,0.7052,0.7252,4.87,0.13,0.17,0.18,-0.87,4.87,4.07,505.18,476.55,530.77,62.2,0.0,4.75,7.88,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.00_TP1.50_BE_ON | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,86,46,40,19.51,22.58,58.7,65.0,5000,38.37,3.0804,-3.6717,4,0.0479,0.1212,-1.1329,42.1,1.17,1.5,1.56,-0.38,42.1,4.99,543.04,489.15,594.05,90.16,0.0,4.17,7.93,99.98,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_NEWS_POLICY_TRADE_LOG.csv,WF2_FLATTEN_ONLY_5M_PRE | WF2,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,87,42,45,36.56,1.2,59.52,46.67,5000,47.13,4.1801,-3.7689,6,0.003,0.3797,-0.4584,37.76,0.81,1.06,1.09,-0.31,37.76,4.2,538.23,488.76,590.8,89.28,0.0,4.82,8.03,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.25_TP1.50_BE_OFF | WF1 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,97,54,43,30.81,14.48,57.41,48.84,5000,46.39,4.2618,-3.9183,5,0.0152,-0.1089,-1.4158,45.29,1.04,1.34,1.35,0.06,45.29,4.99,545.08,502.16,586.16,95.9,0.0,5.05,8.13,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF2_LONDON_NY_GRID_SL1.50_TP2.00_BE_ON | WF2 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,10.0,86,41,45,16.25,20.13,56.1,51.11,5000,46.51,4.3689,-4.1147,4,-0.0642,-0.072,-1.3254,36.38,0.81,1.06,1.03,-0.35,36.38,4.19,535.05,487.95,590.88,88.8,0.0,4.95,8.17,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.50_TP1.50_BE_ON | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,84,45,39,20.59,12.24,64.44,58.97,5000,38.1,3.5209,-4.6957,4,-0.1654,-0.313,-0.9994,32.83,0.78,1.01,1.04,-0.32,32.83,5.04,533.59,489.27,576.01,88.88,0.0,4.89,8.21,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP4.00_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,IID_PERMUTATION,,95,53,42,0.5,43.43,58.49,66.67,5000,37.89,2.798,-3.3653,5,0.1642,1.322,1.8375,43.93,1.03,1.32,1.32,1.32,43.93,4.4,543.93,543.93,543.93,100.0,0.0,5.16,8.24,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_POLICY_TRADE_LOG.csv,WF2_BASE_BE_ON_TSL_135 | WF2,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,10.0,85,41,44,24.19,18.52,56.1,52.27,5000,45.88,4.4462,-4.1492,4,0.0203,0.3,-0.7292,42.71,0.9,1.17,1.16,-0.24,42.71,3.76,541.97,491.34,595.89,91.44,0.0,4.94,8.25,99.96,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.00_TP2.00_BE_ON | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,10.0,85,46,39,7.53,28.37,58.7,66.67,5000,37.65,2.884,-3.6549,4,0.1127,0.587,-0.3119,35.9,0.94,1.21,1.23,-0.67,35.9,5.53,535.87,481.27,593.83,85.38,0.0,4.31,8.28,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP2.50_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,IID_PERMUTATION,,96,53,43,9.89,31.34,58.49,65.12,5000,38.54,2.8769,-3.4734,5,0.0748,0.7795,0.1228,41.23,1.01,1.29,1.29,1.29,41.23,4.18,541.23,541.23,541.23,100.0,0.0,5.25,8.31,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP1.50_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,99,55,44,21.48,23.95,56.36,63.64,5000,40.4,3.1147,-3.4583,5,0.0899,0.165,-1.1212,45.43,1.19,1.53,1.59,-0.25,45.43,5.18,546.21,492.23,592.97,92.3,0.0,4.54,8.32,99.96,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF2_LONDON_NY_GRID_SL1.50_TP2.50_BE_ON | WF2 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,10.0,85,41,44,20.33,18.66,56.1,52.27,5000,45.88,4.3654,-4.1492,4,0.0177,0.2004,-1.0715,38.99,0.83,1.08,1.03,-0.34,38.99,3.62,536.87,487.57,597.23,88.54,0.0,4.89,8.35,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP4.00_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,10.0,95,53,42,0.5,43.43,58.49,66.67,5000,37.89,2.798,-3.3653,5,0.1642,1.322,1.8375,43.93,1.03,1.32,1.34,-0.39,43.93,4.4,544.49,488.71,603.61,90.36,0.0,4.71,8.36,99.96,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.00_TP2.00_BE_ON | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,85,46,39,7.53,28.37,58.7,66.67,5000,37.65,2.884,-3.6549,4,0.1127,0.587,-0.3119,35.9,0.94,1.21,1.2,-0.79,35.9,5.53,534.92,477.34,596.8,82.84,0.0,4.35,8.39,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF2_LONDON_NY_GRID_SL1.50_TP2.00_BE_OFF | WF2 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,86,41,45,18.06,16.04,51.22,46.67,5000,51.16,4.9847,-3.9831,4,-0.073,-0.0429,-1.449,34.1,0.74,0.97,0.96,-0.37,34.1,5.58,533.73,486.35,583.12,88.64,0.0,5.12,8.41,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.25_TP2.00_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,96,53,43,26.33,11.03,60.38,53.49,5000,42.71,3.5602,-3.8647,5,0.0709,0.3463,-0.7132,37.36,0.84,1.08,1.09,-0.36,37.36,4.52,537.12,488.35,589.35,89.62,0.0,5.26,8.42,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP3.50_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,IID_PERMUTATION,,96,53,43,15.24,40.48,58.49,65.12,5000,38.54,3.1226,-3.4734,5,0.0652,1.4157,2.3657,55.72,1.19,1.53,1.53,1.53,55.72,3.97,555.72,555.72,555.72,100.0,0.0,5.24,8.45,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP3.50_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,10.0,96,53,43,15.24,40.48,58.49,65.12,5000,38.54,3.1226,-3.4734,5,0.0652,1.4157,2.3657,55.72,1.19,1.53,1.53,-0.1,55.72,3.97,555.2,496.94,618.52,93.78,0.0,4.7,8.45,99.98,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP3.00_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,IID_PERMUTATION,,96,53,43,8.86,33.73,58.49,65.12,5000,38.54,2.8999,-3.4734,5,0.0826,1.1323,1.3184,42.58,0.98,1.26,1.26,1.26,42.58,4.38,542.58,542.58,542.58,100.0,0.0,5.44,8.47,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP1.50_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,10.0,99,55,44,21.48,23.95,56.36,63.64,5000,40.4,3.1147,-3.4583,5,0.0899,0.165,-1.1212,45.43,1.19,1.53,1.59,-0.17,45.43,5.18,547.03,494.81,592.44,93.14,0.0,4.24,8.56,99.86,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_NEWS_POLICY_TRADE_LOG.csv,WF1_FLATTEN_5M_BEFORE_30M_PAUSE | WF1,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,81,45,36,-15.76,38.82,57.78,61.11,5000,40.74,3.5882,-4.5204,4,0.0101,0.5547,0.0327,23.06,0.52,0.67,0.64,-0.61,23.06,4.91,522.07,480.41,566.77,79.42,0.0,5.0,8.58,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.00_TP2.00_BE_ON | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,5.0,85,46,39,7.53,28.37,58.7,66.67,5000,37.65,2.884,-3.6549,4,0.1127,0.587,-0.3119,35.9,0.94,1.21,1.18,-0.63,35.9,5.53,534.7,482.66,596.54,85.22,0.0,4.55,8.61,99.92,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF2_LONDON_NY_GRID_SL1.50_TP2.50_BE_OFF | WF2 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,10.0,84,40,44,26.34,19.59,50.0,47.73,5000,51.19,5.308,-3.993,4,0.0012,0.1713,-1.2754,45.93,0.94,1.23,1.18,-0.26,45.93,4.56,543.85,490.68,607.51,91.18,0.0,5.01,8.69,99.98,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_NEWS_POLICY_TRADE_LOG.csv,WF1_FLATTEN_ONLY_5M_PRE | WF1,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,97,54,43,-5.73,43.11,53.7,58.14,5000,44.33,3.8505,-3.9662,3,-0.0819,0.5559,0.3217,37.38,0.76,0.97,0.98,-0.27,37.38,4.62,537.62,490.21,582.99,90.5,0.0,5.09,8.75,99.94,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.00_TP4.00_BE_ON | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,IID_PERMUTATION,,84,46,38,-15.08,38.61,58.7,68.42,5000,36.9,2.5118,-3.5352,4,0.0739,1.4256,2.4484,23.53,0.6,0.77,0.77,0.77,23.53,8.25,523.53,523.53,523.53,100.0,0.0,5.56,8.78,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP2.00_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,10.0,97,54,43,16.66,30.94,57.41,65.12,5000,39.18,3.0324,-3.4555,5,0.1869,0.5877,-0.38,47.6,1.17,1.51,1.53,-0.29,47.6,4.67,547.68,490.98,602.32,92.34,0.0,4.49,8.8,99.92,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.00_TP2.50_BE_ON | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,IID_PERMUTATION,,85,46,39,-5.99,27.55,58.7,66.67,5000,37.65,2.6136,-3.6549,4,-0.0223,0.7617,0.1906,21.57,0.58,0.74,0.74,0.74,21.57,6.39,521.57,521.57,521.57,100.0,0.0,5.57,8.81,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.00_TP1.50_BE_OFF | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,IID_PERMUTATION,,85,46,39,12.47,17.02,50.0,46.15,5000,51.76,4.3745,-3.4059,4,0.0388,0.1733,-1.4665,29.49,0.77,0.98,0.98,0.98,29.49,5.46,529.49,529.49,529.49,100.0,0.0,5.63,8.82,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.25_TP1.50_BE_ON | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,IID_PERMUTATION,,85,45,40,25.88,6.88,64.44,52.5,5000,41.18,3.5177,-4.0893,4,-0.0647,-0.0852,-1.1927,32.76,0.83,1.07,1.07,1.07,32.76,4.84,532.76,532.76,532.76,100.0,0.0,5.61,8.83,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_POLICY_TRADE_LOG.csv,WF2_BASE_BE_ON_TSL_150 | WF2,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,10.0,85,41,44,22.06,14.27,56.1,52.27,5000,45.88,4.3075,-4.1492,4,0.0173,0.3423,-0.6677,36.33,0.77,1.0,0.99,-0.39,36.33,4.2,535.81,486.16,590.93,87.86,0.0,5.19,8.84,99.96,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF2_LONDON_NY_GRID_SL1.50_TP1.50_BE_ON | WF2 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,89,42,47,-7.21,27.42,54.76,59.57,5000,42.7,3.49,-4.1523,4,-0.0858,-0.3209,-1.2095,20.21,0.5,0.66,0.68,-0.62,20.21,4.84,520.8,480.31,559.07,79.72,0.0,5.0,8.85,99.96,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP1.50_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,5.0,99,55,44,21.48,23.95,56.36,63.64,5000,40.4,3.1147,-3.4583,5,0.0899,0.165,-1.1212,45.43,1.19,1.53,1.56,-0.29,45.43,5.18,545.63,491.09,600.03,91.3,0.0,4.57,8.88,99.94,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_NEWS_POLICY_TRADE_LOG.csv,WF2_NO_NEWS_CONTROL | WF2,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,10.0,85,41,44,22.06,14.27,56.1,52.27,5000,45.88,4.3075,-4.1492,4,0.0173,0.3423,-0.6677,36.33,0.77,1.0,0.95,-0.4,36.33,4.2,534.69,485.98,590.66,87.14,0.0,5.24,8.89,99.98,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_PLUS_OVERLAP_GRID_SL1.25_TP1.50_BE_OFF | WF1 | LONDON_PLUS_OVERLAP,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,10.0,84,45,39,21.29,13.78,57.78,48.72,5000,46.43,4.3163,-4.0813,4,-0.0427,-0.1017,-1.4442,35.06,0.85,1.09,1.12,-0.48,35.06,5.14,535.75,485.02,587.59,87.18,0.0,4.89,8.91,99.92,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF1_LONDON_NY_GRID_SL1.00_TP2.50_BE_ON | WF1 | LONDON_NY,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,10.0,96,53,43,9.89,31.34,58.49,65.12,5000,38.54,2.8769,-3.4734,5,0.0748,0.7795,0.1228,41.23,1.01,1.29,1.29,-0.38,41.23,4.18,540.61,488.11,592.15,89.94,0.0,4.73,8.92,99.92,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv,WF2_LONDON_PLUS_OVERLAP_GRID_SL1.25_TP2.50_BE_ON | WF2 | LONDON_PLUS_OVERLAP,0.01,net_pnl,MOVING_BLOCK_BOOTSTRAP,20.0,77,42,35,5.68,4.35,50.0,57.14,5000,46.75,3.9207,-4.1867,4,-0.0863,0.4537,-0.9519,10.03,0.23,0.3,0.29,-0.77,10.03,4.61,509.4,474.38,545.44,66.62,0.0,5.31,8.93,100.0,100.0,Embedded in net_pnl; not re-estimated,"Fixed observed trade dollar PnL; no equity-resizing, execution uncertainty, or intratrade mark-to-market DD"
```

### M15_STANDALONE_SLEEVE_ABLATION_TRADE_LOG.csv (Trade Log Digest | 4,590 rows | 1843.1 KB)
- **Runs:** 5 | **Date Span (exit_dt):** `2021-12-16 14:15:00+00:00 -> 2026-12-10 21:15:00+00:00`
- **Exit Reasons:** `{'SL': 1782, 'TIME': 888, 'TSL': 774, 'TP': 570, 'BE': 249, 'DAILY_CLOSE_FLAT': 246}`

```csv
run_label,trade_direction,dt,exit_dt,entry_price,exit_price,lots,exit_reason,net_pnl,account_balance_after
M15_DONCH20_H1_TREND_SL1.5_TP3.0_TSL150,LONG,2026-12-09 15:15:00+00:00,2026-12-09 15:30:00+00:00,3808.56,3794.9925,0.01,SL,-13.8675,697.9391
M15_DONCH12_H1_TREND_SL1.5_TP3.0_TSL150,LONG,2026-12-10 13:30:00+00:00,2026-12-10 13:30:00+00:00,3801.88,3785.3543,0.01,SL,-16.8257,395.8616
M15_DONCH20_H1_TREND_SL1.5_TP3.0_TSL150,LONG,2026-12-10 13:30:00+00:00,2026-12-10 13:30:00+00:00,3801.88,3785.3543,0.01,SL,-16.8257,681.1134
M15_DONCH12_H1_TREND_SL1.5_TP3.0_TSL150,SHORT,2026-12-10 17:30:00+00:00,2026-12-10 20:15:00+00:00,3716.14,3696.75,0.01,TIME,19.09,414.9516
M15_DONCH20_H1_TREND_SL1.5_TP3.0_TSL150,SHORT,2026-12-10 17:30:00+00:00,2026-12-10 21:15:00+00:00,3716.14,3685.78,0.01,TIME,30.06,711.1734
```

### M5_2022_2024_REMEDY_ABLATION_TRADE_LOG.csv (Trade Log Digest | 8,722 rows | 5027.9 KB)
- **Runs:** 12 | **Date Span (exit_dt):** `2021-12-15 15:35:00+00:00 -> 2026-12-10 19:00:00+00:00`
- **Exit Reasons:** `{'TIME': 3873, 'SL': 2408, 'TSL': 1333, 'TP': 1073, 'DAILY_CLOSE_FLAT': 35}`

```csv
run_label,trade_direction,dt,exit_dt,entry_price,exit_price,lots,exit_reason,net_pnl,account_balance_after,drawdown_pct_at_exit
REMEDY_ABL_3C_M5_PLUS_ORB_PLUS_H1_TREND_TSL150,SHORT,2026-12-10 17:50:00+00:00,2026-12-10 18:45:00+00:00,3723.6,3722.86,0.01,TIME,0.44,1246.7364,0.4273
REMEDY_ABL_4B_M5_PLUS_SQUEEZE_DUAL_HYBRID_TSL150,SHORT,2026-12-10 17:50:00+00:00,2026-12-10 18:45:00+00:00,3723.6,3722.86,0.01,TIME,0.44,1263.6196,3.3268
REMEDY_ABL_4C_M5_PLUS_SQUEEZE_PLUS_H1_TREND_TSL150,SHORT,2026-12-10 17:50:00+00:00,2026-12-10 18:45:00+00:00,3723.6,3722.86,0.01,TIME,0.44,1265.0371,2.7215
REMEDY_ABL_2B_M5_ADAPTIVE_TP2.5_LOW_ATR_HOLD18,SHORT,2026-12-10 17:50:00+00:00,2026-12-10 19:00:00+00:00,3723.6,3704.95,0.01,TP,18.35,1405.2521,0.0
REMEDY_ABL_5_COMBO_M5_ORB_H1_NO12_16_ADAP_TP25,SHORT,2026-12-10 17:50:00+00:00,2026-12-10 19:00:00+00:00,3723.6,3704.95,0.01,TP,18.35,1341.88,0.0
```

### M5_ABLATION_TRADE_LOG.csv (Trade Log Digest | 41,493 rows | 22664.3 KB)
- **Runs:** 44 | **Date Span (exit_dt):** `2021-12-14 14:55:00+00:00 -> 2025-12-11 15:40:00+00:00`
- **Exit Reasons:** `{'TIME': 18307, 'SL': 11497, 'TP': 6932, 'BE': 4660, 'DAILY_CLOSE_FLAT': 97}`

```csv
run_label,trade_direction,dt,exit_dt,entry_price,exit_price,lots,exit_reason,net_pnl,account_balance_after,drawdown_pct_at_exit
A2_SESSION_BE_ON,LONG,2025-12-11 15:05:00+00:00,2025-12-11 15:35:00+00:00,4233.9,4245.2,0.01,TIME,11.0,527.3905,16.5223
A2_LONDON_PLUS_OVERLAP_BE_OFF,LONG,2025-12-11 15:05:00+00:00,2025-12-11 15:35:00+00:00,4233.9,4245.2,0.01,TIME,11.0,639.97,16.7876
A2_LONDON_PLUS_OVERLAP_BE_ON,LONG,2025-12-11 15:05:00+00:00,2025-12-11 15:35:00+00:00,4233.9,4245.2,0.01,TIME,11.0,487.6426,20.8474
A3_M15_BE_OFF,LONG,2025-12-11 15:05:00+00:00,2025-12-11 15:40:00+00:00,4233.9,4250.1964,0.01,TP,15.9964,457.7057,21.8521
A3_M15_BE_ON,LONG,2025-12-11 15:05:00+00:00,2025-12-11 15:40:00+00:00,4233.9,4250.1964,0.01,TP,15.9964,427.1466,19.8088
```

### M5_DELAYED_ATR_TSL_TRADE_LOG.csv (Trade Log Digest | 2,652 rows | 1498.6 KB)
- **Runs:** 4 | **Date Span (exit_dt):** `2021-12-15 15:35:00+00:00 -> 2026-12-10 17:15:00+00:00`
- **Exit Reasons:** `{'TIME': 1366, 'SL': 669, 'TSL': 385, 'TP': 181, 'BE': 51}`

```csv
run_label,trade_direction,dt,exit_dt,entry_price,exit_price,lots,exit_reason,net_pnl,account_balance_after,drawdown_pct_at_exit
TSL_DIAGNOSTIC_BE_ON + TSL 1.50x ATR,SHORT,2026-12-10 14:45:00+00:00,2026-12-10 15:40:00+00:00,3764.99,3751.53,0.01,TSL,13.16,1206.5239,1.4851
TSL_DIAGNOSTIC_BE_ON + TSL 1.25x ATR,SHORT,2026-12-10 16:20:00+00:00,2026-12-10 16:40:00+00:00,3751.07,3737.637,0.01,TSL,13.133,1105.3068,0.468
TSL_DIAGNOSTIC_BE_ON + TSL 1.35x ATR,SHORT,2026-12-10 16:20:00+00:00,2026-12-10 16:40:00+00:00,3751.07,3738.5983,0.01,TSL,12.1717,1112.2934,0.5506
TSL_DIAGNOSTIC_BE_ON + TSL 1.50x ATR,SHORT,2026-12-10 16:20:00+00:00,2026-12-10 16:40:00+00:00,3751.07,3740.0404,0.01,TSL,10.7296,1217.2536,0.6205
TSL_DIAGNOSTIC_BE_ON (No TSL),SHORT,2026-12-10 16:20:00+00:00,2026-12-10 17:15:00+00:00,3751.07,3726.87,0.01,TIME,23.9,1198.9594,0.0
```

### M5_DYNAMIC_RISK_TRADE_LOG.csv (Trade Log Digest | 18,006 rows | 10155.1 KB)
- **Runs:** 25 | **Date Span (exit_dt):** `2021-12-15 15:35:00+00:00 -> 2026-12-10 19:00:00+00:00`
- **Exit Reasons:** `{'TIME': 8643, 'SL': 4668, 'TP': 2547, 'TSL': 1728, 'BE': 344, 'DAILY_CLOSE_FLAT': 76}`

```csv
run_label,trade_direction,dt,exit_dt,entry_price,exit_price,lots,exit_reason,net_pnl,account_balance_after,drawdown_pct_at_exit
DYN_DYN_2.0PCT_DD15_SL2.0_TP2.5_LDN_NY,SHORT,2026-12-10 17:50:00+00:00,2026-12-10 18:45:00+00:00,3723.6,3722.86,0.01,TIME,0.44,1471.0093,0.9729
DYN_FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150,SHORT,2026-12-10 17:50:00+00:00,2026-12-10 19:00:00+00:00,3723.6,3704.95,0.01,TP,18.35,1405.2521,0.0
DYN_FIXED_002_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150,SHORT,2026-12-10 17:50:00+00:00,2026-12-10 19:00:00+00:00,3723.6,3704.95,0.02,TP,36.7,2310.5043,0.0
DYN_FIXED_003_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150,SHORT,2026-12-10 17:50:00+00:00,2026-12-10 19:00:00+00:00,3723.6,3704.95,0.03,TP,55.05,3215.7564,0.0
DYN_DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150,SHORT,2026-12-10 17:50:00+00:00,2026-12-10 19:00:00+00:00,3723.6,3704.95,0.01,TP,18.35,1507.4725,0.3029
```

### M5_ECON_VOL_FULL_5Y_TRADE_LOG.csv (Trade Log Digest | 70,188 rows | 42480.4 KB)
- **Runs:** 108 | **Date Span (exit_dt):** `2021-12-15 15:15:00+00:00 -> 2026-12-10 19:25:00+00:00`
- **Exit Reasons:** `{'TIME': 32200, 'SL': 17917, 'TP': 9138, 'TSL': 8647, 'NEWS_FLAT': 1642, 'BE': 362}`

```csv
run_label,trade_direction,dt,exit_dt,entry_price,exit_price,lots,exit_reason,net_pnl,account_balance_after,drawdown_pct_at_exit
FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M__HURST_GK_CAP,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,1156.8657,1.5857
FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M__GARCH_H1_HURST_CAP,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,1210.3432,1.5167
DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M__BASELINE,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,1095.2346,2.7463
DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M__HURST_GK_CAP,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,1097.8393,4.4377
DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M__GARCH_H1_HURST_CAP,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,1153.5832,5.4505
```

### M5_ECON_VOL_HOLDOUT_TRADE_LOG.csv (Trade Log Digest | 62,178 rows | 37943.2 KB)
- **Runs:** 288 | **Date Span (exit_dt):** `2025-12-12 14:55:00+00:00 -> 2026-12-10 19:25:00+00:00`
- **Exit Reasons:** `{'TIME': 27249, 'SL': 16633, 'TP': 9113, 'TSL': 7325, 'NEWS_FLAT': 1114, 'DAILY_CLOSE_FLAT': 439}`

```csv
run_label,trade_direction,dt,exit_dt,entry_price,exit_price,lots,exit_reason,net_pnl,account_balance_after,drawdown_pct_at_exit
DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M__GARCH_M5_DESEAS,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,837.2182,3.4824
DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M__GARCH_H1_BROADCAST,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,1013.3332,1.6593
DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M__HAR_RV_GATE,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,1044.4418,3.5855
DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M__HURST_GK_CAP,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,1074.905,4.2113
DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M__GARCH_H1_HURST_CAP,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,1090.2275,4.4673
```

### M5_FULL_5Y_NEWS_POLICY_TRADE_LOG.csv (Trade Log Digest | 7,549 rows | 4331.9 KB)
- **Runs:** 12 | **Date Span (exit_dt):** `2021-12-15 15:15:00+00:00 -> 2026-12-10 19:25:00+00:00`
- **Exit Reasons:** `{'TIME': 3614, 'SL': 1849, 'TSL': 902, 'TP': 888, 'NEWS_FLAT': 278, 'DAILY_CLOSE_FLAT': 18}`

```csv
run_label,trade_direction,dt,exit_dt,entry_price,exit_price,lots,exit_reason,net_pnl,account_balance_after,drawdown_pct_at_exit
FULL_5Y_DUAL_HYBRID_FP_ZERO_FLAT10M_PAUSE10M,SHORT,2026-12-10 16:20:00+00:00,2026-12-10 16:40:00+00:00,3751.07,3740.0404,0.01,TSL,10.7296,1146.5536,0.6585
FULL_5Y_LDN_NY_NO_NEWS_CONTROL,SHORT,2026-12-10 17:50:00+00:00,2026-12-10 18:45:00+00:00,3723.6,3722.86,0.01,TIME,0.44,1279.1982,0.4165
FULL_5Y_DUAL_HYBRID_NO_NEWS_CONTROL,SHORT,2026-12-10 17:50:00+00:00,2026-12-10 18:45:00+00:00,3723.6,3722.86,0.01,TIME,0.44,1384.1954,0.5146
FULL_5Y_LDN_NY_FP_ZERO_FLAT10M_PAUSE10M,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,1106.9139,0.6267
FULL_5Y_DUAL_HYBRID_FP_ZERO_FLAT10M_PAUSE10M,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,1152.0429,0.6023
```

### M5_HIGH_FREQ_200PLUS_HOLDOUT_TRADE_LOG.csv (Trade Log Digest | 5,922 rows | 3602.3 KB)
- **Runs:** 23 | **Date Span (exit_dt):** `2025-12-12 14:55:00+00:00 -> 2026-12-10 19:25:00+00:00`
- **Exit Reasons:** `{'TIME': 2516, 'SL': 1598, 'TP': 933, 'TSL': 672, 'NEWS_FLAT': 124, 'DAILY_CLOSE_FLAT': 53}`

```csv
run_label,trade_direction,dt,exit_dt,entry_price,exit_price,lots,exit_reason,net_pnl,account_balance_after,drawdown_pct_at_exit
HOLDOUT_12M_FIXED_003_DUAL_HYBRID_40_25_TSL150_FP_NEWS10M,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.03,TSL,16.4679,1958.6182,1.0579
HOLDOUT_12M_FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,724.2521,2.0208
HOLDOUT_12M_DYN_2.0PCT_DD15_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,724.2521,2.0208
HOLDOUT_12M_FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,954.5921,2.2856
HOLDOUT_12M_DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,978.9707,0.8111
```

### M5_INDICATOR_ABLATION_TRADE_LOG.csv (Trade Log Digest | 6,909 rows | 3930.7 KB)
- **Runs:** 10 | **Date Span (exit_dt):** `2021-12-14 15:35:00+00:00 -> 2025-12-10 16:10:00+00:00`
- **Exit Reasons:** `{'TIME': 4198, 'SL': 1879, 'TP': 549, 'BE': 261, 'DAILY_CLOSE_FLAT': 22}`

```csv
run_label,trade_direction,dt,exit_dt,entry_price,exit_price,lots,exit_reason,net_pnl,account_balance_after,drawdown_pct_at_exit
IND_ADX_DMI_SL2.0_TP4.0_BE_ON,SHORT,2025-12-10 15:15:00+00:00,2025-12-10 16:10:00+00:00,4194.54,4194.01,0.01,TIME,0.23,681.4834,21.5027
IND_ATR_REL_VOL_ADX_SL2.0_TP4.0_BE_OFF,SHORT,2025-12-10 15:15:00+00:00,2025-12-10 16:10:00+00:00,4194.54,4194.01,0.01,TIME,0.23,676.7229,18.444
IND_ATR_REL_VOL_ADX_SL2.0_TP4.0_BE_ON,SHORT,2025-12-10 15:15:00+00:00,2025-12-10 16:10:00+00:00,4194.54,4194.01,0.01,TIME,0.23,708.405,17.9256
IND_DONCHIAN_POSITION_SL2.0_TP4.0_BE_OFF,SHORT,2025-12-10 15:15:00+00:00,2025-12-10 16:10:00+00:00,4194.54,4194.01,0.01,TIME,0.23,555.0171,23.3765
IND_DONCHIAN_POSITION_SL2.0_TP4.0_BE_ON,SHORT,2025-12-10 15:15:00+00:00,2025-12-10 16:10:00+00:00,4194.54,4194.01,0.01,TIME,0.23,540.2634,21.4312
```

### M5_M15_SWEEP_ABLATION_TRADE_LOG.csv (Trade Log Digest | 4,577 rows | 2619.5 KB)
- **Runs:** 6 | **Date Span (exit_dt):** `2021-12-15 15:35:00+00:00 -> 2026-12-11 16:10:00+00:00`
- **Exit Reasons:** `{'TIME': 2184, 'SL': 1288, 'TP': 679, 'TSL': 412, 'DAILY_CLOSE_FLAT': 12, 'INSOLVENCY_STOP': 2}`

```csv
run_label,trade_direction,dt,exit_dt,entry_price,exit_price,lots,exit_reason,net_pnl,account_balance_after,drawdown_pct_at_exit
SWEEP_ABL_M5_PLUS_M15_SWEEP_LDN_NY_SL2.0_TP2.5_TSL150,SHORT,2026-12-10 17:50:00+00:00,2026-12-10 18:45:00+00:00,3723.6,3722.86,0.01,TIME,0.44,641.1221,0.8276
SWEEP_ABL_M5_ONLY_DUAL_HYBRID_40_25_TSL150,SHORT,2026-12-10 17:50:00+00:00,2026-12-10 18:45:00+00:00,3723.6,3722.86,0.01,TIME,0.44,1384.1954,0.5146
SWEEP_ABL_M5_PLUS_M15_SWEEP_DUAL_HYBRID_40_25_TSL150,SHORT,2026-12-10 17:50:00+00:00,2026-12-10 18:45:00+00:00,3723.6,3722.86,0.01,TIME,0.44,704.2525,1.0065
SWEEP_ABL_M5_PLUS_M15_SWEEP_LDN_NY_SL2.0_TP2.5_TSL150,LONG,2026-12-11 15:15:00+00:00,2026-12-11 16:10:00+00:00,3690.46,3705.48,0.01,TIME,14.72,655.8421,0.0183
SWEEP_ABL_M5_PLUS_M15_SWEEP_DUAL_HYBRID_40_25_TSL150,LONG,2026-12-11 15:15:00+00:00,2026-12-11 16:10:00+00:00,3690.46,3705.48,0.01,TIME,14.72,718.9725,0.0167
```

### M5_PROSPECTIVE_FROZEN_2x4_HOLDOUT_TRADE_LOG.csv (Trade Log Digest | 8,053 rows | 4898.4 KB)
- **Runs:** 36 | **Date Span (exit_dt):** `2025-12-12 14:55:00+00:00 -> 2026-12-10 19:25:00+00:00`
- **Exit Reasons:** `{'TIME': 3544, 'SL': 2148, 'TP': 1149, 'TSL': 960, 'NEWS_FLAT': 147, 'DAILY_CLOSE_FLAT': 61}`

```csv
run_label,trade_direction,dt,exit_dt,entry_price,exit_price,lots,exit_reason,net_pnl,account_balance_after,drawdown_pct_at_exit
HOLDOUT_12M_DYN_2.0PCT_DD15_DUAL_HYBRID_H1_TREND_TSL150_FP_NEWS10M,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,843.0046,1.2172
HOLDOUT_12M_FIXED_001_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,724.2521,2.0208
HOLDOUT_12M_DYN_2.0PCT_DD15_DUAL_HYBRID_ORB_H1_TREND_TSL150_FP_NEWS10M,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,724.2521,2.0208
HOLDOUT_12M_FIXED_001_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,954.5921,2.2856
HOLDOUT_12M_DYN_2.0PCT_DD15_DUAL_HYBRID_ADAP_TP2.5_HOLD18_TSL150_FP_NEWS10M,SHORT,2026-12-10 18:55:00+00:00,2026-12-10 19:25:00+00:00,3718.07,3712.2807,0.01,TSL,5.4893,978.9707,0.8111
```

### M5_WALK_FORWARD_ATR_GRID_TRADE_LOG.csv (Trade Log Digest | 35,607 rows | 23129.5 KB)
- **Runs:** 360 | **Date Span (exit_dt):** `2023-11-30 14:45:00+00:00 -> 2025-12-10 16:25:00+00:00`
- **Exit Reasons:** `{'TIME': 13170, 'SL': 12603, 'TP': 6880, 'BE': 2954}`

```csv
run_label,trade_direction,dt,exit_dt,entry_price,exit_price,lots,exit_reason,net_pnl,account_balance_after,drawdown_pct_at_exit
WF3_LONDON_PLUS_OVERLAP_GRID_SL1.00_TP2.00_BE_ON,SHORT,2025-12-10 15:45:00+00:00,2025-12-10 16:25:00+00:00,4193.72,4198.6171,0.01,SL,-5.1971,475.2599,12.6973
WF3_LONDON_PLUS_OVERLAP_GRID_SL1.00_TP2.50_BE_ON,SHORT,2025-12-10 15:45:00+00:00,2025-12-10 16:25:00+00:00,4193.72,4198.6171,0.01,SL,-5.1971,484.4315,15.3741
WF3_LONDON_PLUS_OVERLAP_GRID_SL1.00_TP3.00_BE_ON,SHORT,2025-12-10 15:45:00+00:00,2025-12-10 16:25:00+00:00,4193.72,4198.6171,0.01,SL,-5.1971,486.8011,14.7111
WF3_LONDON_PLUS_OVERLAP_GRID_SL1.00_TP3.50_BE_ON,SHORT,2025-12-10 15:45:00+00:00,2025-12-10 16:25:00+00:00,4193.72,4198.6171,0.01,SL,-5.1971,492.6811,14.0448
WF3_LONDON_PLUS_OVERLAP_GRID_SL1.00_TP4.00_BE_ON,SHORT,2025-12-10 15:45:00+00:00,2025-12-10 16:25:00+00:00,4193.72,4198.6171,0.01,SL,-5.1971,507.2661,13.1848
```

### M5_WALK_FORWARD_NEWS_POLICY_TRADE_LOG.csv (Trade Log Digest | 1,987 rows | 1151.7 KB)
- **Runs:** 21 | **Date Span (exit_dt):** `2023-11-30 14:40:00+00:00 -> 2025-12-10 16:30:00+00:00`
- **Exit Reasons:** `{'TIME': 667, 'SL': 615, 'TP': 313, 'TSL': 207, 'BE': 122, 'NEWS_FLAT': 63}`

```csv
run_label,trade_direction,dt,exit_dt,entry_price,exit_price,lots,exit_reason,net_pnl,account_balance_after,drawdown_pct_at_exit
WF3_FLATTEN_5M_BEFORE_60M_PAUSE,LONG,2025-12-09 17:05:00+00:00,2025-12-09 17:25:00+00:00,4214.3,4205.7639,0.01,SL,-8.8361,485.1544,16.4991
WF3_FLATTEN_ONLY_5M_PRE,LONG,2025-12-09 17:05:00+00:00,2025-12-09 17:25:00+00:00,4214.3,4205.7639,0.01,SL,-8.8361,482.4879,15.6963
WF3_FLATTEN_ONLY_5M_PRE,SHORT,2025-12-10 15:15:00+00:00,2025-12-10 15:25:00+00:00,4194.54,4194.22,0.01,NEWS_FLAT,0.02,482.5079,15.6929
WF3_NO_NEWS_CONTROL,SHORT,2025-12-10 15:15:00+00:00,2025-12-10 16:10:00+00:00,4194.54,4194.01,0.01,TIME,0.23,480.6261,16.4253
WF3_FLATTEN_ONLY_5M_PRE,SHORT,2025-12-10 15:45:00+00:00,2025-12-10 16:30:00+00:00,4193.72,4201.0657,0.01,SL,-7.6457,474.8622,17.0288
```

### M5_WALK_FORWARD_POLICY_TRADE_LOG.csv (Trade Log Digest | 3,839 rows | 2380.3 KB)
- **Runs:** 36 | **Date Span (exit_dt):** `2023-11-30 15:30:00+00:00 -> 2025-12-10 16:10:00+00:00`
- **Exit Reasons:** `{'TIME': 1399, 'SL': 1223, 'TP': 695, 'BE': 403, 'TSL': 119}`

```csv
run_label,trade_direction,dt,exit_dt,entry_price,exit_price,lots,exit_reason,net_pnl,account_balance_after,drawdown_pct_at_exit
WF3_RISK_05PCT_BE_ON,SHORT,2025-12-10 15:15:00+00:00,2025-12-10 16:10:00+00:00,4194.54,4194.01,0.01,TIME,0.23,475.2464,16.2335
WF3_RISK_10PCT_BE_ON,SHORT,2025-12-10 15:15:00+00:00,2025-12-10 16:10:00+00:00,4194.54,4194.01,0.01,TIME,0.23,478.0664,16.5652
WF3_PEAK_DD_HALT_20PCT_BE_ON,SHORT,2025-12-10 15:15:00+00:00,2025-12-10 16:10:00+00:00,4194.54,4194.01,0.01,TIME,0.23,478.0664,16.5652
WF3_DAILY_LOSS_HALT_05PCT_BE_ON,SHORT,2025-12-10 15:15:00+00:00,2025-12-10 16:10:00+00:00,4194.54,4194.01,0.01,TIME,0.23,478.0664,16.5652
WF3_COMBINED_RISK10_DD20_DAILY5_BE_ON,SHORT,2025-12-10 15:15:00+00:00,2025-12-10 16:10:00+00:00,4194.54,4194.01,0.01,TIME,0.23,478.0664,16.5652
```
