"""
05_Backtesting / backtest.py
Bar-by-bar backtest simulation for Liquidity Sweep Strategy on NIFTY 50:
- Simulates entries, stop losses, profit targets, and holding durations.
- Generates Trade Log, Trade Analysis, Monthly Returns, and Equity Curves.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRATEGY_DIR = os.path.join(BASE_DIR, "04_Strategy_Development")
BACKTEST_DIR = os.path.join(BASE_DIR, "05_Backtesting")

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

def run_backtest(max_holding_bars=40):
    signals_file = os.path.join(STRATEGY_DIR, "signals_NIFTY_1H.csv")
    if not os.path.exists(signals_file):
        print(f"[-] Signals file not found at {signals_file}. Run strategy first.")
        return None
    
    df = pd.read_csv(signals_file)
    df['Datetime'] = pd.to_datetime(df['Datetime'])
    
    trades = []
    in_position = False
    active_trade = None
    
    print("[*] Running bar-by-bar backtest simulation...")
    
    for i in range(len(df)):
        current_row = df.iloc[i]
        
        # If currently in a trade, evaluate SL / TP
        if in_position:
            holding_bars = i - active_trade['entry_index']
            exit_price = None
            exit_reason = None
            
            if active_trade['direction'] == 'LONG':
                # Check if SL hit first (assuming conservative: Low <= SL)
                if current_row['Low'] <= active_trade['sl']:
                    exit_price = active_trade['sl']
                    exit_reason = 'STOP_LOSS'
                # Check if TP hit
                elif current_row['High'] >= active_trade['tp']:
                    exit_price = active_trade['tp']
                    exit_reason = 'TARGET'
                # Check timeout
                elif holding_bars >= max_holding_bars:
                    exit_price = current_row['Close']
                    exit_reason = 'TIMEOUT'
            
            elif active_trade['direction'] == 'SHORT':
                # Check if SL hit
                if current_row['High'] >= active_trade['sl']:
                    exit_price = active_trade['sl']
                    exit_reason = 'STOP_LOSS'
                # Check if TP hit
                elif current_row['Low'] <= active_trade['tp']:
                    exit_price = active_trade['tp']
                    exit_reason = 'TARGET'
                # Check timeout
                elif holding_bars >= max_holding_bars:
                    exit_price = current_row['Close']
                    exit_reason = 'TIMEOUT'
            
            # If trade closed on this bar
            if exit_reason:
                active_trade['exit_time'] = current_row['Datetime']
                active_trade['exit_price'] = exit_price
                active_trade['exit_reason'] = exit_reason
                active_trade['holding_bars'] = holding_bars
                
                # Calculate PnL
                if active_trade['direction'] == 'LONG':
                    pnl_points = exit_price - active_trade['entry_price']
                else:
                    pnl_points = active_trade['entry_price'] - exit_price
                
                pnl_pct = (pnl_points / active_trade['entry_price']) * 100
                initial_risk = abs(active_trade['entry_price'] - active_trade['sl'])
                r_multiple = pnl_points / initial_risk if initial_risk > 0 else 0
                
                active_trade['pnl_points'] = pnl_points
                active_trade['pnl_pct'] = pnl_pct
                active_trade['r_multiple'] = r_multiple
                active_trade['is_win'] = 1 if pnl_points > 0 else 0
                
                trades.append(active_trade)
                in_position = False
                active_trade = None

        # Check for new entry signal (if not already in a position)
        if not in_position and current_row['Signal'] != 0:
            direction = 'LONG' if current_row['Signal'] == 1 else 'SHORT'
            active_trade = {
                'trade_id': len(trades) + 1,
                'entry_index': i,
                'entry_time': current_row['Datetime'],
                'direction': direction,
                'entry_price': current_row['Close'],
                'sl': current_row['SL'],
                'tp': current_row['TP'],
                'atr': current_row['ATR'],
                'rsi': None  # Will be enriched in feature engineering
            }
            in_position = True

    trades_df = pd.DataFrame(trades)
    if len(trades_df) == 0:
        print("[-] No trades executed.")
        return None

    # Cumulative Returns and Metrics
    trades_df['cumulative_pnl_points'] = trades_df['pnl_points'].cumsum()
    trades_df['cumulative_return'] = (1 + trades_df['pnl_pct'] / 100).cumprod()
    
    # Save Trade Log
    trade_log_file = os.path.join(BACKTEST_DIR, "trade_log.csv")
    trades_df.to_csv(trade_log_file, index=False)
    print(f"    [+] Saved {len(trades_df)} trades to {trade_log_file}")
    
    # -------------------------------------------------------------
    # Trade Analysis Metrics
    # -------------------------------------------------------------
    total_trades = len(trades_df)
    winning_trades = trades_df[trades_df['is_win'] == 1]
    losing_trades = trades_df[trades_df['is_win'] == 0]
    
    win_rate = (len(winning_trades) / total_trades) * 100
    gross_profit = winning_trades['pnl_points'].sum()
    gross_loss = abs(losing_trades['pnl_points'].sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.nan
    avg_win = winning_trades['pnl_points'].mean() if len(winning_trades) > 0 else 0
    avg_loss = abs(losing_trades['pnl_points'].mean()) if len(losing_trades) > 0 else 0
    expectancy = (win_rate / 100 * avg_win) - ((1 - win_rate / 100) * avg_loss)
    
    # Max Drawdown
    equity = trades_df['cumulative_pnl_points']
    peak = equity.cummax()
    drawdown = peak - equity
    max_dd_points = drawdown.max()
    
    analysis_df = pd.DataFrame([{
        'Total Trades': total_trades,
        'Winning Trades': len(winning_trades),
        'Losing Trades': len(losing_trades),
        'Win Rate (%)': round(win_rate, 2),
        'Profit Factor': round(profit_factor, 2),
        'Gross Profit (Pts)': round(gross_profit, 2),
        'Gross Loss (Pts)': round(gross_loss, 2),
        'Net Profit (Pts)': round(gross_profit - gross_loss, 2),
        'Avg Win (Pts)': round(avg_win, 2),
        'Avg Loss (Pts)': round(avg_loss, 2),
        'Expectancy (Pts/Trade)': round(expectancy, 2),
        'Max Drawdown (Pts)': round(max_dd_points, 2),
        'Avg R-Multiple': round(trades_df['r_multiple'].mean(), 2)
    }])
    
    analysis_file = os.path.join(BACKTEST_DIR, "trade_analysis.csv")
    analysis_df.to_csv(analysis_file, index=False)
    print(f"    [+] Trade analysis saved to {analysis_file}")
    
    # -------------------------------------------------------------
    # Monthly Performance
    # -------------------------------------------------------------
    trades_df['Month'] = trades_df['entry_time'].dt.to_period('M')
    monthly_df = trades_df.groupby('Month').agg(
        Trades=('trade_id', 'count'),
        Net_PnL_Pts=('pnl_points', 'sum'),
        Win_Rate_Pct=('is_win', lambda x: (x.sum() / len(x)) * 100),
        Avg_Return_Pct=('pnl_pct', 'mean')
    ).reset_index()
    monthly_file = os.path.join(BACKTEST_DIR, "monthly_performance.csv")
    monthly_df.to_csv(monthly_file, index=False)
    print(f"    [+] Monthly performance saved to {monthly_file}")
    
    # -------------------------------------------------------------
    # Plots: Equity Curve & Monthly Returns
    # -------------------------------------------------------------
    plt.figure(figsize=(12, 6))
    plt.plot(trades_df['entry_time'], trades_df['cumulative_pnl_points'], color='#2ecc71', linewidth=2, label='Strategy Cumulative PnL (Points)')
    plt.title("Original Liquidity Sweep Strategy - Cumulative PnL on NIFTY 50", fontsize=13, fontweight='bold')
    plt.xlabel("Date", fontsize=11)
    plt.ylabel("Cumulative NIFTY Points", fontsize=11)
    plt.axhline(0, color='gray', linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(BACKTEST_DIR, "equity_curve.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(14, 5))
    m_labels = [str(m) for m in monthly_df['Month']]
    m_colors = ['#2ecc71' if x >= 0 else '#e74c3c' for x in monthly_df['Net_PnL_Pts']]
    plt.bar(m_labels, monthly_df['Net_PnL_Pts'], color=m_colors, edgecolor='black', alpha=0.85)
    plt.title("Monthly Net PnL (NIFTY Index Points)", fontsize=13, fontweight='bold')
    plt.xlabel("Month", fontsize=11)
    plt.ylabel("Points", fontsize=11)
    plt.xticks(rotation=45)
    plt.axhline(0, color='black', linewidth=0.8, linestyle='--')
    plt.tight_layout()
    plt.savefig(os.path.join(BACKTEST_DIR, "monthly_returns.png"), dpi=200)
    plt.close()
    
    print("\n" + "="*50)
    print(" ORIGINAL STRATEGY BACKTEST SUMMARY ")
    print("="*50)
    for col in analysis_df.columns:
        print(f" {col:<25}: {analysis_df[col].iloc[0]}")
    print("="*50)
    
    return trades_df

if __name__ == "__main__":
    run_backtest()
