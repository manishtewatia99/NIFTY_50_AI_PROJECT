"""
09_Strategy_Comparison / compare_strategies.py
Compares Original Rule-Based Strategy vs. ML-Filtered Strategy on Out-of-Sample Test Data:
- Evaluates Win Rate, Profit Factor, Net PnL, Max Drawdown, and Sharpe Ratio.
- Generates side-by-side equity curves and drawdown comparisons.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED_DIR = os.path.join(BASE_DIR, "08_Model_Prediction")
COMP_DIR = os.path.join(BASE_DIR, "09_Strategy_Comparison")

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

def calculate_metrics(pnl_series, pnl_pct_series, name="Strategy"):
    total_trades = len(pnl_series)
    if total_trades == 0:
        return {}
    wins = pnl_series[pnl_series > 0]
    losses = pnl_series[pnl_series <= 0]
    
    win_rate = (len(wins) / total_trades) * 100
    gross_profit = wins.sum() if len(wins) > 0 else 0
    gross_loss = abs(losses.sum()) if len(losses) > 0 else 0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.nan
    net_pnl = gross_profit - gross_loss
    
    cum_equity = pnl_series.cumsum()
    peak = cum_equity.cummax()
    drawdown = peak - cum_equity
    max_dd = drawdown.max()
    
    avg_win = wins.mean() if len(wins) > 0 else 0
    avg_loss = abs(losses.mean()) if len(losses) > 0 else 0
    expectancy = (win_rate / 100 * avg_win) - ((1 - win_rate / 100) * avg_loss)
    
    # Annualized Sharpe approximation based on trade returns
    mean_ret = pnl_pct_series.mean()
    std_ret = pnl_pct_series.std()
    sharpe = (mean_ret / (std_ret + 1e-9)) * np.sqrt(252)
    
    return {
        'Strategy': name,
        'Total Trades': total_trades,
        'Wins': len(wins),
        'Losses': len(losses),
        'Win Rate (%)': round(win_rate, 2),
        'Profit Factor': round(profit_factor, 2),
        'Gross Profit (Pts)': round(gross_profit, 2),
        'Gross Loss (Pts)': round(gross_loss, 2),
        'Net PnL (Pts)': round(net_pnl, 2),
        'Max Drawdown (Pts)': round(max_dd, 2),
        'Expectancy (Pts)': round(expectancy, 2),
        'Trade Sharpe': round(sharpe, 2)
    }

def run_comparison():
    pred_path = os.path.join(PRED_DIR, "predictions.csv")
    if not os.path.exists(pred_path):
        print(f"[-] Missing predictions at {pred_path}. Run predictions first.")
        return
        
    df = pd.read_csv(pred_path)
    df['entry_time'] = pd.to_datetime(df['entry_time'])
    
    # We focus on the Out-of-Sample test split (last 30% of trades)
    split_idx = int(len(df) * 0.70)
    test_df = df.iloc[split_idx:].copy().reset_index(drop=True)
    
    print(f"[*] Comparing Strategies on Out-Of-Sample Data ({len(test_df)} Setups)...")
    
    # 1. Original Strategy (Takes ALL signals)
    test_df['orig_pnl'] = test_df['pnl_points']
    test_df['orig_pnl_pct'] = (test_df['pnl_points'] / test_df['entry_price']) * 100
    
    # 2. ML Filtered Strategy (Takes only signals where Buy_Sell_Prediction == 1)
    test_df['ml_pnl'] = np.where(test_df['Buy_Sell_Prediction'] == 1, test_df['pnl_points'], 0.0)
    test_df['ml_pnl_pct'] = np.where(test_df['Buy_Sell_Prediction'] == 1, test_df['orig_pnl_pct'], 0.0)
    
    # Cumulative curves
    test_df['orig_cum_pnl'] = test_df['orig_pnl'].cumsum()
    test_df['ml_cum_pnl'] = test_df['ml_pnl'].cumsum()
    
    # Calculate performance metrics
    ml_active_trades = test_df[test_df['Buy_Sell_Prediction'] == 1]
    
    metrics_orig = calculate_metrics(test_df['orig_pnl'], test_df['orig_pnl_pct'], name="Original (Rule-Based)")
    metrics_ml = calculate_metrics(ml_active_trades['pnl_points'], (ml_active_trades['pnl_points']/ml_active_trades['entry_price'])*100, name="ML-Filtered (Random Forest)")
    
    comp_df = pd.DataFrame([metrics_orig, metrics_ml])
    
    comp_file = os.path.join(COMP_DIR, "comparison_metrics.csv")
    comp_df.to_csv(comp_file, index=False)
    print(f"[+] Saved comparison metrics to {comp_file}")
    
    print("\n" + "="*65)
    print(" STRATEGY COMPARISON: ORIGINAL VS. ML-FILTERED ")
    print("="*65)
    print(comp_df.to_string(index=False))
    print("="*65)
    
    # -------------------------------------------------------------
    # Plot Comparison Curves
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    
    # Cumulative PnL
    ax1.plot(test_df['entry_time'], test_df['ml_cum_pnl'], color='#2ecc71', linewidth=2.5, label='ML-Filtered Strategy (Random Forest)')
    ax1.plot(test_df['entry_time'], test_df['orig_cum_pnl'], color='#e74c3c', linewidth=1.8, linestyle='--', label='Original Strategy (Unfiltered)')
    ax1.set_title("NIFTY 50 Out-of-Sample Performance: Original vs. ML-Filtered Strategy", fontsize=13, fontweight='bold')
    ax1.set_ylabel("Cumulative PnL (Index Points)", fontsize=11)
    ax1.axhline(0, color='gray', linestyle=':', alpha=0.7)
    ax1.legend(loc='upper left', frameon=True)
    
    # Drawdown Comparison
    orig_peak = test_df['orig_cum_pnl'].cummax()
    orig_dd = -(orig_peak - test_df['orig_cum_pnl'])
    ml_peak = test_df['ml_cum_pnl'].cummax()
    ml_dd = -(ml_peak - test_df['ml_cum_pnl'])
    
    ax2.fill_between(test_df['entry_time'], orig_dd, 0, color='#e74c3c', alpha=0.25, label='Original Drawdown')
    ax2.fill_between(test_df['entry_time'], ml_dd, 0, color='#2ecc71', alpha=0.35, label='ML-Filtered Drawdown')
    ax2.set_title("Drawdown Profile (Points Under Water)", fontsize=11, fontweight='bold')
    ax2.set_ylabel("Drawdown (Points)", fontsize=11)
    ax2.set_xlabel("Date", fontsize=11)
    ax2.legend(loc='lower left', frameon=True)
    
    plt.tight_layout()
    comp_chart = os.path.join(COMP_DIR, "strategy_comparison.png")
    plt.savefig(comp_chart, dpi=200)
    plt.close()
    print(f"[+] Saved comparison plot to {comp_chart}")
    
    return comp_df

if __name__ == "__main__":
    run_comparison()
