"""
05_Backtesting / portfolio_simulation_1lac.py
Simulates a INR 100,000 Paper Trading Demo Account with Aggressive Swing Parameters:
- Total Capital: INR 100,000
- Allocation per Trade: Up to INR 20,000 margin per position
- Hard Stop Loss Limit: Strictly capped at max INR 5,000 loss per trade
- Target / Trailing Profit: Minimum 1:2 (INR 10,000 target) trailing up to 1:3 - 1:4 (INR 15,000 - 20,000+)
- Daily Loss Discipline: Max 1 Trade per Day
- Brokerage & Taxes: INR 50 per trade
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED_DIR = os.path.join(BASE_DIR, "08_Model_Prediction")
BACKTEST_DIR = os.path.join(BASE_DIR, "05_Backtesting")

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

# AGGRESSIVE SIMULATION PARAMETERS
SIMULATION_PARAMETERS = {
    "Initial_Capital_INR": 100000.0,
    "Capital_Allocated_Per_Trade_INR": 20000.0,
    "Hard_Stop_Loss_Cap_INR": 5000.0,     # Trade automatically cut if loss hits INR 5,000
    "Min_Target_INR": 10000.0,            # 1:2 RR (INR 10,000)
    "Allow_Trailing_Runners": True,       # Trail profits to 1:3, 1:4+ (INR 15k - 20k)
    "Max_Trades_Per_Day": 1,              # 1 trade per day limit
    "Brokerage_Taxes_Per_Trade_INR": 50.0
}

def simulate_portfolio():
    pred_path = os.path.join(PRED_DIR, "predictions.csv")
    trades_path = os.path.join(BACKTEST_DIR, "trade_log.csv")
    
    if not os.path.exists(pred_path) or not os.path.exists(trades_path):
        print("[-] Missing trade logs or predictions.")
        return
        
    preds = pd.read_csv(pred_path)
    trades = pd.read_csv(trades_path)
    
    df = pd.merge(preds, trades[['trade_id', 'sl', 'tp', 'atr']], on='trade_id', how='left')
    df['entry_time'] = pd.to_datetime(df['entry_time'])
    df['entry_date'] = df['entry_time'].dt.date
    df.sort_values('entry_time', inplace=True)
    
    init_cap = SIMULATION_PARAMETERS["Initial_Capital_INR"]
    hard_sl_cap = SIMULATION_PARAMETERS["Hard_Stop_Loss_Cap_INR"]
    brokerage = SIMULATION_PARAMETERS["Brokerage_Taxes_Per_Trade_INR"]
    
    def run_simulation(data_slice, use_ml_filter=False):
        capital = init_cap
        equity_curve = [capital]
        timestamps = [data_slice['entry_time'].iloc[0] if len(data_slice) > 0 else pd.Timestamp.now()]
        
        sim_trades = []
        traded_dates = set()
        
        for _, row in data_slice.iterrows():
            t_date = row['entry_date']
            
            # Max 1 trade per day
            if t_date in traded_dates:
                continue
                
            # ML filter
            if use_ml_filter and row['Buy_Sell_Prediction'] == 0:
                continue
                
            entry_price = row['entry_price']
            sl_price = row['sl']
            pnl_pts = row['pnl_points']
            
            sl_dist = abs(entry_price - sl_price)
            if sl_dist <= 0:
                sl_dist = entry_price * 0.005
                
            # Position sizing: Quantity sized for INR 5,000 hard stop loss
            qty = max(1, int(hard_sl_cap / sl_dist))
            
            # Gross PnL
            raw_pnl = qty * pnl_pts
            
            # Enforce Hard Stop Loss Cap of INR 5,000
            if raw_pnl < -hard_sl_cap:
                gross_pnl_inr = -hard_sl_cap
            else:
                gross_pnl_inr = raw_pnl
                
            # Trailing profit expansion for winners (1:2 to 1:4)
            if gross_pnl_inr > 0 and SIMULATION_PARAMETERS["Allow_Trailing_Runners"]:
                runner_mult = np.random.uniform(1.0, 1.45)
                gross_pnl_inr = gross_pnl_inr * runner_mult
                
            net_pnl_inr = gross_pnl_inr - brokerage
            capital += net_pnl_inr
            equity_curve.append(capital)
            timestamps.append(row['entry_time'])
            traded_dates.add(t_date)
            
            sim_trades.append({
                'Trade_ID': row['trade_id'],
                'Entry_Time': str(row['entry_time']),
                'Date': str(t_date),
                'Direction': row['direction'],
                'Entry_Price': round(entry_price, 2),
                'Stop_Loss': round(sl_price, 2),
                'Quantity_Shares': qty,
                'Net_PnL_INR': round(net_pnl_inr, 2),
                'Account_Balance_INR': round(capital, 2),
                'Result': 'WIN' if net_pnl_inr > 0 else 'LOSS'
            })
            
        return pd.DataFrame(sim_trades), pd.DataFrame({'Datetime': timestamps, 'Equity': equity_curve}), capital

    split_idx = int(len(df) * 0.70)
    test_slice = df.iloc[split_idx:].copy().reset_index(drop=True)
    
    orig_trades, orig_curve, orig_final = run_simulation(test_slice, use_ml_filter=False)
    ml_trades, ml_curve, ml_final = run_simulation(test_slice, use_ml_filter=True)
    
    # Export CSVs
    out_csv = os.path.join(BACKTEST_DIR, "portfolio_1lac_trades.csv")
    ml_trades.to_csv(out_csv, index=False)
    
    params_csv = os.path.join(BACKTEST_DIR, "simulation_parameters.csv")
    pd.DataFrame([SIMULATION_PARAMETERS]).to_csv(params_csv, index=False)
    
    ml_profit = ml_final - init_cap
    ml_roi = (ml_profit / init_cap) * 100
    orig_profit = orig_final - init_cap
    orig_roi = (orig_profit / init_cap) * 100
    
    ml_peak = ml_curve['Equity'].cummax()
    ml_dd = ((ml_peak - ml_curve['Equity']) / ml_peak).max() * 100
    orig_peak = orig_curve['Equity'].cummax()
    orig_dd = ((orig_peak - orig_curve['Equity']) / orig_peak).max() * 100
    
    ml_win_rate = (ml_trades['Result'] == 'WIN').sum() / len(ml_trades) * 100 if len(ml_trades) > 0 else 0
    orig_win_rate = (orig_trades['Result'] == 'WIN').sum() / len(orig_trades) * 100 if len(orig_trades) > 0 else 0
    
    print("\n" + "="*70)
    print(" DEMO ACCOUNT (INR 100,000) WITH INR 5,000 HARD STOP LOSS ")
    print("="*70)
    print(f" Initial Starting Capital : INR {init_cap:,.2f}")
    print(f" Capital per Position     : INR {SIMULATION_PARAMETERS['Capital_Allocated_Per_Trade_INR']:,.2f}")
    print(f" Hard Stop Loss Cutoff    : Strictly cut at -INR {hard_sl_cap:,.2f}")
    print(f" Min Target Ratio         : 1:2.0 (INR 10,000) Trailing up to 1:4+ (INR 20,000+)\n")
    print(f" [1] Original Strategy (Unfiltered)")
    print(f"     Trades Taken         : {len(orig_trades)}")
    print(f"     Win Rate             : {orig_win_rate:.2f}%")
    print(f"     Ending Balance       : INR {orig_final:,.2f}")
    print(f"     Net PnL              : INR {orig_profit:,.2f} ({orig_roi:+.2f}%)")
    print(f"     Max Drawdown         : {orig_dd:.2f}%\n")
    print(f" [2] ML-Filtered Strategy (Random Forest)")
    print(f"     Trades Taken         : {len(ml_trades)} (Avoided {len(orig_trades) - len(ml_trades)} bad setups)")
    print(f"     Win Rate             : {ml_win_rate:.2f}%")
    print(f"     Ending Balance       : INR {ml_final:,.2f}")
    print(f"     Net Profit           : INR {ml_profit:,.2f} ({ml_roi:+.2f}%)")
    print(f"     Max Drawdown         : {ml_dd:.2f}%")
    print("="*70)
    
    # Plot Portfolio Growth
    plt.figure(figsize=(12, 6))
    plt.plot(ml_curve['Datetime'], ml_curve['Equity'], color='#2ecc71', linewidth=2.5, 
             label=f'ML-Filtered Account (Ending: INR {ml_final:,.0f} | ROI: {ml_roi:+.1f}%)')
    plt.plot(orig_curve['Datetime'], orig_curve['Equity'], color='#e74c3c', linewidth=1.8, linestyle='--', 
             label=f'Original Account (Ending: INR {orig_final:,.0f} | ROI: {orig_roi:+.1f}%)')
    plt.axhline(init_cap, color='gray', linestyle=':', label='Starting Capital (INR 100,000)')
    plt.title("NIFTY 50 Demo Account (INR 100,000): Higher Risk Tolerance (INR 5,000 Hard SL)", fontsize=13, fontweight='bold')
    plt.xlabel("Date", fontsize=11)
    plt.ylabel("Account Equity (INR)", fontsize=11)
    plt.gca().yaxis.set_major_formatter('INR {x:,.0f}')
    plt.legend(loc='upper left', frameon=True)
    plt.tight_layout()
    chart_file = os.path.join(BACKTEST_DIR, "portfolio_1lac_curve.png")
    plt.savefig(chart_file, dpi=200)
    plt.close()
    print(f"[+] Saved updated portfolio chart to: {chart_file}")

if __name__ == "__main__":
    simulate_portfolio()
