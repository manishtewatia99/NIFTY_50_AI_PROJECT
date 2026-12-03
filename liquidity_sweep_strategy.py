"""
04_Strategy_Development / liquidity_sweep_strategy.py
Implements Smart Money Concepts (SMC) Liquidity Sweep:
1. Liquidity Pool Identification (Swing Highs & Swing Lows)
2. Liquidity Sweep Detection (False breakout / stop run)
3. Confirmation Filters (Candle rejection wick / body direction)
4. Dynamic Stop Loss & Target Definition (1:2 Risk-Reward)
"""

import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "02_Data_Preprocessing")
STRATEGY_DIR = os.path.join(BASE_DIR, "04_Strategy_Development")

def calculate_atr(df, period=14):
    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift()).abs()
    low_close = (df['Low'] - df['Close'].shift()).abs()
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    return true_range.rolling(period).mean()

def generate_liquidity_sweep_signals(data, swing_window=20, risk_reward_ratio=2.0):
    """
    Detects Liquidity Sweeps on NIFTY data:
    - Bullish Sweep: Price takes out recent swing low, then closes back above it with rejection wick.
    - Bearish Sweep: Price takes out recent swing high, then closes back below it with rejection wick.
    """
    df = data.copy()
    
    # Calculate ATR for volatility-based buffer
    df['ATR'] = calculate_atr(df, period=14)
    
    # 1. Identify Liquidity Pools (Swing High / Swing Low of preceding N bars)
    df['Swing_High'] = df['High'].shift(1).rolling(window=swing_window).max()
    df['Swing_Low'] = df['Low'].shift(1).rolling(window=swing_window).min()
    
    # Candle geometry
    candle_range = (df['High'] - df['Low']).replace(0, 1e-5)
    df['Upper_Wick'] = df['High'] - df[['Open', 'Close']].max(axis=1)
    df['Lower_Wick'] = df[['Open', 'Close']].min(axis=1) - df['Low']
    df['Body'] = (df['Close'] - df['Open']).abs()
    
    df['Upper_Wick_Ratio'] = df['Upper_Wick'] / candle_range
    df['Lower_Wick_Ratio'] = df['Lower_Wick'] / candle_range
    
    # 2. Sweep Logic & Confirmation
    # Bullish: Low < Swing_Low AND Close > Swing_Low AND (Lower_Wick_Ratio >= 0.35 OR Close > Open)
    bullish_sweep = (
        (df['Low'] < df['Swing_Low']) &
        (df['Close'] > df['Swing_Low']) &
        ((df['Lower_Wick_Ratio'] >= 0.30) | (df['Close'] > df['Open']))
    )
    
    # Bearish: High > Swing_High AND Close < Swing_High AND (Upper_Wick_Ratio >= 0.35 OR Close < Open)
    bearish_sweep = (
        (df['High'] > df['Swing_High']) &
        (df['Close'] < df['Swing_High']) &
        ((df['Upper_Wick_Ratio'] >= 0.30) | (df['Close'] < df['Open']))
    )
    
    df['Signal'] = 0
    df.loc[bullish_sweep, 'Signal'] = 1   # BUY / LONG
    df.loc[bearish_sweep, 'Signal'] = -1  # SELL / SHORT
    
    # 3. Dynamic Stop Loss & Target Calculation
    df['SL'] = np.nan
    df['TP'] = np.nan
    
    # For Long: SL below the sweep low; TP = Entry + (Entry - SL) * RR
    long_mask = df['Signal'] == 1
    df.loc[long_mask, 'SL'] = df.loc[long_mask, 'Low'] - (df.loc[long_mask, 'ATR'] * 0.2)
    risk_long = df.loc[long_mask, 'Close'] - df.loc[long_mask, 'SL']
    df.loc[long_mask, 'TP'] = df.loc[long_mask, 'Close'] + (risk_long * risk_reward_ratio)
    
    # For Short: SL above the sweep high; TP = Entry - (SL - Entry) * RR
    short_mask = df['Signal'] == -1
    df.loc[short_mask, 'SL'] = df.loc[short_mask, 'High'] + (df.loc[short_mask, 'ATR'] * 0.2)
    risk_short = df.loc[short_mask, 'SL'] - df.loc[short_mask, 'Close']
    df.loc[short_mask, 'TP'] = df.loc[short_mask, 'Close'] - (risk_short * risk_reward_ratio)
    
    signals_count = (df['Signal'] != 0).sum()
    print(f"[*] Generated {signals_count} Liquidity Sweep Signals:")
    print(f"    - Long Signals (Buy-side sweep of lows) : {(df['Signal'] == 1).sum()}")
    print(f"    - Short Signals (Sell-side sweep of highs): {(df['Signal'] == -1).sum()}")
    
    out_path = os.path.join(STRATEGY_DIR, "signals_NIFTY_1H.csv")
    df.to_csv(out_path, index=False)
    print(f"    [+] Signals saved to {out_path}")
    return df

if __name__ == "__main__":
    hourly_path = os.path.join(DATA_DIR, "clean_NIFTY_1H.csv")
    if os.path.exists(hourly_path):
        data = pd.read_csv(hourly_path)
        generate_liquidity_sweep_signals(data)
    else:
        print(f"[-] Data file not found: {hourly_path}")
