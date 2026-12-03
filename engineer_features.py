"""
06_Feature_Engineering / engineer_features.py
Enriches strategy trade setups with quantitative features:
1. RSI (Momentum)
2. Moving Averages (Trend alignment: EMA 20, 50, 200)
3. ATR (Volatility regime)
4. Market Features (Volume ratio, Candle geometry, Time of Day, Day of Week)
Prepares dataset for Meta-Labeling ML model.
"""

import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "02_Data_Preprocessing")
BACKTEST_DIR = os.path.join(BASE_DIR, "05_Backtesting")
FEAT_DIR = os.path.join(BASE_DIR, "06_Feature_Engineering")

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))

def engineer_features():
    print("[*] Starting Feature Engineering for ML Model...")
    
    # 1. Load Clean Hourly Data
    hourly_path = os.path.join(DATA_DIR, "clean_NIFTY_1H.csv")
    df_bars = pd.read_csv(hourly_path)
    df_bars['Datetime'] = pd.to_datetime(df_bars['Datetime'])
    
    # Calculate indicators on the full series
    df_bars['RSI_14'] = calculate_rsi(df_bars['Close'], 14)
    df_bars['EMA_20'] = df_bars['Close'].ewm(span=20, adjust=False).mean()
    df_bars['EMA_50'] = df_bars['Close'].ewm(span=50, adjust=False).mean()
    df_bars['EMA_200'] = df_bars['Close'].ewm(span=200, adjust=False).mean()
    
    # Moving Average Features
    df_bars['Dist_EMA_20_pct'] = ((df_bars['Close'] - df_bars['EMA_20']) / df_bars['EMA_20']) * 100
    df_bars['Dist_EMA_50_pct'] = ((df_bars['Close'] - df_bars['EMA_50']) / df_bars['EMA_50']) * 100
    df_bars['Dist_EMA_200_pct'] = ((df_bars['Close'] - df_bars['EMA_200']) / df_bars['EMA_200']) * 100
    df_bars['Trend_Bullish'] = (df_bars['EMA_50'] > df_bars['EMA_200']).astype(int)
    
    # Volatility & Volume Features
    high_low = df_bars['High'] - df_bars['Low']
    high_close = (df_bars['High'] - df_bars['Close'].shift()).abs()
    low_close = (df_bars['Low'] - df_bars['Close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df_bars['ATR_14'] = tr.rolling(14).mean()
    df_bars['ATR_Ratio'] = df_bars['ATR_14'] / (df_bars['ATR_14'].rolling(50).mean() + 1e-9)
    
    # Volume relative to 20-period volume
    df_bars['Vol_Ratio'] = df_bars['Volume'] / (df_bars['Volume'].rolling(20).mean() + 1e-9)
    
    # Candle geometry
    candle_range = (df_bars['High'] - df_bars['Low']).replace(0, 1e-5)
    df_bars['Body_Ratio'] = (df_bars['Close'] - df_bars['Open']).abs() / candle_range
    df_bars['Lower_Wick_Ratio'] = (df_bars[['Open', 'Close']].min(axis=1) - df_bars['Low']) / candle_range
    df_bars['Upper_Wick_Ratio'] = (df_bars['High'] - df_bars[['Open', 'Close']].max(axis=1)) / candle_range
    
    # Time Features
    df_bars['Hour'] = df_bars['Datetime'].dt.hour
    df_bars['DayOfWeek'] = df_bars['Datetime'].dt.dayofweek
    
    # 2. Load Trade Log from Backtest
    trades_path = os.path.join(BACKTEST_DIR, "trade_log.csv")
    if not os.path.exists(trades_path):
        print(f"[-] Missing trade log at {trades_path}. Run backtest first.")
        return
        
    trades_df = pd.read_csv(trades_path)
    trades_df['entry_time'] = pd.to_datetime(trades_df['entry_time'])
    
    # 3. Merge indicator values at exact entry_index
    feature_rows = []
    for _, trade in trades_df.iterrows():
        idx = int(trade['entry_index'])
        if idx >= len(df_bars):
            continue
        bar = df_bars.iloc[idx]
        
        # Trend alignment: Is trade aligned with EMA 50 trend?
        is_long = 1 if trade['direction'] == 'LONG' else 0
        trend_aligned = 1 if (is_long == 1 and bar['Close'] > bar['EMA_50']) or (is_long == 0 and bar['Close'] < bar['EMA_50']) else 0
        macro_aligned = 1 if (is_long == 1 and bar['Close'] > bar['EMA_200']) or (is_long == 0 and bar['Close'] < bar['EMA_200']) else 0
        
        feat = {
            'trade_id': trade['trade_id'],
            'entry_time': trade['entry_time'],
            'direction': trade['direction'],
            'is_long': is_long,
            'entry_price': trade['entry_price'],
            
            # Feature Columns
            'rsi': bar['RSI_14'],
            'dist_ema_20_pct': bar['Dist_EMA_20_pct'],
            'dist_ema_50_pct': bar['Dist_EMA_50_pct'],
            'dist_ema_200_pct': bar['Dist_EMA_200_pct'],
            'trend_aligned': trend_aligned,
            'macro_aligned': macro_aligned,
            'atr_pct': (bar['ATR_14'] / bar['Close']) * 100,
            'atr_ratio': bar['ATR_Ratio'],
            'vol_ratio': bar['Vol_Ratio'],
            'body_ratio': bar['Body_Ratio'],
            'lower_wick_ratio': bar['Lower_Wick_Ratio'],
            'upper_wick_ratio': bar['Upper_Wick_Ratio'],
            'hour': bar['Hour'],
            'day_of_week': bar['DayOfWeek'],
            
            # Target Variables for ML
            'is_win': int(trade['is_win']),
            'pnl_points': trade['pnl_points'],
            'pnl_pct': trade['pnl_pct'],
            'r_multiple': trade['r_multiple']
        }
        feature_rows.append(feat)
        
    dataset = pd.DataFrame(feature_rows)
    dataset.dropna(subset=['rsi', 'atr_ratio', 'vol_ratio'], inplace=True)
    
    out_file = os.path.join(FEAT_DIR, "engineered_features.csv")
    dataset.to_csv(out_file, index=False)
    print(f"[+] Feature Engineering complete! Generated {len(dataset)} trade records with {dataset.shape[1]} columns.")
    print(f"    Saved to: {out_file}")
    return dataset

if __name__ == "__main__":
    engineer_features()
