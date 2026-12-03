"""
01_Data_Collection / download_data.py
Downloads NIFTY 50 (^NSEI) multi-timeframe market data:
- 15-Minute (NIFTY_15M.csv) - Intraday
- 1-Hour (NIFTY_1H.csv) - Swing
- 1-Day (NIFTY_1D.csv) - Positional / Macro
"""

import os
import sys
import pandas as pd
import yfinance as yf

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

def clean_columns(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    # Normalize datetime column name
    if 'Date' in df.columns:
        df.rename(columns={'Date': 'Datetime'}, inplace=True)
    df.dropna(subset=['Open', 'High', 'Low', 'Close'], inplace=True)
    return df

def download_data():
    ticker = "^NSEI"
    print(f"[*] Starting Data Collection for {ticker} (NIFTY 50)...")
    
    # 1. Daily Data (5 Years)
    print(" -> Downloading Daily Data (NIFTY_1D.csv)...")
    try:
        df_1d = yf.download(ticker, period="5y", interval="1d", progress=False)
        df_1d = clean_columns(df_1d)
        file_1d = os.path.join(DATA_DIR, "NIFTY_1D.csv")
        df_1d.to_csv(file_1d, index=False)
        print(f"    [+] Saved {len(df_1d)} daily bars to {file_1d}")
    except Exception as e:
        print(f"    [-] Error downloading 1D: {e}")

    # 2. 1-Hour Data (730 Days - Yahoo Max)
    print(" -> Downloading 1-Hour Data (NIFTY_1H.csv)...")
    try:
        df_1h = yf.download(ticker, period="730d", interval="1h", progress=False)
        df_1h = clean_columns(df_1h)
        file_1h = os.path.join(DATA_DIR, "NIFTY_1H.csv")
        df_1h.to_csv(file_1h, index=False)
        print(f"    [+] Saved {len(df_1h)} hourly bars to {file_1h}")
    except Exception as e:
        print(f"    [-] Error downloading 1H: {e}")

    # 3. 15-Minute Data (60 Days - Yahoo Max)
    print(" -> Downloading 15-Minute Data (NIFTY_15M.csv)...")
    try:
        df_15m = yf.download(ticker, period="60d", interval="15m", progress=False)
        df_15m = clean_columns(df_15m)
        file_15m = os.path.join(DATA_DIR, "NIFTY_15M.csv")
        df_15m.to_csv(file_15m, index=False)
        print(f"    [+] Saved {len(df_15m)} 15-minute bars to {file_15m}")
    except Exception as e:
        print(f"    [-] Error downloading 15M: {e}")

    print("[*] Data Collection Complete!")

if __name__ == "__main__":
    download_data()
