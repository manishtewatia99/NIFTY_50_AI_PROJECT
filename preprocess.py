"""
02_Data_Preprocessing / preprocess.py
Cleans data, manages missing values, and aligns timestamps to Indian Market Hours (IST: 09:15 - 15:30).
"""

import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_DIR = os.path.join(BASE_DIR, "01_Data_Collection")
OUTPUT_DIR = os.path.join(BASE_DIR, "02_Data_Preprocessing")

def preprocess_dataframe(filepath, timeframe="1H"):
    filename = os.path.basename(filepath)
    print(f"[*] Preprocessing {filename} ({timeframe})...")
    df = pd.read_csv(filepath)
    
    # 1. Timestamp Alignment & Timezone Handling
    df['Datetime'] = pd.to_datetime(df['Datetime'], utc=True)
    # Convert to Indian Standard Time (IST)
    df['Datetime'] = df['Datetime'].dt.tz_convert('Asia/Kolkata')
    df.sort_values('Datetime', inplace=True)
    
    initial_len = len(df)
    
    # 2. Filter Trading Hours for Intraday (09:15 - 15:30 IST)
    if timeframe in ["15M", "1H"]:
        # Extract time
        df['Time'] = df['Datetime'].dt.time
        start_time = pd.to_datetime("09:15").time()
        end_time = pd.to_datetime("15:30").time()
        df = df[(df['Time'] >= start_time) & (df['Time'] <= end_time)].copy()
        df.drop(columns=['Time'], inplace=True)
        print(f"    - Filtered market hours (09:15 to 15:30 IST): kept {len(df)} of {initial_len} rows.")

    # 3. Data Cleaning (Integrity checks)
    # Check for invalid prices
    df = df[df['High'] >= df['Low']]
    df = df[df['Open'] > 0]
    df = df[df['Close'] > 0]
    
    # Ensure High is true high and Low is true low
    df['High'] = df[['Open', 'High', 'Close']].max(axis=1)
    df['Low'] = df[['Open', 'Low', 'Close']].min(axis=1)
    
    # 4. Missing Values Handling
    df.drop_duplicates(subset=['Datetime'], inplace=True)
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    
    # Reset Index
    df.reset_index(drop=True, inplace=True)
    
    clean_filename = f"clean_{filename}"
    out_path = os.path.join(OUTPUT_DIR, clean_filename)
    df.to_csv(out_path, index=False)
    print(f"    [+] Cleaned dataset saved to {out_path} ({len(df)} rows)")
    return df

def run_preprocessing():
    files = [
        ("NIFTY_15M.csv", "15M"),
        ("NIFTY_1H.csv", "1H"),
        ("NIFTY_1D.csv", "1D")
    ]
    
    stats = []
    for fname, tf in files:
        fpath = os.path.join(INPUT_DIR, fname)
        if os.path.exists(fpath):
            cleaned = preprocess_dataframe(fpath, tf)
            stats.append(f"{fname}: {len(cleaned)} cleaned records, start: {cleaned['Datetime'].iloc[0]}, end: {cleaned['Datetime'].iloc[-1]}")
    
    report_path = os.path.join(OUTPUT_DIR, "preprocessing_report.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(stats))
    print("[*] Preprocessing complete. Report saved.")

if __name__ == "__main__":
    run_preprocessing()
