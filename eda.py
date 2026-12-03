"""
03_Exploratory_Data_Analysis / eda.py
Generates comprehensive visual and statistical analysis for NIFTY 50:
1. Price Chart with Trend & Moving Averages
2. Volume Analysis & Session Profiling
3. Market Analysis (Returns, Volatility, Skewness, Kurtosis, Day-of-Week effects)
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "02_Data_Preprocessing")
EDA_DIR = os.path.join(BASE_DIR, "03_Exploratory_Data_Analysis")

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

def run_eda():
    print("[*] Running Exploratory Data Analysis on NIFTY 50...")
    hourly_path = os.path.join(DATA_DIR, "clean_NIFTY_1H.csv")
    daily_path = os.path.join(DATA_DIR, "clean_NIFTY_1D.csv")
    
    if not os.path.exists(hourly_path):
        print(f"[-] Missing {hourly_path}. Run preprocessing first.")
        return

    df_1h = pd.read_csv(hourly_path)
    df_1h['Datetime'] = pd.to_datetime(df_1h['Datetime'])
    df_1h.set_index('Datetime', inplace=True)
    
    # -------------------------------------------------------------
    # 1. Price Chart (Trend + Moving Averages)
    # -------------------------------------------------------------
    print(" -> Generating Price Chart...")
    df_1h['EMA_20'] = df_1h['Close'].ewm(span=20, adjust=False).mean()
    df_1h['EMA_50'] = df_1h['Close'].ewm(span=50, adjust=False).mean()
    df_1h['EMA_200'] = df_1h['Close'].ewm(span=200, adjust=False).mean()
    
    plt.figure(figsize=(14, 7))
    plt.plot(df_1h.index, df_1h['Close'], label='NIFTY 50 Close', color='#1f77b4', alpha=0.8, linewidth=1.2)
    plt.plot(df_1h.index, df_1h['EMA_20'], label='EMA 20 (Short-term)', color='#2ca02c', linestyle='--', linewidth=1)
    plt.plot(df_1h.index, df_1h['EMA_50'], label='EMA 50 (Medium-term)', color='#ff7f0e', linestyle='--', linewidth=1)
    plt.plot(df_1h.index, df_1h['EMA_200'], label='EMA 200 (Macro Trend)', color='#d62728', linewidth=1.5)
    plt.title("NIFTY 50 Hourly Trend & Moving Average Structure", fontsize=14, fontweight='bold')
    plt.xlabel("Datetime (IST)", fontsize=11)
    plt.ylabel("Index Points", fontsize=11)
    plt.legend(loc='upper left', frameon=True)
    plt.tight_layout()
    price_chart_file = os.path.join(EDA_DIR, "price_chart.png")
    plt.savefig(price_chart_file, dpi=200)
    plt.close()
    print(f"    [+] Saved {price_chart_file}")

    # -------------------------------------------------------------
    # 2. Volume Analysis
    # -------------------------------------------------------------
    print(" -> Generating Volume Analysis...")
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={'height_ratios': [2, 1]})
    
    # Subplot 1: Price and Volume Bars
    axes[0].plot(df_1h.index[-300:], df_1h['Close'].iloc[-300:], label='NIFTY Close (Last 300 Hours)', color='#1f77b4')
    axes[0].set_title("NIFTY Price & Volume Interaction (Recent 300 Bars)", fontsize=12, fontweight='bold')
    axes[0].set_ylabel("Price")
    axes[0].legend(loc='upper left')

    colors = ['#2ca02c' if c >= o else '#d62728' for c, o in zip(df_1h['Close'].iloc[-300:], df_1h['Open'].iloc[-300:])]
    axes[1].bar(df_1h.index[-300:], df_1h['Volume'].iloc[-300:], color=colors, alpha=0.7, width=0.03)
    rolling_vol = df_1h['Volume'].rolling(20).mean().iloc[-300:]
    axes[1].plot(df_1h.index[-300:], rolling_vol, color='black', linestyle=':', label='20-period Avg Volume')
    axes[1].set_ylabel("Volume")
    axes[1].set_xlabel("Datetime (IST)")
    axes[1].legend(loc='upper left')

    plt.tight_layout()
    volume_chart_file = os.path.join(EDA_DIR, "volume_analysis.png")
    plt.savefig(volume_chart_file, dpi=200)
    plt.close()
    print(f"    [+] Saved {volume_chart_file}")

    # -------------------------------------------------------------
    # 3. Market Analysis (Returns & Volatility)
    # -------------------------------------------------------------
    print(" -> Generating Market Analysis...")
    df_1h['Log_Return'] = np.log(df_1h['Close'] / df_1h['Close'].shift(1))
    df_1h['Day_of_Week'] = df_1h.index.day_name()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Distribution of Hourly Log Returns
    returns = df_1h['Log_Return'].dropna()
    ax1.hist(returns, bins=80, color='#3498db', edgecolor='black', alpha=0.7, density=True)
    mu, sigma = returns.mean(), returns.std()
    x = np.linspace(returns.min(), returns.max(), 100)
    ax1.plot(x, (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma)**2),
             color='red', linewidth=2, label=f'Normal Fit (μ={mu:.5f}, σ={sigma:.4f})')
    ax1.set_title("NIFTY 50 Hourly Returns Distribution (Fat Tails)", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Log Returns")
    ax1.set_ylabel("Density")
    ax1.legend()

    # Day of Week Performance
    dow_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
    dow_returns = df_1h.groupby('Day_of_Week')['Log_Return'].mean().reindex(dow_order) * 100
    bar_colors = ['#2ecc71' if v >= 0 else '#e74c3c' for v in dow_returns]
    ax2.bar(dow_returns.index, dow_returns.values, color=bar_colors, edgecolor='black', alpha=0.8)
    ax2.axhline(0, color='black', linewidth=0.8, linestyle='--')
    ax2.set_title("Average Return by Day of Week (% per bar)", fontsize=12, fontweight='bold')
    ax2.set_ylabel("Mean Return (%)")
    ax2.set_xlabel("Day of Week")

    plt.tight_layout()
    market_chart_file = os.path.join(EDA_DIR, "market_analysis.png")
    plt.savefig(market_chart_file, dpi=200)
    plt.close()
    print(f"    [+] Saved {market_chart_file}")

    # Statistical Summary
    skew = returns.skew()
    kurt = returns.kurtosis()
    ann_vol = sigma * np.sqrt(252 * 6.25) * 100  # ~6.25 trading hours per day
    
    summary = f"""======================================================
NIFTY 50 EXPLORATORY DATA ANALYSIS STATISTICAL SUMMARY
======================================================
Total Hourly Bars Analyzed : {len(df_1h)}
Date Range                 : {df_1h.index.min()} to {df_1h.index.max()}
Lowest Index Level         : {df_1h['Low'].min():.2f}
Highest Index Level        : {df_1h['High'].max():.2f}
Latest Close Price         : {df_1h['Close'].iloc[-1]:.2f}

RETURN & VOLATILITY CHARACTERISTICS:
Mean Hourly Return         : {mu * 100:.4f}%
Hourly Standard Deviation  : {sigma * 100:.4f}%
Annualized Volatility      : {ann_vol:.2f}%
Skewness (Asymmetry)       : {skew:.4f} ({'Left-skewed/Crash risk' if skew < 0 else 'Right-skewed'})
Kurtosis (Tail Risk)       : {kurt:.4f} ({'Leptokurtic / Fat Tails' if kurt > 0 else 'Platykurtic'})
======================================================
"""
    summary_path = os.path.join(EDA_DIR, "eda_summary.txt")
    with open(summary_path, "w") as f:
        f.write(summary)
    print(summary)
    print("[*] EDA Completed successfully!")

if __name__ == "__main__":
    run_eda()
