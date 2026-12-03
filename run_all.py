"""
=============================================================================
NIFTY_50_AI_PROJECT / run_all.py
Master Pipeline Orchestrator:
Executes all stages of the NIFTY 50 Quantitative Trading & ML Framework
including the INR 100,000 Paper Trading Demo Account.
=============================================================================
"""

import os
import sys
import subprocess
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PIPELINE_STEPS = [
    ("01 Data Collection", os.path.join(BASE_DIR, "01_Data_Collection", "download_data.py")),
    ("02 Data Preprocessing", os.path.join(BASE_DIR, "02_Data_Preprocessing", "preprocess.py")),
    ("03 Exploratory Data Analysis", os.path.join(BASE_DIR, "03_Exploratory_Data_Analysis", "eda.py")),
    ("04 Strategy Development", os.path.join(BASE_DIR, "04_Strategy_Development", "liquidity_sweep_strategy.py")),
    ("05 Backtesting Simulation", os.path.join(BASE_DIR, "05_Backtesting", "backtest.py")),
    ("05b INR 1 Lakh Demo Account", os.path.join(BASE_DIR, "05_Backtesting", "portfolio_simulation_1lac.py")),
    ("06 Feature Engineering", os.path.join(BASE_DIR, "06_Feature_Engineering", "engineer_features.py")),
    ("07 Machine Learning Training", os.path.join(BASE_DIR, "07_Machine_Learning", "train_model.py")),
    ("08 Model Prediction & Scoring", os.path.join(BASE_DIR, "08_Model_Prediction", "predict.py")),
    ("09 Strategy Comparison Audit", os.path.join(BASE_DIR, "09_Strategy_Comparison", "compare_strategies.py")),
    ("10 Final Report Compilation", os.path.join(BASE_DIR, "10_Final_Report", "generate_final_report.py"))
]

def run_pipeline(skip_download=True):
    print("="*75)
    print(" NIFTY 50 AI QUANTITATIVE TRADING PIPELINE ")
    print("="*75)
    start_total = time.time()
    
    for i, (name, script) in enumerate(PIPELINE_STEPS, 1):
        if i == 1 and skip_download:
            csv_1h = os.path.join(BASE_DIR, "01_Data_Collection", "NIFTY_1H.csv")
            if os.path.exists(csv_1h):
                print(f"\n[Step {i}/{len(PIPELINE_STEPS)}] {name} -> Skipped (Data files already exist)")
                continue

        print(f"\n[Step {i}/{len(PIPELINE_STEPS)}] Running: {name}...")
        t0 = time.time()
        ret = subprocess.call([sys.executable, script])
        if ret != 0:
            print(f"[-] ERROR in step {name}. Aborting pipeline.")
            return False
        print(f"[+] Completed {name} in {time.time() - t0:.2f}s")
        
    print("\n" + "="*75)
    print(f"[*] Full Pipeline Completed Successfully in {time.time() - start_total:.2f} seconds!")
    print(f"[*] Check the final report at: 10_Final_Report/Final_Report.md")
    print("="*75)
    return True

if __name__ == "__main__":
    download = "--download" in sys.argv
    run_pipeline(skip_download=not download)
