"""
07_Machine_Learning / train_model.py
Trains a Random Forest Meta-Labeling Classifier on NIFTY 50 features:
1. Strict Time-Series Train/Test Split (No Shuffling)
2. Random Forest Training with class weight balancing
3. Model Evaluation (Confusion Matrix, ROC-AUC, Feature Importance)
4. Model serialization to .pkl
"""

import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, 
    precision_score, recall_score, f1_score, roc_auc_score
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT_DIR = os.path.join(BASE_DIR, "06_Feature_Engineering")
ML_DIR = os.path.join(BASE_DIR, "07_Machine_Learning")

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

def train_rf_model(split_ratio=0.70):
    feat_path = os.path.join(FEAT_DIR, "engineered_features.csv")
    if not os.path.exists(feat_path):
        print(f"[-] Features file missing at {feat_path}. Run feature engineering first.")
        return
    
    df = pd.read_csv(feat_path)
    df['entry_time'] = pd.to_datetime(df['entry_time'])
    df.sort_values('entry_time', inplace=True)
    
    feature_cols = [
        'is_long', 'rsi', 'dist_ema_20_pct', 'dist_ema_50_pct', 'dist_ema_200_pct',
        'trend_aligned', 'macro_aligned', 'atr_pct', 'atr_ratio', 'vol_ratio',
        'body_ratio', 'lower_wick_ratio', 'upper_wick_ratio', 'hour', 'day_of_week'
    ]
    
    X = df[feature_cols]
    y = df['is_win']
    
    # -------------------------------------------------------------
    # 1. Train / Test Split (Strict Time-Series Order)
    # -------------------------------------------------------------
    split_idx = int(len(df) * split_ratio)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    test_meta = df.iloc[split_idx:].copy()
    
    print(f"[*] Train/Test Split (70/30 Time-Series):")
    print(f"    - Training Set  : {len(X_train)} trades ({y_train.sum()} wins, {len(y_train)-y_train.sum()} losses)")
    print(f"    - Testing Set   : {len(X_test)} trades ({y_test.sum()} wins, {len(y_test)-y_test.sum()} losses)")
    
    # -------------------------------------------------------------
    # 2. Random Forest Model Training
    # -------------------------------------------------------------
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=5,
        min_samples_split=6,
        min_samples_leaf=4,
        max_features='sqrt',
        class_weight='balanced',
        random_state=42
    )
    
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]
    
    # -------------------------------------------------------------
    # 3. Model Evaluation Metrics
    # -------------------------------------------------------------
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    print("\n" + "="*50)
    print(" MACHINE LEARNING MODEL EVALUATION (OUT-OF-SAMPLE) ")
    print("="*50)
    print(f" Accuracy Score : {acc:.4f}")
    print(f" Precision (Win): {prec:.4f}  <-- ML Trade Filter Precision")
    print(f" Recall         : {rec:.4f}")
    print(f" F1-Score       : {f1:.4f}")
    print(f" ROC-AUC Score  : {roc_auc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=["Loss (0)", "Win (1)"]))
    
    # Save Metrics
    metrics_path = os.path.join(ML_DIR, "model_metrics.txt")
    with open(metrics_path, "w") as f:
        f.write(f"Accuracy: {acc:.4f}\nPrecision: {prec:.4f}\nRecall: {rec:.4f}\nF1: {f1:.4f}\nROC_AUC: {roc_auc:.4f}\n\n")
        f.write(classification_report(y_test, y_pred, target_names=["Loss (0)", "Win (1)"]))
        
    # -------------------------------------------------------------
    # 4. Plots: Confusion Matrix & Feature Importance
    # -------------------------------------------------------------
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Confusion Matrix (Test Trades)", fontsize=13, fontweight='bold')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Loss", "Win"])
    plt.yticks(tick_marks, ["Loss", "Win"])
    
    for i in range(2):
        for j in range(2):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2. else "black", fontsize=14)
    plt.ylabel('Actual Outcome')
    plt.xlabel('Predicted by ML')
    plt.tight_layout()
    cm_path = os.path.join(ML_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=200)
    plt.close()
    print(f"    [+] Saved {cm_path}")
    
    # Feature Importance
    importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=True)
    plt.figure(figsize=(10, 6))
    importances.plot(kind='barh', color='#3498db', edgecolor='black')
    plt.title("Random Forest Feature Importances for Trade Profitability", fontsize=13, fontweight='bold')
    plt.xlabel("Gini Importance")
    plt.tight_layout()
    fi_path = os.path.join(ML_DIR, "feature_importance.png")
    plt.savefig(fi_path, dpi=200)
    plt.close()
    print(f"    [+] Saved {fi_path}")
    
    # -------------------------------------------------------------
    # 5. Serialize Model
    # -------------------------------------------------------------
    model_path = os.path.join(ML_DIR, "random_forest_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(rf, f)
    print(f"    [+] Saved trained model to {model_path}")
    
    return rf, feature_cols, test_meta, y_pred, y_prob

if __name__ == "__main__":
    train_rf_model()
