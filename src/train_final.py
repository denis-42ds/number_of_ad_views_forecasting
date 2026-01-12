# src/train_final.py

import shap
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from datetime import datetime
from catboost import CatBoostRegressor
from config import MODELS_DIR, SUBMISSIONS_DIR, ASSETS_DIR, RANDOM_STATE, TEST_DATA_PATH

def train_and_submit(X_full, y_full_log, X_final_test, best_params, model_name="catboost_upd"):
    model = CatBoostRegressor(**best_params, random_state=RANDOM_STATE, verbose=300)
    model.fit(X_full, y_full_log, cat_features=['CHANNEL_NAME'])
    
    # Анализ (опционально, на финальном трейне X_full совпадает с валидацией только если не делим)
    
    # Сохранение
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    model_path = MODELS_DIR / f"{model_name}_{timestamp}.cbm"
    model.save_model(str(model_path))
    
    # Предсказание
    preds_log = model.predict(X_final_test)
    preds_final = np.expm1(preds_log)
    
    submission = pd.read_csv(TEST_DATA_PATH)
    submission.columns = submission.columns.str.strip()
    submission['VIEWS'] = np.maximum(0, np.round(preds_final)).astype(int)
    
    sub_path = SUBMISSIONS_DIR / f"sub_{model_name}_{timestamp}.csv"
    submission.to_csv(sub_path, index=False)
    
    print(f"✅ Submission saved to: {str(sub_path).split('/')[-1]}")
    return model

def plot_shap_importance(model, X):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X, show=False)
    plt.savefig(ASSETS_DIR / "shap_importance_updated.png")
    plt.show()

def analyze_residuals(model, X_val, y_val_log):
    """Анализ самых больших ошибок модели."""
    preds_log = model.predict(X_val)
    residuals = np.abs(np.expm1(y_val_log) - np.expm1(preds_log))
    
    error_df = X_val.copy()
    error_df['true_views'] = np.expm1(y_val_log)
    error_df['pred_views'] = np.expm1(preds_log)
    error_df['abs_error'] = residuals
    
    print("\n--- ТОП-10 ОШИБОК МОДЕЛИ ---")
    display(error_df.sort_values('abs_error', ascending=False).head(10))
    
    # Сохраним для детального изучения
    error_df.sort_values('abs_error', ascending=False).to_csv(ASSETS_DIR / "error_analysis.csv")

