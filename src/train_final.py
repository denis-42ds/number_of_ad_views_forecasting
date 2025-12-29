# src/train_final.py

import pandas as pd
import numpy as np
from datetime import datetime
from catboost import CatBoostRegressor
import joblib
import shap
import matplotlib.pyplot as plt
from config import MODELS_DIR, SUBMISSIONS_DIR, RANDOM_STATE, TEST_DATA_PATH

def train_and_submit(X_full, y_full_log, X_final_test, best_params, model_name="catboost"):
    # Обучение на всех данных (train + val)
    model = CatBoostRegressor(**best_params, random_state=RANDOM_STATE, verbose=200)
    model.fit(X_full, y_full_log, cat_features=['CHANNEL_NAME'])
    
    # Сохранение модели
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    model_path = MODELS_DIR / f"{model_name}_{timestamp}.cbm"
    model.save_model(str(model_path))
    
    # Формирование submission
    preds_log = model.predict(X_final_test)
    preds_final = np.expm1(preds_log)
    
    submission = pd.read_csv(TEST_DATA_PATH)
    submission.columns = submission.columns.str.strip()
    submission['VIEWS'] = np.round(preds_final).astype(int)
    
    sub_path = SUBMISSIONS_DIR / f"sub_{model_name}_{timestamp}.csv"
    submission.to_csv(sub_path, index=False)
    
    print(f"✅ Модель сохранена: {model_path}")
    print(f"✅ Сабмит создан: {sub_path}")
    
    return model

def plot_shap_importance(model, X):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X, show=False)
    plt.savefig(MODELS_DIR / "shap_importance.png")
    plt.show()