# src/ensemble_pipeline.py

"""
Ансамбль из нескольких моделей для максимальной надёжности.
Усредняем предсказания разных подходов.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import KFold
from catboost import CatBoostRegressor, Pool

sys.path.append(str(Path(__file__).parent / 'src'))

from config import TRAIN_DATA_PATH, TEST_DATA_PATH, SUBMISSIONS_DIR, RANDOM_STATE
from temporal_aware_pipeline import prepare_features_temporal_robust, compute_global_stats

def train_model_with_params(X_train, y_train, cat_features, params_name):
    """Обучает модель с разными гиперпараметрами."""
    
    y_train_log = np.log1p(y_train)
    train_pool = Pool(X_train, y_train_log, cat_features=cat_features)
    
    # Разные конфигурации моделей
    configs = {
        'conservative': {
            'iterations': 2500,
            'learning_rate': 0.015,
            'depth': 6,
            'l2_leaf_reg': 8.0,
            'random_strength': 2.0,
            'bagging_temperature': 0.4,
        },
        'balanced': {
            'iterations': 2500,
            'learning_rate': 0.02,
            'depth': 7,
            'l2_leaf_reg': 5.0,
            'random_strength': 1.5,
            'bagging_temperature': 0.3,
        },
        'aggressive': {
            'iterations': 2500,
            'learning_rate': 0.03,
            'depth': 8,
            'l2_leaf_reg': 3.0,
            'random_strength': 1.0,
            'bagging_temperature': 0.2,
        }
    }
    
    base_params = {
        'border_count': 128,
        'loss_function': 'MAE',
        'random_state': RANDOM_STATE,
        'verbose': False,
    }
    
    params = {**base_params, **configs[params_name]}
    
    model = CatBoostRegressor(**params)
    model.fit(train_pool)
    
    return model

def train_ensemble(X_train, y_train, X_test, cat_features):
    """Обучает ансамбль из 3 моделей с разными настройками."""
    
    print("\n" + "="*80)
    print("🎭 TRAINING ENSEMBLE OF 3 MODELS")
    print("="*80)
    
    models = {}
    
    for config_name in ['conservative', 'balanced', 'aggressive']:
        print(f"\n🔧 Training {config_name} model...")
        model = train_model_with_params(X_train, y_train, cat_features, config_name)
        models[config_name] = model
        print(f"   ✅ Done")
    
    # Предсказания
    test_pool = Pool(X_test, cat_features=cat_features)
    
    predictions = {}
    for name, model in models.items():
        preds_log = model.predict(test_pool)
        preds = np.expm1(preds_log)
        predictions[name] = preds
        print(f"\n{name:12} predictions: [{preds.min():.0f}, {preds.max():.0f}], median: {np.median(preds):.0f}")
    
    # Усреднение
    ensemble_preds = np.mean([predictions['conservative'], 
                              predictions['balanced'], 
                              predictions['aggressive']], axis=0)
    
    print(f"\nEnsemble avg predictions: [{ensemble_preds.min():.0f}, {ensemble_preds.max():.0f}], median: {np.median(ensemble_preds):.0f}")
    
    return models, ensemble_preds, predictions

def weighted_ensemble(predictions, weights=None):
    """Взвешенный ансамбль."""
    if weights is None:
        weights = [0.25, 0.5, 0.25]  # Больше веса на balanced
    
    return (
        weights[0] * predictions['conservative'] +
        weights[1] * predictions['balanced'] +
        weights[2] * predictions['aggressive']
    )

def run_ensemble_pipeline():
    print("\n" + "="*80)
    print("🎯 ENSEMBLE PIPELINE")
    print("="*80 + "\n")
    
    # Загрузка
    train = pd.read_csv(TRAIN_DATA_PATH)
    test = pd.read_csv(TEST_DATA_PATH)
    
    train.columns = train.columns.str.strip()
    test.columns = test.columns.str.strip()
    
    print(f"Train: {train.shape}")
    print(f"Test:  {test.shape}")

    # Вычисляем глобальные статистики из трейна
    print("\n📊 Computing global statistics from train...")
    global_stats = compute_global_stats(train)

    # Признаки
    print("\n🔧 Generating features...")
    X_train, y_train = prepare_features_temporal_robust(df=train, global_stats=None, is_train=True)
    X_test, _ = prepare_features_temporal_robust(df=test, global_stats=global_stats, is_train=False)
    
    print(f"Features: {X_train.shape[1]}")
    
    cat_features = ['CHANNEL_NAME', 'cpm_bin', 'year', 'month', 'day_of_week', 'quarter']
    
    # Обучение ансамбля
    models, ensemble_preds, all_preds = train_ensemble(X_train, y_train, X_test, cat_features)
    
    # Клипирование (на всякий случай)
    ensemble_preds = np.maximum(0, ensemble_preds)
    
    # Сохранение сабмитов
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    
    # 1. Средний ансамбль
    sub_avg = pd.read_csv(TEST_DATA_PATH)
    sub_avg.columns = sub_avg.columns.str.strip()
    sub_avg['VIEWS'] = np.round(ensemble_preds).astype(int)
    path_avg = SUBMISSIONS_DIR / f"sub_ensemble_avg_{timestamp}.csv"
    sub_avg.to_csv(path_avg, index=False)
    print(f"\n✅ Average ensemble saved: {path_avg}")
    
    # 2. Взвешенный ансамбль (больше веса на balanced)
    weighted_preds = weighted_ensemble(all_preds, weights=[0.2, 0.6, 0.2])
    weighted_preds = np.maximum(0, weighted_preds)
    
    sub_weighted = pd.read_csv(TEST_DATA_PATH)
    sub_weighted.columns = sub_weighted.columns.str.strip()
    sub_weighted['VIEWS'] = np.round(weighted_preds).astype(int)
    path_weighted = SUBMISSIONS_DIR / f"sub_ensemble_weighted_{timestamp}.csv"
    sub_weighted.to_csv(path_weighted, index=False)
    print(f"✅ Weighted ensemble saved: {path_weighted}")
    
    # 3. Медианный ансамбль (самый робастный к выбросам)
    median_preds = np.median([all_preds['conservative'], 
                               all_preds['balanced'], 
                               all_preds['aggressive']], axis=0)
    median_preds = np.maximum(0, median_preds)
    
    sub_median = pd.read_csv(TEST_DATA_PATH)
    sub_median.columns = sub_median.columns.str.strip()
    sub_median['VIEWS'] = np.round(median_preds).astype(int)
    path_median = SUBMISSIONS_DIR / f"sub_ensemble_median_{timestamp}.csv"
    sub_median.to_csv(path_median, index=False)
    print(f"✅ Median ensemble saved: {path_median}")
    
    # Сравнение
    print("\n" + "="*80)
    print("📊 ENSEMBLE COMPARISON")
    print("="*80)
    print(f"{'Method':<20} {'Min':>10} {'Max':>10} {'Median':>10} {'Mean':>10}")
    print("-"*80)
    
    for name, sub_df, path in [
        ('Average', sub_avg, path_avg),
        ('Weighted (0.2,0.6,0.2)', sub_weighted, path_weighted),
        ('Median', sub_median, path_median)
    ]:
        print(f"{name:<20} {sub_df['VIEWS'].min():>10} {sub_df['VIEWS'].max():>10} "
              f"{sub_df['VIEWS'].median():>10.0f} {sub_df['VIEWS'].mean():>10.0f}")
    
    print("\n💡 RECOMMENDATION:")
    print("   Try submitting all 3 versions and compare Public Scores.")
    print("   Median ensemble is usually most robust to outliers.")
    
    return models, sub_avg, sub_weighted, sub_median

if __name__ == "__main__":
    models, sub_avg, sub_weighted, sub_median = run_ensemble_pipeline()