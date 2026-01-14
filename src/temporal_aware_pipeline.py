# src/temporal_aware_pipeline.py

"""
ПРОБЛЕМА: Тест содержит данные из ПРОШЛОГО (2023), которых нет в трейне (2024-2025).
РЕШЕНИЕ: Использовать ВСЕ доступные данные для обучения, игнорируя временной порядок.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).parent / 'src'))

from config import TRAIN_DATA_PATH, TEST_DATA_PATH, SUBMISSIONS_DIR, MODELS_DIR, RANDOM_STATE, CV_FOLDS
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error

def prepare_features_temporal_robust(df: pd.DataFrame, 
                                     global_stats: dict = None,
                                     is_train: bool = True) -> tuple:
    """
    Признаки, которые НЕ зависят от временного порядка.
    
    Args:
        df: датафрейм для обработки
        global_stats: словарь со статистиками из трейна (для теста)
        is_train: флаг режима
    """
    df = df.copy()
    df.columns = df.columns.str.strip()
    df['DATE'] = pd.to_datetime(df['DATE'])
    
    # ========== 1. ВРЕМЕННЫЕ ПРИЗНАКИ (БЕЗ ТРЕНДОВ!) ==========
    df['year'] = df['DATE'].dt.year
    df['month'] = df['DATE'].dt.month
    df['day_of_week'] = df['DATE'].dt.dayofweek
    df['day_of_month'] = df['DATE'].dt.day
    df['quarter'] = df['DATE'].dt.quarter
    df['week_of_year'] = df['DATE'].dt.isocalendar().week.astype(int)
    
    # Циклические признаки (важны для сезонности)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['week_sin'] = np.sin(2 * np.pi * df['week_of_year'] / 52)
    df['week_cos'] = np.cos(2 * np.pi * df['week_of_year'] / 52)
    
    # Бинарные признаки
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    df['is_monday'] = (df['day_of_week'] == 0).astype(int)
    df['is_month_start'] = (df['day_of_month'] <= 7).astype(int)
    df['is_month_end'] = (df['day_of_month'] >= 24).astype(int)
    df['is_summer'] = df['month'].isin([6, 7, 8]).astype(int)
    df['is_winter'] = df['month'].isin([12, 1, 2]).astype(int)
    
    # ========== 2. CPM ПРИЗНАКИ ==========
    df['log_cpm'] = np.log1p(df['CPM'])
    df['sqrt_cpm'] = np.sqrt(df['CPM'])
    df['cpm_squared'] = df['CPM'] ** 2
    
    # Статистики CPM
    if is_train:
        cpm_stats = df['CPM'].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).values
    else:
        cpm_stats = global_stats['cpm_quantiles']
    
    df['cpm_vs_p10'] = df['CPM'] - cpm_stats[0]
    df['cpm_vs_p25'] = df['CPM'] - cpm_stats[1]
    df['cpm_vs_median'] = df['CPM'] - cpm_stats[2]
    df['cpm_vs_p75'] = df['CPM'] - cpm_stats[3]
    df['cpm_vs_p90'] = df['CPM'] - cpm_stats[4]
    
    # Бины CPM
    if is_train:
        df['cpm_bin'] = pd.qcut(df['CPM'], q=20, labels=False, duplicates='drop')
        cpm_bins = None
    else:
        cpm_bins = global_stats['cpm_bins']
        df['cpm_bin'] = pd.cut(df['CPM'], bins=cpm_bins, labels=False, include_lowest=True)
        df['cpm_bin'] = df['cpm_bin'].fillna(10).astype(int)
    
    # ========== 3. TARGET ENCODING КАНАЛОВ ==========
    
    def safe_divide(a, b, default=0):
        return np.where(b != 0, a / b, default)
    
    if is_train and 'VIEWS' in df.columns:
        # K-Fold encoding для трейна
        df['channel_views_mean'] = np.nan
        df['channel_views_median'] = np.nan
        df['channel_views_std'] = np.nan
        df['channel_cpm_mean'] = np.nan
        
        kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        
        global_views_mean = df['VIEWS'].mean()
        global_views_median = df['VIEWS'].median()
        global_views_std = df['VIEWS'].std()
        global_cpm_mean = df['CPM'].mean()
        
        for train_idx, val_idx in kf.split(df):
            fold_train = df.iloc[train_idx]
            
            # Bayesian smoothing
            agg = fold_train.groupby('CHANNEL_NAME')['VIEWS'].agg(['sum', 'count', 'median', 'std'])
            alpha_mean = 15
            alpha_median = 10
            
            agg['smooth_mean'] = (agg['sum'] + alpha_mean * global_views_mean) / (agg['count'] + alpha_mean)
            agg['smooth_median'] = (agg['median'] * agg['count'] + alpha_median * global_views_median) / (agg['count'] + alpha_median)
            agg['smooth_std'] = agg['std'].fillna(global_views_std)
            
            cpm_agg = fold_train.groupby('CHANNEL_NAME')['CPM'].mean()
            
            # Применяем
            df.loc[df.index[val_idx], 'channel_views_mean'] = df.loc[df.index[val_idx], 'CHANNEL_NAME'].map(agg['smooth_mean'])
            df.loc[df.index[val_idx], 'channel_views_median'] = df.loc[df.index[val_idx], 'CHANNEL_NAME'].map(agg['smooth_median'])
            df.loc[df.index[val_idx], 'channel_views_std'] = df.loc[df.index[val_idx], 'CHANNEL_NAME'].map(agg['smooth_std'])
            df.loc[df.index[val_idx], 'channel_cpm_mean'] = df.loc[df.index[val_idx], 'CHANNEL_NAME'].map(cpm_agg)
        
        # Заполняем NaN
        df['channel_views_mean'] = df['channel_views_mean'].fillna(global_views_mean)
        df['channel_views_median'] = df['channel_views_median'].fillna(global_views_median)
        df['channel_views_std'] = df['channel_views_std'].fillna(global_views_std)
        df['channel_cpm_mean'] = df['channel_cpm_mean'].fillna(global_cpm_mean)
        
        # Частота канала
        channel_counts = df.groupby('CHANNEL_NAME').size()
        df['channel_frequency'] = df['CHANNEL_NAME'].map(channel_counts)
        
    else:
        # Для теста - используем готовые маппинги из global_stats
        df['channel_views_mean'] = df['CHANNEL_NAME'].map(global_stats['channel_views_mean']).fillna(global_stats['global_views_mean'])
        df['channel_views_median'] = df['CHANNEL_NAME'].map(global_stats['channel_views_median']).fillna(global_stats['global_views_median'])
        df['channel_views_std'] = df['CHANNEL_NAME'].map(global_stats['channel_views_std']).fillna(global_stats['global_views_std'])
        df['channel_cpm_mean'] = df['CHANNEL_NAME'].map(global_stats['channel_cpm_mean']).fillna(global_stats['global_cpm_mean'])
        df['channel_frequency'] = df['CHANNEL_NAME'].map(global_stats['channel_frequency']).fillna(global_stats['global_channel_freq'])
    
    # Логарифмы и производные
    df['log_channel_views_mean'] = np.log1p(df['channel_views_mean'])
    df['log_channel_views_median'] = np.log1p(df['channel_views_median'])
    df['log_channel_frequency'] = np.log1p(df['channel_frequency'])
    
    # Коэффициент вариации
    df['channel_cv'] = safe_divide(df['channel_views_std'], df['channel_views_mean'])
    
    # Флаги
    df['is_rare_channel'] = (df['channel_frequency'] <= 5).astype(int)
    df['is_very_rare'] = (df['channel_frequency'] <= 2).astype(int)
    
    # ========== 4. INTERACTION FEATURES ==========
    
    # CPM vs channel average
    df['cpm_vs_channel_mean'] = df['CPM'] - df['channel_cpm_mean']
    df['cpm_ratio_channel'] = safe_divide(df['CPM'], df['channel_cpm_mean'], default=1.0)
    
    # Expected efficiency
    df['views_per_cpm_channel'] = safe_divide(df['channel_views_median'], df['CPM'])
    df['expected_views'] = df['views_per_cpm_channel'] * df['CPM']
    
    # Для редких каналов - используем глобальную статистику
    if is_train:
        global_views_per_cpm = df['VIEWS'].median() / df['CPM'].median()
    else:
        global_views_per_cpm = global_stats['global_views_per_cpm']
    
    df['global_views_estimate'] = global_views_per_cpm * df['CPM']
    
    # Weighted estimate
    weight_channel = np.clip(df['channel_frequency'] / 10, 0, 1)
    df['weighted_views_estimate'] = (
        weight_channel * df['expected_views'] + 
        (1 - weight_channel) * df['global_views_estimate']
    )
    
    # ========== 5. АГРЕГАТЫ ПО ВРЕМЕНИ ==========
    
    if is_train and 'VIEWS' in df.columns:
        # Считаем агрегаты
        dow_agg = df.groupby('day_of_week')['VIEWS'].agg(['mean', 'median'])
        month_agg = df.groupby('month')['VIEWS'].agg(['mean', 'median'])
        quarter_agg = df.groupby('quarter')['VIEWS'].median()
        
        df['dow_views_mean'] = df['day_of_week'].map(dow_agg['mean'])
        df['dow_views_median'] = df['day_of_week'].map(dow_agg['median'])
        df['month_views_mean'] = df['month'].map(month_agg['mean'])
        df['month_views_median'] = df['month'].map(month_agg['median'])
        df['quarter_views_median'] = df['quarter'].map(quarter_agg)
        
    else:
        # Для теста - из global_stats
        df['dow_views_mean'] = df['day_of_week'].map(global_stats['dow_views_mean']).fillna(global_stats['global_views_mean'])
        df['dow_views_median'] = df['day_of_week'].map(global_stats['dow_views_median']).fillna(global_stats['global_views_median'])
        df['month_views_mean'] = df['month'].map(global_stats['month_views_mean']).fillna(global_stats['global_views_mean'])
        df['month_views_median'] = df['month'].map(global_stats['month_views_median']).fillna(global_stats['global_views_median'])
        df['quarter_views_median'] = df['quarter'].map(global_stats['quarter_views_median']).fillna(global_stats['global_views_median'])
    
    # CPM по времени
    if is_train:
        dow_cpm = df.groupby('day_of_week')['CPM'].mean()
        month_cpm = df.groupby('month')['CPM'].mean()
    else:
        dow_cpm = global_stats['dow_cpm_mean']
        month_cpm = global_stats['month_cpm_mean']
    
    df['dow_cpm_mean'] = df['day_of_week'].map(dow_cpm)
    df['month_cpm_mean'] = df['month'].map(month_cpm)
    df['cpm_vs_dow'] = df['CPM'] - df['dow_cpm_mean']
    df['cpm_vs_month'] = df['CPM'] - df['month_cpm_mean']
    
    # ========== 6. ФИНАЛЬНЫЙ СПИСОК ПРИЗНАКОВ ==========
    
    features = [
        # Основные
        'CPM', 'log_cpm', 'sqrt_cpm', 'CHANNEL_NAME',
        
        # CPM детальные
        'cpm_vs_p10', 'cpm_vs_p25', 'cpm_vs_median', 'cpm_vs_p75', 'cpm_vs_p90',
        'cpm_bin',
        
        # Временные циклические
        'month_sin', 'month_cos', 'day_sin', 'day_cos', 'week_sin', 'week_cos',
        
        # Временные категориальные
        'year', 'month', 'day_of_week', 'quarter',
        
        # Временные бинарные
        'is_weekend', 'is_monday', 'is_month_start', 'is_month_end', 
        'is_summer', 'is_winter',
        
        # Статистики каналов
        'channel_views_mean', 'channel_views_median', 'channel_views_std',
        'log_channel_views_mean', 'log_channel_views_median',
        'channel_cpm_mean', 'log_channel_frequency', 'channel_cv',
        'is_rare_channel', 'is_very_rare',
        
        # Interactions
        'cpm_vs_channel_mean', 'cpm_ratio_channel', 'views_per_cpm_channel',
        'expected_views', 'global_views_estimate', 'weighted_views_estimate',
        
        # Временные агрегаты
        'dow_views_mean', 'dow_views_median', 'month_views_mean', 
        'month_views_median', 'quarter_views_median',
        'dow_cpm_mean', 'month_cpm_mean', 'cpm_vs_dow', 'cpm_vs_month'
    ]
    
    # Проверка
    missing = set(features) - set(df.columns)
    if missing:
        print(f"⚠️  Missing: {missing}")
        for col in missing:
            df[col] = 0
    
    target = df['VIEWS'] if 'VIEWS' in df.columns else None
    return df[features], target

def compute_global_stats(train_df):
    """Вычисляет все необходимые статистики из трейна для теста."""
    
    train_df = train_df.copy()
    train_df.columns = train_df.columns.str.strip()
    train_df['DATE'] = pd.to_datetime(train_df['DATE'])
    
    # Временные признаки для агрегатов
    train_df['day_of_week'] = train_df['DATE'].dt.dayofweek
    train_df['month'] = train_df['DATE'].dt.month
    train_df['quarter'] = train_df['DATE'].dt.quarter
    
    # CPM статистики
    cpm_quantiles = train_df['CPM'].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).values
    _, cpm_bins = pd.qcut(train_df['CPM'], q=20, labels=False, duplicates='drop', retbins=True)
    
    # Глобальные статистики
    global_views_mean = train_df['VIEWS'].mean()
    global_views_median = train_df['VIEWS'].median()
    global_views_std = train_df['VIEWS'].std()
    global_cpm_mean = train_df['CPM'].mean()
    global_views_per_cpm = train_df['VIEWS'].median() / train_df['CPM'].median()
    
    # Bayesian encoding для каналов
    alpha_mean = 15
    alpha_median = 10
    
    agg = train_df.groupby('CHANNEL_NAME')['VIEWS'].agg(['sum', 'count', 'median', 'std'])
    agg['smooth_mean'] = (agg['sum'] + alpha_mean * global_views_mean) / (agg['count'] + alpha_mean)
    agg['smooth_median'] = (agg['median'] * agg['count'] + alpha_median * global_views_median) / (agg['count'] + alpha_median)
    agg['smooth_std'] = agg['std'].fillna(global_views_std)
    
    channel_views_mean = agg['smooth_mean'].to_dict()
    channel_views_median = agg['smooth_median'].to_dict()
    channel_views_std = agg['smooth_std'].to_dict()
    
    channel_cpm_mean = train_df.groupby('CHANNEL_NAME')['CPM'].mean().to_dict()
    channel_frequency = train_df.groupby('CHANNEL_NAME').size().to_dict()
    global_channel_freq = train_df.groupby('CHANNEL_NAME').size().median()
    
    # Временные агрегаты
    dow_views = train_df.groupby('day_of_week')['VIEWS'].agg(['mean', 'median'])
    month_views = train_df.groupby('month')['VIEWS'].agg(['mean', 'median'])
    quarter_views = train_df.groupby('quarter')['VIEWS'].median()
    
    dow_cpm = train_df.groupby('day_of_week')['CPM'].mean()
    month_cpm = train_df.groupby('month')['CPM'].mean()
    
    stats = {
        'cpm_quantiles': cpm_quantiles,
        'cpm_bins': cpm_bins,
        'global_views_mean': global_views_mean,
        'global_views_median': global_views_median,
        'global_views_std': global_views_std,
        'global_cpm_mean': global_cpm_mean,
        'global_views_per_cpm': global_views_per_cpm,
        'global_channel_freq': global_channel_freq,
        'channel_views_mean': channel_views_mean,
        'channel_views_median': channel_views_median,
        'channel_views_std': channel_views_std,
        'channel_cpm_mean': channel_cpm_mean,
        'channel_frequency': channel_frequency,
        'dow_views_mean': dow_views['mean'].to_dict(),
        'dow_views_median': dow_views['median'].to_dict(),
        'month_views_mean': month_views['mean'].to_dict(),
        'month_views_median': month_views['median'].to_dict(),
        'quarter_views_median': quarter_views.to_dict(),
        'dow_cpm_mean': dow_cpm.to_dict(),
        'month_cpm_mean': month_cpm.to_dict(),
    }
    
    return stats

def train_model(X_train, y_train, X_val, y_val, cat_features):
    """Обучение одной модели с early stopping."""
    
    # Логарифмируем таргет
    y_train_log = np.log1p(y_train)
    y_val_log = np.log1p(y_val)
    
    # Pools
    train_pool = Pool(X_train, y_train_log, cat_features=cat_features)
    val_pool = Pool(X_val, y_val_log, cat_features=cat_features)
    
    # Параметры
    params = {
        'iterations': 3000,
        'learning_rate': 0.02,
        'depth': 7,
        'l2_leaf_reg': 5.0,
        'random_strength': 1.5,
        'bagging_temperature': 0.3,
        'border_count': 128,
        
        'loss_function': 'MAE',
        'eval_metric': 'MAE',
        
        'random_state': RANDOM_STATE,
        'verbose': 300,
        'early_stopping_rounds': 200,
        'use_best_model': True,
    }
    
    model = CatBoostRegressor(**params)
    model.fit(train_pool, eval_set=val_pool)
    
    # Метрики
    preds_log = model.predict(X_val)
    preds = np.expm1(preds_log)
    y_val_orig = np.expm1(y_val_log)
    
    mae = mean_absolute_error(y_val_orig, preds)
    rmse = np.sqrt(mean_squared_error(y_val_orig, preds))
    
    return model, mae, rmse, model.best_iteration_

def run_temporal_aware_pipeline():
    print("\n" + "="*80)
    print("🔧 TEMPORAL-AWARE PIPELINE")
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
    
    # Генерация признаков
    print("\n🔧 Generating features...")
    X_train, y_train = prepare_features_temporal_robust(train, global_stats=None, is_train=True)
    X_test, _ = prepare_features_temporal_robust(test, global_stats=global_stats, is_train=False)
    
    print(f"Features: {X_train.shape[1]}")
    
    # Categorical features
    cat_features = ['CHANNEL_NAME', 'cpm_bin', 'year', 'month', 'day_of_week', 'quarter']
    
    # K-Fold CV
    print("\n🔄 K-Fold Cross-Validation (shuffled)...")
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    
    scores = []
    models = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_train)):
        print(f"\n📊 Fold {fold_idx + 1}/{CV_FOLDS}")
        
        X_tr = X_train.iloc[train_idx]
        X_val = X_train.iloc[val_idx]
        y_tr = y_train.iloc[train_idx]
        y_val = y_train.iloc[val_idx]
        
        model, mae, rmse, best_iter = train_model(X_tr, y_tr, X_val, y_val, cat_features)
        
        scores.append({'mae': mae, 'rmse': rmse, 'best_iter': best_iter})
        models.append(model)
        
        print(f"   MAE:  {mae:.2f}")
        print(f"   RMSE: {rmse:.2f}")
        print(f"   Best iter: {best_iter}")
    
    # Средние метрики
    print("\n" + "="*80)
    print("📈 AVERAGE CV SCORES:")
    print("="*80)
    avg_mae = np.mean([s['mae'] for s in scores])
    avg_rmse = np.mean([s['rmse'] for s in scores])
    avg_iter = int(np.mean([s['best_iter'] for s in scores]))
    
    print(f"   MAE:  {avg_mae:.2f} (±{np.std([s['mae'] for s in scores]):.2f})")
    print(f"   RMSE: {avg_rmse:.2f} (±{np.std([s['rmse'] for s in scores]):.2f})")
    print(f"   Avg best iter: {avg_iter}")
    
    # Финальная модель
    print("\n🚀 Training final model on full train set...")
    
    y_train_log = np.log1p(y_train)
    train_pool = Pool(X_train, y_train_log, cat_features=cat_features)
    test_pool = Pool(X_test, cat_features=cat_features)
    
    params = {
        'iterations': avg_iter + 100,
        'learning_rate': 0.02,
        'depth': 7,
        'l2_leaf_reg': 5.0,
        'random_strength': 1.5,
        'bagging_temperature': 0.3,
        'border_count': 128,
        'loss_function': 'MAE',
        'random_state': RANDOM_STATE,
        'verbose': 300,
    }
    
    final_model = CatBoostRegressor(**params)
    final_model.fit(train_pool)
    
    # Предсказание
    preds_log = final_model.predict(test_pool)
    preds = np.expm1(preds_log)
    preds = np.maximum(0, preds)
    
    # Feature importance
    importance = final_model.get_feature_importance(train_pool)
    importance_df = pd.DataFrame({
        'feature': X_train.columns,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    print("\n📊 Top 20 Features:")
    print(importance_df.head(20).to_string(index=False))
    
    # Submission
    submission = pd.read_csv(TEST_DATA_PATH)
    submission.columns = submission.columns.str.strip()
    submission['VIEWS'] = np.round(preds).astype(int)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    sub_path = SUBMISSIONS_DIR / f"sub_temporal_aware_{timestamp}.csv"
    submission.to_csv(sub_path, index=False)
    
    print(f"\n✅ Submission saved: {sub_path}")
    print(f"   Predictions: [{submission['VIEWS'].min()}, {submission['VIEWS'].max()}]")
    print(f"   Median: {submission['VIEWS'].median():.0f}")
    
    # Сохранение модели
    model_path = MODELS_DIR / f"temporal_aware_{timestamp}.cbm"
    final_model.save_model(str(model_path))
    print(f"✅ Model saved: {model_path}")
    
    return final_model, submission, scores

if __name__ == "__main__":
    model, submission, scores = run_temporal_aware_pipeline()