# src/train_with_subscribers.py

"""
Переобучение модели с учётом данных о подписчиках.
Специально для работы с новыми каналами.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

sys.path.append(str(Path(__file__).parent))

from config import (TRAIN_DATA_PATH, TEST_DATA_PATH, DATA_DIR, 
                    SUBMISSIONS_DIR, MODELS_DIR, RANDOM_STATE)
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error

def load_data_with_subscribers():
    """Загружает данные и мерджит с подписчиками."""
    
    # Основные данные
    train = pd.read_csv(TRAIN_DATA_PATH)
    test = pd.read_csv(TEST_DATA_PATH)
    
    train.columns = train.columns.str.strip()
    test.columns = test.columns.str.strip()
    
    train['DATE'] = pd.to_datetime(train['DATE'])
    test['DATE'] = pd.to_datetime(test['DATE'])
    
    # Подписчики
    subs_df = pd.read_csv(DATA_DIR / 'channel_subscribers.csv')
    subs_df.columns = subs_df.columns.str.strip()
    
    print(f"📊 Subscribers data: {len(subs_df)} channels")
    
    # Мержим
    train = train.merge(subs_df, on='CHANNEL_NAME', how='left')
    test = test.merge(subs_df, on='CHANNEL_NAME', how='left')
    
    # Важная проверка
    train_with_subs = train['subscribers'].notna().sum()
    test_with_subs = test['subscribers'].notna().sum()
    
    print(f"   Train channels with subscribers: {train_with_subs}/{len(train)} ({train_with_subs/len(train)*100:.1f}%)")
    print(f"   Test channels with subscribers: {test_with_subs}/{len(test)} ({test_with_subs/len(test)*100:.1f}%)")
    
    # Заполняем пропуски медианой из ТРЕЙНА
    median_subs = train['subscribers'].median()
    train['subscribers'] = train['subscribers'].fillna(median_subs)
    test['subscribers'] = test['subscribers'].fillna(median_subs)
    
    print(f"   Median subscribers (fillna): {median_subs:.0f}")
    
    return train, test

def prepare_features_with_subscribers(df, global_stats=None, is_train=True):
    """
    Генерирует признаки с учётом подписчиков.
    
    КРИТИЧЕСКИ ВАЖНО для новых каналов:
    - subscribers становится главным сигналом
    - CPM/subscribers ratio
    - Expected VIEWS на основе медианы для похожих по размеру каналов
    """
    
    df = df.copy()
    
    # ========== 1. БАЗОВЫЕ ВРЕМЕННЫЕ ПРИЗНАКИ ==========
    df['year'] = df['DATE'].dt.year
    df['month'] = df['DATE'].dt.month
    df['day_of_week'] = df['DATE'].dt.dayofweek
    df['quarter'] = df['DATE'].dt.quarter
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # Циклические
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # ========== 2. CPM ПРИЗНАКИ ==========
    df['log_cpm'] = np.log1p(df['CPM'])
    df['sqrt_cpm'] = np.sqrt(df['CPM'])
    
    if is_train:
        cpm_quantiles = df['CPM'].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).values
        df['cpm_bin'] = pd.qcut(df['CPM'], q=10, labels=False, duplicates='drop')
    else:
        cpm_quantiles = global_stats['cpm_quantiles']
        _, bins = pd.qcut(global_stats['ref_cpm'], q=10, labels=False, duplicates='drop', retbins=True)
        df['cpm_bin'] = pd.cut(df['CPM'], bins=bins, labels=False, include_lowest=True).fillna(5)
    
    df['cpm_vs_median'] = df['CPM'] - cpm_quantiles[2]
    
    # ========== 3. SUBSCRIBERS ПРИЗНАКИ (КЛЮЧЕВЫЕ!) ==========
    
    df['log_subscribers'] = np.log1p(df['subscribers'])
    df['sqrt_subscribers'] = np.sqrt(df['subscribers'])
    
    # Бины по размеру канала
    if is_train:
        df['subs_bin'] = pd.qcut(df['subscribers'], q=10, labels=False, duplicates='drop')
    else:
        _, bins = pd.qcut(global_stats['ref_subs'], q=10, labels=False, duplicates='drop', retbins=True)
        df['subs_bin'] = pd.cut(df['subscribers'], bins=bins, labels=False, include_lowest=True).fillna(5)
    
    # CPM per subscriber (показатель "дороговизны")
    df['cpm_per_k_subs'] = df['CPM'] / (df['subscribers'] / 1000 + 1)
    df['log_cpm_per_k_subs'] = np.log1p(df['cpm_per_k_subs'])
    
    # ========== 4. СТАТИСТИКИ ПО РАЗМЕРУ КАНАЛА ==========
    
    if is_train and 'VIEWS' in df.columns:
        # Для каждого бина подписчиков - медианные VIEWS
        subs_bin_stats = df.groupby('subs_bin')['VIEWS'].agg(['median', 'mean', 'std'])
        
        df['subs_bin_median'] = df['subs_bin'].map(subs_bin_stats['median'])
        df['subs_bin_mean'] = df['subs_bin'].map(subs_bin_stats['mean'])
        df['subs_bin_std'] = df['subs_bin'].map(subs_bin_stats['std']).fillna(0)
        
        # Статистики по CPM bins
        cpm_bin_stats = df.groupby('cpm_bin')['VIEWS'].median()
        df['cpm_bin_median'] = df['cpm_bin'].map(cpm_bin_stats)
        
    else:
        # Для теста - из global_stats
        df['subs_bin_median'] = df['subs_bin'].map(global_stats['subs_bin_median']).fillna(global_stats['global_views_median'])
        df['subs_bin_mean'] = df['subs_bin'].map(global_stats['subs_bin_mean']).fillna(global_stats['global_views_mean'])
        df['subs_bin_std'] = df['subs_bin'].map(global_stats['subs_bin_std']).fillna(0)
        df['cpm_bin_median'] = df['cpm_bin'].map(global_stats['cpm_bin_median']).fillna(global_stats['global_views_median'])
    
    # ========== 5. EXPECTED VIEWS (на основе подписчиков) ==========
    
    # Средний reach rate (VIEWS / subscribers) по размеру канала
    if is_train and 'VIEWS' in df.columns:
        df['reach_rate'] = df['VIEWS'] / (df['subscribers'] + 1)
        
        # Median reach rate по бинам
        reach_by_bin = df.groupby('subs_bin')['reach_rate'].median()
        df['median_reach_rate'] = df['subs_bin'].map(reach_by_bin)
        
    else:
        df['median_reach_rate'] = df['subs_bin'].map(global_stats['reach_by_bin']).fillna(global_stats['global_reach_rate'])
    
    # Оценка VIEWS на основе подписчиков и reach rate
    df['views_from_subs'] = df['subscribers'] * df['median_reach_rate']
    
    # Взвешенная оценка (VIEWS от подписчиков + VIEWS от CPM)
    df['views_estimate'] = 0.6 * df['views_from_subs'] + 0.4 * df['subs_bin_median']
    
    # ========== 6. ВРЕМЕННЫЕ АГРЕГАТЫ ==========
    
    if is_train and 'VIEWS' in df.columns:
        dow_views = df.groupby('day_of_week')['VIEWS'].median()
        month_views = df.groupby('month')['VIEWS'].median()
        
        df['dow_views_median'] = df['day_of_week'].map(dow_views)
        df['month_views_median'] = df['month'].map(month_views)
    else:
        df['dow_views_median'] = df['day_of_week'].map(global_stats['dow_views_median']).fillna(global_stats['global_views_median'])
        df['month_views_median'] = df['month'].map(global_stats['month_views_median']).fillna(global_stats['global_views_median'])
    
    # ========== 7. ФИНАЛЬНЫЙ СПИСОК ПРИЗНАКОВ ==========
    
    features = [
        # Основные
        'CPM', 'log_cpm', 'sqrt_cpm', 'cpm_bin', 'cpm_vs_median',
        
        # Subscribers (КЛЮЧЕВЫЕ!)
        'subscribers', 'log_subscribers', 'sqrt_subscribers', 'subs_bin',
        'cpm_per_k_subs', 'log_cpm_per_k_subs',
        
        # Временные
        'month_sin', 'month_cos', 'day_sin', 'day_cos',
        'year', 'month', 'day_of_week', 'quarter', 'is_weekend',
        
        # Статистики по бинам
        'subs_bin_median', 'subs_bin_mean', 'subs_bin_std',
        'cpm_bin_median',
        
        # Expected VIEWS
        'median_reach_rate', 'views_from_subs', 'views_estimate',
        
        # Временные агрегаты
        'dow_views_median', 'month_views_median'
    ]
    
    # Проверка
    missing = set(features) - set(df.columns)
    if missing:
        print(f"⚠️  Missing: {missing}")
        for col in missing:
            df[col] = 0
    
    target = df['VIEWS'] if 'VIEWS' in df.columns else None
    return df[features], target

def compute_global_stats_with_subs(train_df):
    """Вычисляет статистики с учётом подписчиков."""
    
    train_df = train_df.copy()
    
    # Временные признаки для группировок
    train_df['month'] = train_df['DATE'].dt.month
    train_df['day_of_week'] = train_df['DATE'].dt.dayofweek
    
    # Бины
    train_df['subs_bin'] = pd.qcut(train_df['subscribers'], q=10, labels=False, duplicates='drop')
    train_df['cpm_bin'] = pd.qcut(train_df['CPM'], q=10, labels=False, duplicates='drop')
    
    # Статистики
    cpm_quantiles = train_df['CPM'].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).values
    
    subs_bin_stats = train_df.groupby('subs_bin')['VIEWS'].agg(['median', 'mean', 'std'])
    cpm_bin_stats = train_df.groupby('cpm_bin')['VIEWS'].median()
    
    # Reach rate
    train_df['reach_rate'] = train_df['VIEWS'] / (train_df['subscribers'] + 1)
    reach_by_bin = train_df.groupby('subs_bin')['reach_rate'].median()
    
    dow_views = train_df.groupby('day_of_week')['VIEWS'].median()
    month_views = train_df.groupby('month')['VIEWS'].median()
    
    stats = {
        'cpm_quantiles': cpm_quantiles,
        'ref_cpm': train_df['CPM'],  # Для qcut bins
        'ref_subs': train_df['subscribers'],  # Для qcut bins
        'global_views_mean': train_df['VIEWS'].mean(),
        'global_views_median': train_df['VIEWS'].median(),
        'global_reach_rate': train_df['reach_rate'].median(),
        'subs_bin_median': subs_bin_stats['median'].to_dict(),
        'subs_bin_mean': subs_bin_stats['mean'].to_dict(),
        'subs_bin_std': subs_bin_stats['std'].fillna(0).to_dict(),
        'cpm_bin_median': cpm_bin_stats.to_dict(),
        'reach_by_bin': reach_by_bin.to_dict(),
        'dow_views_median': dow_views.to_dict(),
        'month_views_median': month_views.to_dict(),
    }
    
    return stats

def train_model_with_cv(X_train, y_train, n_splits=5):
    """K-Fold CV (для новых каналов порядок не важен)."""
    
    y_train_log = np.log1p(y_train)
    
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    
    scores = []
    
    print("\n🔄 K-Fold Cross-Validation")
    print("="*80)
    
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_train)):
        print(f"\n📊 Fold {fold_idx + 1}/{n_splits}")
        
        X_tr = X_train.iloc[train_idx]
        X_val = X_train.iloc[val_idx]
        y_tr = y_train_log.iloc[train_idx]
        y_val = y_train_log.iloc[val_idx]
        
        train_pool = Pool(X_tr, y_tr, cat_features=['cpm_bin', 'subs_bin'])
        val_pool = Pool(X_val, y_val, cat_features=['cpm_bin', 'subs_bin'])
        
        params = {
            'iterations': 2500,
            'learning_rate': 0.02,
            'depth': 7,
            'l2_leaf_reg': 5.0,
            'random_strength': 1.5,
            'bagging_temperature': 0.3,
            'border_count': 128,
            'loss_function': 'MAE',
            'eval_metric': 'MAE',
            'random_state': RANDOM_STATE,
            'verbose': False,
            'early_stopping_rounds': 200,
            'use_best_model': True,
        }
        
        model = CatBoostRegressor(**params)
        model.fit(train_pool, eval_set=val_pool)
        
        # Метрики
        preds_log = model.predict(X_val)
        preds = np.expm1(preds_log)
        y_val_orig = np.expm1(y_val)
        
        mae = mean_absolute_error(y_val_orig, preds)
        rmse = np.sqrt(mean_squared_error(y_val_orig, preds))
        
        scores.append({'mae': mae, 'rmse': rmse, 'best_iter': model.best_iteration_})
        
        print(f"   MAE:  {mae:.2f}")
        print(f"   RMSE: {rmse:.2f}")
    
    # Средние
    print("\n" + "="*80)
    print("📈 AVERAGE CV SCORES:")
    print("="*80)
    avg_mae = np.mean([s['mae'] for s in scores])
    avg_rmse = np.mean([s['rmse'] for s in scores])
    avg_iter = int(np.mean([s['best_iter'] for s in scores]))
    
    print(f"   MAE:  {avg_mae:.2f} (±{np.std([s['mae'] for s in scores]):.2f})")
    print(f"   RMSE: {avg_rmse:.2f}")
    print(f"   Avg best iter: {avg_iter}")
    
    return scores, avg_iter

def run_train_with_subscribers():
    print("="*80)
    print("🔬 TRAINING MODEL WITH SUBSCRIBERS DATA")
    print("="*80 + "\n")
    
    # Загрузка
    print("📥 Loading data with subscribers...")
    train, test = load_data_with_subscribers()
    
    # Статистики
    print("\n📊 Computing statistics...")
    global_stats = compute_global_stats_with_subs(train)
    
    # Признаки
    print("\n🔧 Generating features...")
    X_train, y_train = prepare_features_with_subscribers(train, is_train=True)
    X_test, _ = prepare_features_with_subscribers(test, global_stats=global_stats, is_train=False)
    
    print(f"   Features: {X_train.shape[1]}")
    print(f"   Train: {X_train.shape}")
    print(f"   Test:  {X_test.shape}")
    
    # CV
    scores, avg_iter = train_model_with_cv(X_train, y_train, n_splits=5)
    
    # Финальная модель
    print("\n🚀 Training final model...")
    
    y_train_log = np.log1p(y_train)
    train_pool = Pool(X_train, y_train_log, cat_features=['cpm_bin', 'subs_bin'])
    test_pool = Pool(X_test, cat_features=['cpm_bin', 'subs_bin'])
    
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
    
    # Feature importance
    importance = final_model.get_feature_importance(train_pool)
    importance_df = pd.DataFrame({
        'feature': X_train.columns,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    print("\n📊 Top 15 Features:")
    print(importance_df.head(15).to_string(index=False))
    
    # Предсказания
    preds_log = final_model.predict(test_pool)
    preds = np.expm1(preds_log)
    preds = np.maximum(0, preds)
    
    print(f"\n🔮 Predictions:")
    print(f"   Range: [{preds.min():.0f}, {preds.max():.0f}]")
    print(f"   Median: {np.median(preds):.0f}")
    
    # Сохранение
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    
    # Модель
    model_path = MODELS_DIR / f"with_subscribers_{timestamp}.cbm"
    final_model.save_model(str(model_path))
    print(f"\n✅ Model saved: {model_path}")
    
    # Submission
    submission = pd.read_csv(TEST_DATA_PATH)
    submission.columns = submission.columns.str.strip()
    submission['VIEWS'] = np.round(preds).astype(int)
    
    sub_path = SUBMISSIONS_DIR / f"sub_with_subscribers_{timestamp}.csv"
    submission.to_csv(sub_path, index=False)
    print(f"✅ Submission saved: {sub_path}")
    
    print("\n" + "="*80)
    print("✅ TRAINING COMPLETE")
    print("="*80)
    
    return final_model, submission

if __name__ == "__main__":
    model, submission = run_train_with_subscribers()