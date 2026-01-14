# src/postprocessing_fixes.py

"""
Различные методы постобработки для улучшения Public Score.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

from config import TRAIN_DATA_PATH, SUBMISSIONS_DIR

def load_latest_submission():
    """Загружает последний сабмит."""
    sub_files = list(SUBMISSIONS_DIR.glob("sub_temporal_aware_*.csv"))
    if not sub_files:
        raise FileNotFoundError("No submissions found!")
    
    latest = max(sub_files, key=lambda p: p.stat().st_mtime)
    return pd.read_csv(latest)

def load_train_stats():
    """Загружает статистики из трейна."""
    train = pd.read_csv(TRAIN_DATA_PATH)
    train.columns = train.columns.str.strip()
    return train

def apply_quantile_clipping(submission, train, lower_q=0.001, upper_q=0.999):
    """
    Метод 1: Клиппинг по квантилям трейна.
    Обрезает экстремальные предсказания.
    """
    lower_bound = train['VIEWS'].quantile(lower_q)
    upper_bound = train['VIEWS'].quantile(upper_q)
    
    sub = submission.copy()
    original_views = sub['VIEWS'].copy()
    
    sub['VIEWS'] = np.clip(sub['VIEWS'], lower_bound, upper_bound)
    
    n_clipped = (original_views != sub['VIEWS']).sum()
    print(f"Clipped {n_clipped}/{len(sub)} predictions ({n_clipped/len(sub)*100:.1f}%)")
    print(f"Bounds: [{lower_bound:.0f}, {upper_bound:.0f}]")
    
    return sub

def apply_log_space_rounding(submission):
    """
    Метод 2: Округление в log-пространстве.
    Если метрика - log MAE, это может помочь.
    """
    sub = submission.copy()
    
    # Переводим в log-пространство, округляем, возвращаем обратно
    log_views = np.log1p(sub['VIEWS'])
    log_views_rounded = np.round(log_views, decimals=2)  # Округляем до 2 знаков
    sub['VIEWS'] = np.round(np.expm1(log_views_rounded)).astype(int)
    
    return sub

def apply_channel_median_smoothing(submission, train, alpha=0.3):
    """
    Метод 3: Сглаживание к медиане канала.
    Для каналов с малым числом наблюдений - двигаем предсказания к их медиане.
    """
    sub = submission.copy()
    sub.columns = sub.columns.str.strip()
    train.columns = train.columns.str.strip()
    
    # Медианы по каналам
    channel_medians = train.groupby('CHANNEL_NAME')['VIEWS'].median().to_dict()
    channel_counts = train.groupby('CHANNEL_NAME').size().to_dict()
    
    # Для каналов с малым кол-вом данных - сглаживаем к медиане
    for idx, row in sub.iterrows():
        channel = row['CHANNEL_NAME']
        
        if channel in channel_medians:
            median_val = channel_medians[channel]
            count = channel_counts.get(channel, 0)
            
            # Если канал редкий (<=5 наблюдений) - применяем сглаживание
            if count <= 5:
                # Weighted average: больше вес на медиану для редких каналов
                weight_median = 1 - (count / 5)  # 1.0 для count=0, 0.0 для count=5
                smoothed = alpha * weight_median * median_val + (1 - alpha * weight_median) * row['VIEWS']
                sub.at[idx, 'VIEWS'] = int(round(smoothed))
    
    return sub

def apply_robust_scaling(submission, train):
    """
    Метод 4: Robust scaling по CPM bins.
    Масштабируем предсказания относительно трейна в той же CPM категории.
    """
    sub = submission.copy()
    sub.columns = sub.columns.str.strip()
    train.columns = train.columns.str.strip()
    
    # Создаем CPM bins
    sub['cpm_bin'] = pd.qcut(sub['CPM'], q=10, labels=False, duplicates='drop')
    train['cpm_bin'] = pd.qcut(train['CPM'], q=10, labels=False, duplicates='drop')
    
    # Для каждого бина - сравниваем распределение
    for bin_id in sub['cpm_bin'].unique():
        sub_mask = sub['cpm_bin'] == bin_id
        train_mask = train['cpm_bin'] == bin_id
        
        if train_mask.sum() > 0:
            # Статистики из трейна
            train_median = train.loc[train_mask, 'VIEWS'].median()
            train_std = train.loc[train_mask, 'VIEWS'].std()
            
            # Статистики предсказаний
            pred_median = sub.loc[sub_mask, 'VIEWS'].median()
            pred_std = sub.loc[sub_mask, 'VIEWS'].std()
            
            # Если предсказания слишком широкие - сжимаем
            if pred_std > train_std * 1.5:
                # Нормализуем и перемасштабируем
                sub.loc[sub_mask, 'VIEWS'] = (
                    (sub.loc[sub_mask, 'VIEWS'] - pred_median) / pred_std * train_std + train_median
                )
    
    sub['VIEWS'] = np.maximum(0, np.round(sub['VIEWS'])).astype(int)
    sub = sub.drop('cpm_bin', axis=1)
    
    return sub

def apply_conservative_predictions(submission, train):
    """
    Метод 5: Консервативный подход - двигаем все к медиане.
    Минимизирует риск экстремальных ошибок.
    """
    sub = submission.copy()
    global_median = train['VIEWS'].median()
    
    # Сглаживание к глобальной медиане (коэффициент 0.2 = 20% медианы, 80% предсказания)
    sub['VIEWS'] = (0.8 * sub['VIEWS'] + 0.2 * global_median).round().astype(int)
    
    return sub

def run_postprocessing_fixes():
    print("="*80)
    print("🔧 POSTPROCESSING EXPERIMENTS")
    print("="*80 + "\n")
    
    # Загрузка
    print("📥 Loading data...")
    submission = load_latest_submission()
    train = load_train_stats()
    
    print(f"Submission: {len(submission)} rows")
    print(f"Train: {len(train)} rows\n")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    
    # Метод 1: Quantile Clipping
    print("\n" + "="*80)
    print("📌 Method 1: Quantile Clipping")
    print("="*80)
    sub1 = apply_quantile_clipping(submission, train, lower_q=0.005, upper_q=0.995)
    path1 = SUBMISSIONS_DIR / f"sub_clipped_{timestamp}.csv"
    sub1.to_csv(path1, index=False)
    print(f"✅ Saved: {path1}")
    print(f"   Range: [{sub1['VIEWS'].min()}, {sub1['VIEWS'].max()}], Median: {sub1['VIEWS'].median():.0f}\n")
    
    # Метод 2: Log-space rounding
    print("="*80)
    print("📌 Method 2: Log-Space Rounding")
    print("="*80)
    sub2 = apply_log_space_rounding(submission)
    path2 = SUBMISSIONS_DIR / f"sub_log_rounded_{timestamp}.csv"
    sub2.to_csv(path2, index=False)
    print(f"✅ Saved: {path2}")
    print(f"   Range: [{sub2['VIEWS'].min()}, {sub2['VIEWS'].max()}], Median: {sub2['VIEWS'].median():.0f}\n")
    
    # Метод 3: Channel Median Smoothing
    print("="*80)
    print("📌 Method 3: Channel Median Smoothing")
    print("="*80)
    sub3 = apply_channel_median_smoothing(submission, train, alpha=0.3)
    path3 = SUBMISSIONS_DIR / f"sub_smoothed_{timestamp}.csv"
    sub3.to_csv(path3, index=False)
    print(f"✅ Saved: {path3}")
    print(f"   Range: [{sub3['VIEWS'].min()}, {sub3['VIEWS'].max()}], Median: {sub3['VIEWS'].median():.0f}\n")
    
    # Метод 4: Robust Scaling
    print("="*80)
    print("📌 Method 4: Robust Scaling by CPM Bins")
    print("="*80)
    sub4 = apply_robust_scaling(submission, train)
    path4 = SUBMISSIONS_DIR / f"sub_scaled_{timestamp}.csv"
    sub4.to_csv(path4, index=False)
    print(f"✅ Saved: {path4}")
    print(f"   Range: [{sub4['VIEWS'].min()}, {sub4['VIEWS'].max()}], Median: {sub4['VIEWS'].median():.0f}\n")
    
    # Метод 5: Conservative
    print("="*80)
    print("📌 Method 5: Conservative (Move to Median)")
    print("="*80)
    sub5 = apply_conservative_predictions(submission, train)
    path5 = SUBMISSIONS_DIR / f"sub_conservative_{timestamp}.csv"
    sub5.to_csv(path5, index=False)
    print(f"✅ Saved: {path5}")
    print(f"   Range: [{sub5['VIEWS'].min()}, {sub5['VIEWS'].max()}], Median: {sub5['VIEWS'].median():.0f}\n")
    
    # Итоги
    print("="*80)
    print("📊 SUMMARY")
    print("="*80)
    print("\nCreated 5 new submissions with different postprocessing:")
    print("1. Quantile Clipping - cuts extreme predictions")
    print("2. Log-Space Rounding - rounds in log space")
    print("3. Channel Smoothing - smooths rare channels to their median")
    print("4. Robust Scaling - scales by CPM bins")
    print("5. Conservative - moves all predictions toward global median")
    print("\n💡 Submit all 5 to leaderboard and compare!")

if __name__ == "__main__":
    run_postprocessing_fixes()