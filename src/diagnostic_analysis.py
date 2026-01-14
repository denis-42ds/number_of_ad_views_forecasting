# src/diagnostic_analysis.py

"""
Диагностика проблемы с Public Score.
"""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

import config

DATA_DIR = config.DATA_DIR
TRAIN_PATH = config.TRAIN_DATA_PATH
TEST_PATH = config.TEST_DATA_PATH

def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    
    train.columns = train.columns.str.strip()
    test.columns = test.columns.str.strip()
    
    train['DATE'] = pd.to_datetime(train['DATE'])
    test['DATE'] = pd.to_datetime(test['DATE'])
    
    return train, test

def analyze_channel_overlap(train, test):
    """Критически важный анализ!"""
    train_channels = set(train['CHANNEL_NAME'].unique())
    test_channels = set(test['CHANNEL_NAME'].unique())
    
    new_channels = test_channels - train_channels
    common_channels = test_channels & train_channels
    
    print("=" * 80)
    print("🔍 CHANNEL OVERLAP ANALYSIS")
    print("=" * 80)
    print(f"Train channels: {len(train_channels)}")
    print(f"Test channels:  {len(test_channels)}")
    print(f"Common:         {len(common_channels)} ({len(common_channels)/len(test_channels)*100:.1f}%)")
    print(f"NEW in test:    {len(new_channels)} ({len(new_channels)/len(test_channels)*100:.1f}%)")
    
    # Сколько строк в тесте приходится на новые каналы?
    test_rows_new = test[test['CHANNEL_NAME'].isin(new_channels)].shape[0]
    print(f"\nTest rows with NEW channels: {test_rows_new}/{len(test)} ({test_rows_new/len(test)*100:.1f}%)")
    
    if new_channels:
        print(f"\nSample of NEW channels: {list(new_channels)[:10]}")
    
    return new_channels, common_channels

def analyze_views_distribution(train, test, new_channels):
    """Анализ распределения VIEWS для разных типов каналов."""
    print("\n" + "=" * 80)
    print("📊 VIEWS DISTRIBUTION ANALYSIS")
    print("=" * 80)
    
    # Статистики по трейну
    print("\nTRAIN VIEWS statistics:")
    print(train['VIEWS'].describe())
    
    # Для общих каналов
    common_train = train[train['CHANNEL_NAME'].isin(test['CHANNEL_NAME'])]
    print("\nTRAIN VIEWS (only channels that appear in test):")
    print(common_train['VIEWS'].describe())
    
    # Статистики по новым каналам в трейне (если они там есть)
    if new_channels:
        # Найдем похожие по CPM
        test_new = test[test['CHANNEL_NAME'].isin(new_channels)]
        print("\nTEST CPM for NEW channels:")
        print(test_new['CPM'].describe())
        
        # Сравним с трейном в том же диапазоне CPM
        cpm_min, cpm_max = test_new['CPM'].min(), test_new['CPM'].max()
        train_similar_cpm = train[(train['CPM'] >= cpm_min) & (train['CPM'] <= cpm_max)]
        print(f"\nTRAIN VIEWS for similar CPM range [{cpm_min:.0f}, {cpm_max:.0f}]:")
        print(train_similar_cpm['VIEWS'].describe())
    
    # Визуализация
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].hist(train['VIEWS'], bins=50, alpha=0.7, label='Train', edgecolor='black')
    axes[0].set_xlabel('VIEWS')
    axes[0].set_ylabel('Count')
    axes[0].set_title('VIEWS Distribution (Train)')
    axes[0].set_yscale('log')
    
    axes[1].hist(np.log1p(train['VIEWS']), bins=50, alpha=0.7, label='Train', edgecolor='black')
    axes[1].set_xlabel('log1p(VIEWS)')
    axes[1].set_ylabel('Count')
    axes[1].set_title('log1p(VIEWS) Distribution (Train)')
    
    plt.tight_layout()
    plt.savefig(config.ASSETS_DIR / 'diagnostic_views_distribution.png', dpi=100)
    print("\n✅ Saved: assets/diagnostic_views_distribution.png")

def analyze_cpm_distribution(train, test):
    """Сравнение CPM в трейне и тесте."""
    print("\n" + "=" * 80)
    print("💰 CPM DISTRIBUTION ANALYSIS")
    print("=" * 80)
    
    print("\nTRAIN CPM:")
    print(train['CPM'].describe())
    
    print("\nTEST CPM:")
    print(test['CPM'].describe())
    
    # Проверка на out-of-distribution CPM
    train_cpm_range = (train['CPM'].min(), train['CPM'].max())
    test_out_of_range = test[(test['CPM'] < train_cpm_range[0]) | (test['CPM'] > train_cpm_range[1])]
    
    print(f"\nTest rows with CPM outside train range: {len(test_out_of_range)}/{len(test)} ({len(test_out_of_range)/len(test)*100:.1f}%)")
    
    # Визуализация
    fig, ax = plt.subplots(1, 1, figsize=(12, 5))
    
    ax.hist(train['CPM'], bins=50, alpha=0.6, label='Train', edgecolor='black')
    ax.hist(test['CPM'], bins=50, alpha=0.6, label='Test', edgecolor='black')
    ax.set_xlabel('CPM')
    ax.set_ylabel('Count')
    ax.set_title('CPM Distribution: Train vs Test')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(config.ASSETS_DIR / 'diagnostic_cpm_distribution.png', dpi=100)
    print("✅ Saved: assets/diagnostic_cpm_distribution.png")

def analyze_temporal_split(train, test):
    """Анализ временного разделения."""
    print("\n" + "=" * 80)
    print("📅 TEMPORAL SPLIT ANALYSIS")
    print("=" * 80)
    
    print(f"Train date range: {train['DATE'].min()} to {train['DATE'].max()}")
    print(f"Test date range:  {test['DATE'].min()} to {test['DATE'].max()}")
    
    # Есть ли GAP между трейном и тестом?
    gap_days = (test['DATE'].min() - train['DATE'].max()).days
    print(f"Gap between train and test: {gap_days} days")
    
    # Или тест ВНУТРИ трейна? (leakage?)
    if test['DATE'].min() < train['DATE'].max():
        print("⚠️  WARNING: Test dates overlap with train dates!")
        overlap = train[(train['DATE'] >= test['DATE'].min()) & (train['DATE'] <= test['DATE'].max())]
        print(f"   Overlapping train rows: {len(overlap)}/{len(train)}")

def analyze_rare_channels(train, test):
    """Анализ редких каналов."""
    print("\n" + "=" * 80)
    print("🔍 RARE CHANNELS ANALYSIS")
    print("=" * 80)
    
    # Частота каналов в трейне
    channel_counts = train['CHANNEL_NAME'].value_counts()
    
    print(f"Channels with 1 sample:   {(channel_counts == 1).sum()}")
    print(f"Channels with 2-5 samples: {((channel_counts >= 2) & (channel_counts <= 5)).sum()}")
    print(f"Channels with 6-10 samples: {((channel_counts >= 6) & (channel_counts <= 10)).sum()}")
    print(f"Channels with 10+ samples: {(channel_counts > 10).sum()}")
    
    # Какие из них попали в тест?
    rare_channels = channel_counts[channel_counts <= 5].index
    test_rare = test[test['CHANNEL_NAME'].isin(rare_channels)]
    
    print(f"\nTest rows from RARE channels (≤5 train samples): {len(test_rare)}/{len(test)} ({len(test_rare)/len(test)*100:.1f}%)")
    
    # Медианы VIEWS для редких vs частых каналов
    train['is_rare'] = train['CHANNEL_NAME'].isin(rare_channels)
    print(f"\nMedian VIEWS for RARE channels:    {train[train['is_rare']]['VIEWS'].median():.0f}")
    print(f"Median VIEWS for FREQUENT channels: {train[~train['is_rare']]['VIEWS'].median():.0f}")

def check_zero_views(train):
    """Проверка на нулевые VIEWS."""
    print("\n" + "=" * 80)
    print("🕳️  ZERO VIEWS ANALYSIS")
    print("=" * 80)
    
    zero_views = (train['VIEWS'] == 0).sum()
    near_zero = (train['VIEWS'] < 10).sum()
    
    print(f"Rows with VIEWS = 0:   {zero_views}/{len(train)} ({zero_views/len(train)*100:.2f}%)")
    print(f"Rows with VIEWS < 10:  {near_zero}/{len(train)} ({near_zero/len(train)*100:.2f}%)")
    
    if zero_views > 0:
        print("\n⚠️  CRITICAL: You have zero VIEWS! log1p won't help much here.")
        print("   Consider using pseudo-count: log1p(VIEWS + 1) or handling separately.")

def run_diagnostic_analysis():
    """Запуск всех диагностик."""
    print("\n" + "="*80)
    print("🏥 DIAGNOSTIC ANALYSIS FOR PUBLIC SCORE 0.98")
    print("="*80 + "\n")
    
    # Загрузка
    train, test = load_data()
    
    # Анализы
    new_channels, common_channels = analyze_channel_overlap(train, test)
    analyze_views_distribution(train, test, new_channels)
    analyze_cpm_distribution(train, test)
    analyze_temporal_split(train, test)
    analyze_rare_channels(train, test)
    check_zero_views(train)
    
    print("\n" + "="*80)
    print("✅ DIAGNOSTIC COMPLETE")
    print("="*80)
    
    # Рекомендации на основе анализа
    print("\n📋 RECOMMENDATIONS:")
    
    if len(new_channels) > len(test) * 0.3:
        print("   ⚠️  HIGH: >30% test channels are NEW → improve fallback predictions")
    
    if (train['VIEWS'] == 0).sum() > len(train) * 0.01:
        print("   ⚠️  CRITICAL: Many zero VIEWS → reconsider log transformation")
    
    print("   ✓  Always check: feature importance, prediction ranges, residuals")

if __name__ == "__main__":
    run_diagnostic_analysis()