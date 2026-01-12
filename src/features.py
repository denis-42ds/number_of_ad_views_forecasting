# src/features.py

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

try:
    from src.config import START_POINT, RANDOM_STATE, CV_FOLDS
except ImportError:
    from config import START_POINT, RANDOM_STATE, CV_FOLDS

def prepare_features(df: pd.DataFrame, train_df: pd.DataFrame = None, is_train: bool = True) -> pd.DataFrame:
    """
    Единый пайплайн генерации признаков.
    
    Args:
        df: Текущий датасет (train или test).
        train_df: Обучающий датасет для расчета статистик (нужен для test).
        is_train: Флаг режима (обучение или предсказание).
    """
    df = df.copy()
    df.columns = df.columns.str.strip()
    df['DATE'] = pd.to_datetime(df['DATE'])

    if train_df is not None:
        train_df = train_df.copy()
        train_df.columns = train_df.columns.str.strip()

    # --- 1. Временные признаки ---
    df['month'] = df['DATE'].dt.month
    df['day_of_week'] = df['DATE'].dt.dayofweek
    
    # Циклические признаки
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    df['is_peak_day'] = df['day_of_week'].isin([0, 5]).astype(int)
    
    # Использование константы из конфига
    start_dt = pd.to_datetime(START_POINT)
    df['days_passed'] = (df['DATE'] - start_dt).dt.days
    
    # --- 2. Статистики каналов (Target Encoding) ---
    ref_df = df if is_train else train_df

    if ref_df is not None:
        # Медиана VIEWS по каналам
        channel_medians = ref_df.groupby('CHANNEL_NAME')['VIEWS'].median().to_dict()
        # Средний CPM по каналам
        channel_cpm_avgs = ref_df.groupby('CHANNEL_NAME')['CPM'].mean().to_dict()

        # Заполнение: если канала нет в словаре, берем общую медиану/среднее по референсу
        global_views_median = ref_df['VIEWS'].median()
        global_cpm_mean = ref_df['CPM'].mean()
        df['channel_views_median'] = df['CHANNEL_NAME'].map(channel_medians).fillna(global_views_median)
        df['channel_cpm_avg'] = df['CHANNEL_NAME'].map(channel_cpm_avgs).fillna(global_cpm_mean)
        df['cpm_diff_channel'] = df['CPM'] - df['channel_cpm_avg']
    else:
        # Если данных нет (инференс в API), ничего не считаем.
        # Мы предполагаем, что API уже заполнил эти колонки из JSON.
        # Для безопасности просто проверим, что колонки существуют.
        cols_needed = ['channel_views_median', 'channel_cpm_avg', 'cpm_diff_channel']
        for col in cols_needed:
            if col not in df.columns:
                df[col] = 0.0
    
    # --- 3. Список признаков ---
    features = [
        'CPM', 'CHANNEL_NAME', 'month_sin', 'month_cos', 'day_sin', 'day_cos',
        'is_peak_day', 'days_passed', 'channel_views_median', 'channel_cpm_avg',
        'cpm_diff_channel'
    ]
    
    if 'VIEWS' in df.columns:
        return df[features], df['VIEWS']
    return df[features], None

def prepare_features_upd(df: pd.DataFrame, train_df: pd.DataFrame = None, is_train: bool = True) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()
    df['DATE'] = pd.to_datetime(df['DATE'])
    
    # Временные признаки
    df['month'] = df['DATE'].dt.month
    df['day_of_week'] = df['DATE'].dt.dayofweek
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    start_dt = pd.to_datetime(START_POINT)
    df['days_passed'] = (df['DATE'] - start_dt).dt.days

    # Возраст канала (на основе данных в сете)
    ref_for_age = train_df if train_df is not None else df
    first_seen = ref_for_age.groupby('CHANNEL_NAME')['DATE'].min().to_dict()
    
    # Считаем, сколько дней прошло с первого появления канала до текущего поста
    df['channel_first_date'] = df['CHANNEL_NAME'].map(first_seen).fillna(df['DATE'])
    df['channel_age_days'] = (df['DATE'] - pd.to_datetime(df['channel_first_date'])).dt.days
    # Чтобы не было отрицательных значений для новых каналов в тесте:
    df['channel_age_days'] = df['channel_age_days'].clip(lower=0)

    # K-Fold Target Encoding (Target Smoothing)
    target_col = 'VIEWS'
    cat_col = 'CHANNEL_NAME'
    
    if is_train:
        # Для трейна используем K-Fold, чтобы избежать оверфиттинга
        df['channel_views_median'] = np.nan
        kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        
        global_median = df[target_col].median()
        
        for train_idx, val_idx in kf.split(df):
            # Считаем медианы на 4 фолдах
            fold_train = df.iloc[train_idx]
            mapping = fold_train.groupby(cat_col)[target_col].median()
            # Применяем на 5-й фолд
            df.loc[df.index[val_idx], 'channel_views_median'] = df.loc[df.index[val_idx], cat_col].map(mapping)
        
        # Заполняем пропуски (новые каналы внутри фолдов) глобальной медианой
        df['channel_views_median'] = df['channel_views_median'].fillna(global_median)
    else:
        # Для теста используем чистую статистику из всего трейна
        if train_df is not None:
            train_df.columns = train_df.columns.str.strip()
            mapping = train_df.groupby(cat_col)[target_col].median()
            global_median = train_df[target_col].median()
            df['channel_views_median'] = df[cat_col].map(mapping).fillna(global_median)
        else:
            df['channel_views_median'] = 0.0

    # Список финальных признаков
    features = [
        'CPM', 'CHANNEL_NAME', 'month_sin', 'month_cos', 'day_sin', 'day_cos',
        'days_passed', 'channel_age_days', 'channel_views_median'
    ]
    
    target = df[target_col] if target_col in df.columns else None
    return df[features], target

def calculate_channel_aggregates(df: pd.DataFrame, train_df: pd.DataFrame = None, is_train: bool = True):
    """Считает расширенные статистики по каналам."""
    ref_df = df if is_train else train_df
    
    # Считаем базовые статистики
    stats = ref_df.groupby('CHANNEL_NAME').agg({
        'VIEWS': ['mean', 'std', 'min', 'max', 'median', 'count'],
        'CPM': ['mean', 'std']
    })
    
    # Плоские названия колонок
    stats.columns = [f'ch_{col[0]}_{col[1]}' for col in stats.columns]
    
    # Коэффициент вариации (стабильность охватов)
    stats['ch_views_cv'] = stats['ch_VIEWS_std'] / (stats['ch_VIEWS_mean'] + 1e-8)
    
    # Глобальные медианы для заполнения новых каналов
    global_stats = {col: ref_df['VIEWS'].median() if 'VIEWS' in col else ref_df['CPM'].mean() 
                    for col in stats.columns}
    
    return stats, global_stats

def prepare_features_imp(df: pd.DataFrame, train_df: pd.DataFrame = None, is_train: bool = True) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()
    df['DATE'] = pd.to_datetime(df['DATE'])
    
    # --- 1. Временные признаки ---
    df['month'] = df['DATE'].dt.month
    df['day_of_week'] = df['DATE'].dt.dayofweek
    df['quarter'] = df['DATE'].dt.quarter
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # Циклические признаки
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    start_dt = pd.to_datetime(START_POINT)
    df['days_passed'] = (df['DATE'] - start_dt).dt.days
    df['date_trend'] = (df['DATE'] - start_dt).dt.days / 365.0

    # --- 2. Агрегаты каналов ---
    stats_df, global_stats = calculate_channel_aggregates(df, train_df, is_train)
    
    # Джойним статистики
    df = df.merge(stats_df, on='CHANNEL_NAME', how='left')
    
    # Заполняем пропуски для новых каналов
    for col, val in global_stats.items():
        df[col] = df[col].fillna(val)

    # --- 3. Interaction Features (Взаимодействия) ---
    # CPM относительно среднего по каналу
    df['cpm_ratio_to_channel'] = df['CPM'] / (df['ch_CPM_mean'] + 1e-5)
    df['cpm_diff_channel'] = df['CPM'] - df['ch_CPM_mean']
    
    # Эффективность (прокси на "качество" канала)
    df['views_per_cpm_estimate'] = df['ch_VIEWS_median'] / (df['CPM'] + 1)
    
    # --- 4. Rolling Features (упрощенная версия для соревнования) ---
    # В реальном времени сложно, поэтому берем медиану канала как базовый "уровень"
    df['rolling_views_proxy'] = df['ch_VIEWS_median'] 

    # --- 5. Список признаков для обучения ---
    # Удаляем CHANNEL_NAME из списка, если используем его только для группировок, 
    # но CatBoost умеет с ним работать, так что оставим.
    features = [
        'CPM', 'CHANNEL_NAME', 'month_sin', 'month_cos', 'day_sin', 'day_cos',
        'is_weekend', 'days_passed', 'date_trend', 'quarter',
        'ch_VIEWS_median', 'ch_VIEWS_count', 'ch_views_cv',
        'cpm_ratio_to_channel', 'cpm_diff_channel', 'views_per_cpm_estimate'
    ]
    
    target = df['VIEWS'] if 'VIEWS' in df.columns else None
    return df[features], target