# src/features.py

import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer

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

    # --- 1. Временные признаки (учет сезонности из EDA) ---
    df['month'] = df['DATE'].dt.month
    df['day_of_week'] = df['DATE'].dt.dayofweek
    
    # Циклическое кодирование (sin/cos)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # Индикаторы пиковых дней (Пн, Сб - из EDA)
    df['is_peak_day'] = df['day_of_week'].isin([0, 5]).astype(int)
    
    # Тренд для 2025 года (дни от точки отсчета)
    start_point = pd.Timestamp('2024-01-01')
    df['days_passed'] = (df['DATE'] - start_point).dt.days
    
    # --- 2. Статистики каналов (Target Encoding) ---
    # Чтобы избежать утечки, в тесте используем только данные из трейна
    ref_df = df if is_train else train_df
    
    # Медиана VIEWS по каналам (устойчива к выбросам)
    channel_medians = ref_df.groupby('CHANNEL_NAME')['VIEWS'].median().to_dict()
    # Средний CPM по каналам (связь 0.81 в Phik)
    channel_cpm_avgs = ref_df.groupby('CHANNEL_NAME')['CPM'].mean().to_dict()
    
    df['channel_views_median'] = df['CHANNEL_NAME'].map(channel_medians).fillna(ref_df['VIEWS'].median())
    df['channel_cpm_avg'] = df['CHANNEL_NAME'].map(channel_cpm_avgs).fillna(ref_df['CPM'].mean())
    
    # Отклонение текущего CPM от среднего по каналу
    df['cpm_diff_channel'] = df['CPM'] - df['channel_cpm_avg']
    
    # --- 3. Финальный список колонок ---
    features = [
        'CPM', 'CHANNEL_NAME', 'month_sin', 'month_cos', 'day_sin', 'day_cos',
        'is_peak_day', 'days_passed', 'channel_views_median', 'channel_cpm_avg',
        'cpm_diff_channel'
    ]
    
    # Возвращаем только нужные признаки (и таргет, если он есть)
    if 'VIEWS' in df.columns:
        return df[features], df['VIEWS']
    return df[features], None
