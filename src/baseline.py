# src/baseline.py

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

def train_baseline(data_path='dataset.csv'):
    # 1. Загрузка данных [cite: 15, 18]
    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()

    # 2. Предобработка дат [cite: 28, 57]
    df['DATE'] = pd.to_datetime(df['DATE'])
    df['year'] = df['DATE'].dt.year
    df['month'] = df['DATE'].dt.month
    df['day_of_week'] = df['DATE'].dt.dayofweek

    # 3. Отбор признаков (Features) и целевой переменной (Target) [cite: 29, 30, 31, 33]
    features = ['CPM', 'CHANNEL_NAME', 'year', 'month', 'day_of_week']
    target = 'VIEWS'

    X = df[features]
    y = df[target]

    cat_features = ['CHANNEL_NAME']

    # 4. Разделение на выборки
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Инициализация и обучение модели 
    model = CatBoostRegressor(
        iterations=1000,
        learning_rate=0.1,
        depth=6,
        cat_features=cat_features,
        verbose=100,
        loss_function='RMSE'
    )

    model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=50)

    # 6. Оценка качества 
    predictions = model.predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "R2": r2_score(y_test, predictions)
    }
    
    return model, metrics

def predict_reach(model, cpm, channel, date_str):
    """Функция для API-прогноза [cite: 37, 88]"""
    date = pd.to_datetime(date_str)
    input_data = pd.DataFrame([{
        'CPM': cpm,
        'CHANNEL_NAME': channel,
        'year': date.year,
        'month': date.month,
        'day_of_week': date.dayofweek
    }])
    prediction = model.predict(input_data)
    return int(max(0, prediction[0]))