# src/baseline.py

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from config import RANDOM_STATE, TEST_SIZE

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
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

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
        "R2": r2_score(y_test, predictions),
        "RMSE": root_mean_squared_error(y_test, predictions)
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

def generate_submission(model, test_data_path, output_path='../submissions/submission.csv'):
    # 1. Загрузка теста
    test_df = pd.read_csv(test_data_path)
    test_df.columns = test_df.columns.str.strip()
    
    print(f"Processing {len(test_df)} rows...")

    # 2. Генерация предсказаний
    # Мы используем векторизированный подход для скорости
    test_df['DATE'] = pd.to_datetime(test_df['DATE'])
    
    # Подготавливаем признаки так же, как в обучении
    X_test = pd.DataFrame({
        'CPM': test_df['CPM'],
        'CHANNEL_NAME': test_df['CHANNEL_NAME'],
        'year': test_df['DATE'].dt.year,
        'month': test_df['DATE'].dt.month,
        'day_of_week': test_df['DATE'].dt.dayofweek
    })

    # Делаем предсказание сразу для всего массива
    preds = model.predict(X_test)
    
    # Округляем, убираем отрицательные значения и приводим к int
    test_df['VIEWS'] = [int(max(0, p)) for p in preds]

    # 3. Сохранение результата
    # Обычно платформы требуют либо весь файл, либо только AD_ID и VIEWS. 
    # Согласно вашему скриншоту, сохраним результат в колонку VIEWS.
    test_df.to_csv(output_path, index=False)
    print(f"Submission saved to {str(output_path).split('/')[-1]}")
