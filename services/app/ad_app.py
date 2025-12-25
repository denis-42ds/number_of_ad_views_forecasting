# services/app/ad_app.py

from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import jobname
from catboost import CatBoostRegressor
import uvicorn

# 1. Определение схемы входных данных (согласно ТЗ)
class PredictionRequest(BaseModel):
    cpm: float
    channel: str
    date: str  # Формат "YYYY-MM-DD"

# 2. Определение схемы выходных данных
class PredictionResponse(BaseModel):
    predicted_views: int

app = FastAPI(title="Telegram Ad Reach Predictor API")

# Загрузка предобученной модели (замените на ваш путь к файлу)
# model = CatBoostRegressor().load_model("model.cbm")

@app.get("/")
def read_root():
    return {"message": "Welcome to the Telegram Reach Prediction API. Use /docs for Swagger UI."}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """
    Эндпоинт для прогнозирования количества просмотров объявления. [cite: 37, 87]
    """
    # Преобразование даты для модели [cite: 28, 57]
    dt = pd.to_datetime(request.date)

    # Формирование признаков точно так же, как при обучении [cite: 78, 80]
    input_data = pd.DataFrame([{
        'CPM': request.cpm,
        'CHANNEL_NAME': request.channel,
        'year': dt.year,
        'month': dt.month,
        'day_of_week': dt.dayofweek
    }])

    # Получение прогноза от модели [cite: 29, 34]
    # prediction = model.predict(input_data)[0]
    # Заглушка для примера, пока модель не загружена:
    prediction = 1500

    return PredictionResponse(predicted_views=int(max(0, prediction)))

if __name__ == "__main__":
    # Запуск сервера [cite: 91]
    uvicorn.run(app, host="0.0.0.0", port=8000)
