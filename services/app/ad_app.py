# services/app/ad_app.py

import sys
import os
import json
import logging
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, validator
from catboost import CatBoostRegressor
from pathlib import Path
from datetime import datetime

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Добавляем корень проекта в системный путь
BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))

try:
    from src.features import prepare_features
    from src.config import MODELS_DIR, ASSETS_DIR
except ImportError as e:
    logger.error(f"Failed to import modules from src: {e}")
    sys.exit(1)

app = FastAPI(
    title="Telegram Ad Reach Predictor API",
    description="Service for predicting ad views based on channel metrics and date.",
    version="1.0.0"
)

# Глобальные переменные для модели и статистики
model = None
channel_stats = {}

@app.on_event("startup")
def load_artifacts():
    """Загрузка модели и статистик при старте приложения."""
    global model, channel_stats
    
    # 1. Загрузка модели
    try:
        model_files = list(MODELS_DIR.glob("*.cbm"))
        if not model_files:
            logger.critical(f"No .cbm model files found in {MODELS_DIR}")
            return # Приложение запустится, но predict будет падать
            
        # Берем последнюю созданную модель
        latest_model = max(model_files, key=os.path.getctime)
        model = CatBoostRegressor().load_model(str(latest_model))
        logger.info(f"✅ Model loaded: {latest_model.name}")
    except Exception as e:
        logger.critical(f"❌ Error loading model: {e}")

    # 2. Загрузка статистик
    try:
        stats_path = ASSETS_DIR / "channel_stats.json"
        if stats_path.exists():
            with open(stats_path, "r") as f:
                channel_stats = json.load(f)
            logger.info("✅ Channel statistics loaded.")
        else:
            logger.warning(f"⚠️ Statistics file not found at {stats_path}. Cold start predictions may be inaccurate.")
            # Инициализируем пустыми словарями, чтобы код не падал
            channel_stats = {
                "channel_views_median": {},
                "channel_cpm_avg": {},
                "global_views_median": 0,
                "global_cpm_mean": 0
            }
    except Exception as e:
        logger.error(f"❌ Error loading statistics: {e}")

class PredictionRequest(BaseModel):
    cpm: float = Field(..., ge=0, description="Cost Per Mille (CPM)")
    channel: str = Field(..., min_length=1, description="Telegram channel name")
    date: str = Field(..., description="Date in YYYY-MM-DD format", example="2025-10-15")

    @validator("date")
    def validate_date(cls, v):
        try:
            datetime.strptime(v, "%Y-%m-%d")
            return v
        except ValueError:
            raise ValueError("Incorrect date format, should be YYYY-MM-DD")

class PredictionResponse(BaseModel):
    predicted_views: int
    model_version: str = "v1"

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "stats_loaded": bool(channel_stats.get("channel_views_median"))
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not ready yet.")
    
    try:
        # Формируем DataFrame
        df_input = pd.DataFrame([{
            'CPM': request.cpm,
            'CHANNEL_NAME': request.channel,
            'DATE': request.date
        }])
        
        # Инъекция сохраненных статистик вручную (так как prepare_features ожидает train_df)
        # Это позволяет избежать загрузки тяжелого CSV в память API
        
        # 1. Применяем медиану по каналу или глобальную
        median_val = channel_stats['channel_views_median'].get(request.channel)
        if median_val is None:
             median_val = channel_stats.get('global_views_median', 0)
        df_input['channel_views_median'] = median_val
        
        # 2. Применяем средний CPM
        avg_cpm = channel_stats['channel_cpm_avg'].get(request.channel)
        if avg_cpm is None:
            avg_cpm = channel_stats.get('global_cpm_mean', 0)
        df_input['channel_cpm_avg'] = avg_cpm
        
        # 3. Досчитываем разницу
        df_input['cpm_diff_channel'] = df_input['CPM'] - df_input['channel_cpm_avg']

        # 4. Запускаем prepare_features только для временных признаков
        # Передаем train_df=None, так как target encoding мы уже сделали выше
        X_processed, _ = prepare_features(df_input, is_train=False, train_df=None)
        
        # Предсказание
        log_pred = model.predict(X_processed)[0]
        final_pred = np.expm1(log_pred)
        
        return PredictionResponse(predicted_views=int(max(0, round(final_pred))))
    
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Internal prediction error: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)