# services/app/ad_app.py

"""
Telegram Ad Reach Prediction API - Version 2.0
Обновлено для работы с новой моделью (temporal-aware pipeline)
"""

import sys
import json
import logging
import pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from catboost import CatBoostRegressor
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Пути
BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = BASE_DIR / 'models'
ASSETS_DIR = BASE_DIR / 'assets'

# Добавляем src в путь
sys.path.insert(0, str(BASE_DIR))

app = FastAPI(
    title="📊 Telegram Ad Reach Predictor API",
    description="""
    REST API for predicting Telegram advertisement reach (VIEWS) based on:
    - **CPM** (Cost Per Mille)
    - **Channel name**
    - **Publication date**
    
    The model uses advanced ML techniques including:
    - CatBoost Gradient Boosting
    - Bayesian Target Encoding
    - Temporal feature engineering
    - Robust scaling for rare channels
    
    ## Accuracy
    - Cross-Validation MAE: ~736 views
    - Handles both known and unknown channels
    - Temporal-aware predictions
    """,
    version="2.0.0",
    contact={
        "name": "API Support",
        "email": "support@example.com"
    },
    license_info={
        "name": "Apache 2.0",
        "url": "https://www.apache.org/licenses/LICENSE-2.0.html"
    }
)

# Глобальные переменные
model: Optional[CatBoostRegressor] = None
global_stats: Optional[Dict] = None
model_info: Dict = {}

# ============== PYDANTIC MODELS ==============

class PredictionRequest(BaseModel):
    """Запрос на предсказание охвата рекламы."""
    
    cpm: float = Field(
        ..., 
        ge=0.01, 
        le=10000,
        description="Cost Per Mille (price for 1000 views) in currency units",
        example=250.5
    )
    
    channel: str = Field(
        ..., 
        min_length=1,
        max_length=200,
        description="Telegram channel identifier (with or without @)",
        example="@tech_news"
    )
    
    date: str = Field(
        ..., 
        description="Publication date in YYYY-MM-DD format",
        example="2025-01-20",
        pattern=r'^\d{4}-\d{2}-\d{2}$' # regex
    )

    @validator("channel")
    def normalize_channel(cls, v):
        """Нормализует название канала."""
        # Убираем @ если есть, делаем lowercase
        return v.strip().lower().replace('@', '')
    
    @validator("date")
    def validate_date_range(cls, v):
        """Проверяет что дата в разумном диапазоне."""
        try:
            date_obj = datetime.strptime(v, "%Y-%m-%d")
            
            # Проверка диапазона (не раньше 2020, не позже 2030)
            if date_obj.year < 2020 or date_obj.year > 2030:
                raise ValueError("Date must be between 2020 and 2030")
            
            return v
        except ValueError as e:
            raise ValueError(f"Invalid date: {str(e)}")

class PredictionResponse(BaseModel):
    """Ответ с предсказанием."""
    
    predicted_views: int = Field(
        ...,
        description="Predicted number of views (ad reach)",
        example=14500
    )
    
    confidence_interval: Optional[Dict[str, int]] = Field(
        None,
        description="95% confidence interval (if available)",
        example={"lower": 12000, "upper": 17000}
    )
    
    channel_info: Dict[str, Any] = Field(
        ...,
        description="Information about the channel",
        example={
            "is_known": True,
            "frequency": "frequent",
            "historical_median": 15000
        }
    )
    
    model_version: str = Field(
        ...,
        description="Model version used for prediction",
        example="temporal_aware_v2"
    )

class BatchPredictionRequest(BaseModel):
    """Запрос на batch-предсказания."""
    
    predictions: List[PredictionRequest] = Field(
        ...,
        min_items=1,
        max_items=100,
        description="List of prediction requests (max 100)"
    )

class HealthResponse(BaseModel):
    """Ответ health check."""
    
    status: str
    model_loaded: bool
    stats_loaded: bool
    model_info: Dict[str, Any]
    timestamp: str

# ============== STARTUP/SHUTDOWN ==============

@app.on_event("startup")
async def load_model_and_stats():
    """Загрузка модели и статистик при старте."""
    global model, global_stats, model_info
    
    logger.info("🚀 Starting Telegram Ad Predictor API...")

    # 1. Загрузка модели
    try:
        model_files = list(MODELS_DIR.glob("temporal_aware_*.cbm"))
        
        if not model_files:
            logger.error(f"❌ No model files found in {MODELS_DIR}")
            logger.warning("⚠️  API will start but /predict will fail")
            return
        
        # Берем последнюю по времени создания
        latest_model_path = max(model_files, key=lambda p: p.stat().st_mtime)
        
        model = CatBoostRegressor()
        model.load_model(str(latest_model_path))
        
        model_info = {
            "filename": latest_model_path.name,
            "loaded_at": datetime.now().isoformat(),
            "file_size_mb": round(latest_model_path.stat().st_size / (1024**2), 2),
            "n_features": model.feature_count_ if hasattr(model, 'feature_count_') else None
        }
        
        logger.info(f"✅ Model loaded: {latest_model_path.name}")
        
    except Exception as e:
        logger.error(f"❌ Failed to load model: {e}")
        raise

    # 2. Загрузка глобальных статистик
    try:
        stats_path = ASSETS_DIR / "global_stats.pkl"
        
        if not stats_path.exists():
            # Fallback на JSON если есть
            stats_path_json = ASSETS_DIR / "global_stats.json"
            if stats_path_json.exists():
                with open(stats_path_json, 'r') as f:
                    global_stats = json.load(f)
                logger.info("✅ Global statistics loaded from JSON")
            else:
                logger.warning(f"⚠️  Stats file not found. Using minimal fallback.")
                # Минимальный fallback
                global_stats = {
                    'global_views_mean': 1000,
                    'global_views_median': 250,
                    'global_cpm_mean': 10,
                    'channel_views_mean': {},
                    'channel_views_median': {},
                    'channel_frequency': {}
                }
        else:
            with open(stats_path, 'rb') as f:
                global_stats = pickle.load(f)
            logger.info("✅ Global statistics loaded from pickle")
        
    except Exception as e:
        logger.error(f"❌ Failed to load statistics: {e}")
        # Устанавливаем пустые статистики
        global_stats = {
            'global_views_mean': 1000,
            'global_views_median': 250
        }

    logger.info("🎉 API ready to serve predictions!")

@app.on_event("shutdown")
async def shutdown_event():
    """Очистка при остановке."""
    logger.info("👋 Shutting down API...")

# ============== HELPER FUNCTIONS ==============

def prepare_single_prediction(cpm: float, channel: str, date: str) -> pd.DataFrame:
    """
    Подготавливает признаки для одного предсказания.
    
    Это упрощенная версия prepare_features_temporal_robust,
    адаптированная для API (не требует полного трейна).
    """
    # Создаем датафрейм
    df = pd.DataFrame([{
        'CPM': cpm,
        'CHANNEL_NAME': channel,
        'DATE': date
    }])
    
    df['DATE'] = pd.to_datetime(df['DATE'])
    
    # Временные признаки
    df['year'] = df['DATE'].dt.year
    df['month'] = df['DATE'].dt.month
    df['day_of_week'] = df['DATE'].dt.dayofweek
    df['day_of_month'] = df['DATE'].dt.day
    df['quarter'] = df['DATE'].dt.quarter
    df['week_of_year'] = df['DATE'].dt.isocalendar().week.astype(int)
    
    # Циклические
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['week_sin'] = np.sin(2 * np.pi * df['week_of_year'] / 52)
    df['week_cos'] = np.cos(2 * np.pi * df['week_of_year'] / 52)
    
    # Бинарные
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    df['is_monday'] = (df['day_of_week'] == 0).astype(int)
    df['is_month_start'] = (df['day_of_month'] <= 7).astype(int)
    df['is_month_end'] = (df['day_of_month'] >= 24).astype(int)
    df['is_summer'] = df['month'].isin([6, 7, 8]).astype(int)
    df['is_winter'] = df['month'].isin([12, 1, 2]).astype(int)
    
    # CPM признаки
    df['log_cpm'] = np.log1p(df['CPM'])
    df['sqrt_cpm'] = np.sqrt(df['CPM'])
    df['cpm_squared'] = df['CPM'] ** 2
    
    # CPM vs quantiles (из global_stats)
    cpm_quantiles = global_stats.get('cpm_quantiles', [2, 3.5, 8, 50, 200])
    df['cpm_vs_p10'] = df['CPM'] - cpm_quantiles[0]
    df['cpm_vs_p25'] = df['CPM'] - cpm_quantiles[1]
    df['cpm_vs_median'] = df['CPM'] - cpm_quantiles[2]
    df['cpm_vs_p75'] = df['CPM'] - cpm_quantiles[3]
    df['cpm_vs_p90'] = df['CPM'] - cpm_quantiles[4]
    
    # CPM bin
    cpm_bins = global_stats.get('cpm_bins', [0, 2, 5, 10, 50, 1000])
    df['cpm_bin'] = pd.cut(df['CPM'], bins=cpm_bins, labels=False, include_lowest=True).fillna(10).astype(int)
    
    # Target encoding каналов
    channel_views_mean_dict = global_stats.get('channel_views_mean', {})
    channel_views_median_dict = global_stats.get('channel_views_median', {})
    channel_views_std_dict = global_stats.get('channel_views_std', {})
    channel_cpm_mean_dict = global_stats.get('channel_cpm_mean', {})
    channel_frequency_dict = global_stats.get('channel_frequency', {})
    
    global_views_mean = global_stats.get('global_views_mean', 1000)
    global_views_median = global_stats.get('global_views_median', 250)
    global_views_std = global_stats.get('global_views_std', 500)
    global_cpm_mean = global_stats.get('global_cpm_mean', 10)
    global_channel_freq = global_stats.get('global_channel_freq', 10)
    
    df['channel_views_mean'] = channel_views_mean_dict.get(channel, global_views_mean)
    df['channel_views_median'] = channel_views_median_dict.get(channel, global_views_median)
    df['channel_views_std'] = channel_views_std_dict.get(channel, global_views_std)
    df['channel_cpm_mean'] = channel_cpm_mean_dict.get(channel, global_cpm_mean)
    df['channel_frequency'] = channel_frequency_dict.get(channel, global_channel_freq)
    
    # Логарифмы
    df['log_channel_views_mean'] = np.log1p(df['channel_views_mean'])
    df['log_channel_views_median'] = np.log1p(df['channel_views_median'])
    df['log_channel_frequency'] = np.log1p(df['channel_frequency'])
    
    # CV
    df['channel_cv'] = np.where(
        df['channel_views_mean'] != 0,
        df['channel_views_std'] / df['channel_views_mean'],
        0
    )
    
    # Флаги
    df['is_rare_channel'] = (df['channel_frequency'] <= 5).astype(int)
    df['is_very_rare'] = (df['channel_frequency'] <= 2).astype(int)
    
    # Interactions
    df['cpm_vs_channel_mean'] = df['CPM'] - df['channel_cpm_mean']
    df['cpm_ratio_channel'] = np.where(
        df['channel_cpm_mean'] != 0,
        df['CPM'] / df['channel_cpm_mean'],
        1.0
    )
    df['views_per_cpm_channel'] = np.where(
        df['CPM'] != 0,
        df['channel_views_median'] / df['CPM'],
        0
    )
    df['expected_views'] = df['views_per_cpm_channel'] * df['CPM']
    
    global_views_per_cpm = global_stats.get('global_views_per_cpm', 50)
    df['global_views_estimate'] = global_views_per_cpm * df['CPM']
    
    weight_channel = np.clip(df['channel_frequency'] / 10, 0, 1)
    df['weighted_views_estimate'] = (
        weight_channel * df['expected_views'] + 
        (1 - weight_channel) * df['global_views_estimate']
    )
    
    # Временные агрегаты
    dow_views_mean = global_stats.get('dow_views_mean', {})
    dow_views_median = global_stats.get('dow_views_median', {})
    month_views_mean = global_stats.get('month_views_mean', {})
    month_views_median = global_stats.get('month_views_median', {})
    quarter_views_median = global_stats.get('quarter_views_median', {})
    dow_cpm_mean = global_stats.get('dow_cpm_mean', {})
    month_cpm_mean = global_stats.get('month_cpm_mean', {})
    
    df['dow_views_mean'] = df['day_of_week'].map(dow_views_mean).fillna(global_views_mean)
    df['dow_views_median'] = df['day_of_week'].map(dow_views_median).fillna(global_views_median)
    df['month_views_mean'] = df['month'].map(month_views_mean).fillna(global_views_mean)
    df['month_views_median'] = df['month'].map(month_views_median).fillna(global_views_median)
    df['quarter_views_median'] = df['quarter'].map(quarter_views_median).fillna(global_views_median)
    
    df['dow_cpm_mean'] = df['day_of_week'].map(dow_cpm_mean).fillna(global_cpm_mean)
    df['month_cpm_mean'] = df['month'].map(month_cpm_mean).fillna(global_cpm_mean)
    df['cpm_vs_dow'] = df['CPM'] - df['dow_cpm_mean']
    df['cpm_vs_month'] = df['CPM'] - df['month_cpm_mean']
    
    # Список финальных признаков (должен совпадать с тренировкой!)
    features = [
        'CPM', 'log_cpm', 'sqrt_cpm', 'CHANNEL_NAME',
        'cpm_vs_p10', 'cpm_vs_p25', 'cpm_vs_median', 'cpm_vs_p75', 'cpm_vs_p90',
        'cpm_bin',
        'month_sin', 'month_cos', 'day_sin', 'day_cos', 'week_sin', 'week_cos',
        'year', 'month', 'day_of_week', 'quarter',
        'is_weekend', 'is_monday', 'is_month_start', 'is_month_end', 
        'is_summer', 'is_winter',
        'channel_views_mean', 'channel_views_median', 'channel_views_std',
        'log_channel_views_mean', 'log_channel_views_median',
        'channel_cpm_mean', 'log_channel_frequency', 'channel_cv',
        'is_rare_channel', 'is_very_rare',
        'cpm_vs_channel_mean', 'cpm_ratio_channel', 'views_per_cpm_channel',
        'expected_views', 'global_views_estimate', 'weighted_views_estimate',
        'dow_views_mean', 'dow_views_median', 'month_views_mean', 
        'month_views_median', 'quarter_views_median',
        'dow_cpm_mean', 'month_cpm_mean', 'cpm_vs_dow', 'cpm_vs_month'
    ]
    
    return df[features]

def get_channel_info(channel: str) -> Dict:
    """Возвращает информацию о канале."""
    is_known = channel in global_stats.get('channel_views_mean', {})
    frequency = global_stats.get('channel_frequency', {}).get(channel, 0)
    
    if frequency == 0:
        freq_label = "unknown"
    elif frequency <= 2:
        freq_label = "very_rare"
    elif frequency <= 5:
        freq_label = "rare"
    elif frequency <= 20:
        freq_label = "moderate"
    else:
        freq_label = "frequent"
    
    return {
        "is_known": is_known,
        "frequency": freq_label,
        "sample_count": int(frequency),
        "historical_median": int(global_stats.get('channel_views_median', {}).get(channel, 0))
    }

# ============== ENDPOINTS ==============

@app.get("/", tags=["General"])
async def root():
    """Корневой endpoint с информацией об API."""
    return {
        "service": "Telegram Ad Reach Predictor",
        "version": "2.0.0",
        "status": "operational",
        "docs_url": "/docs",
        "health_check_url": "/health"
    }

@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """
    Проверка состояния сервиса.
    
    Возвращает информацию о загруженности модели и статистик.
    """
    return HealthResponse(
        status="healthy" if model is not None else "degraded",
        model_loaded=model is not None,
        stats_loaded=global_stats is not None,
        model_info=model_info,
        timestamp=datetime.now().isoformat()
    )

@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict_single(request: PredictionRequest):
    """
    Предсказание охвата для одной рекламы.
    
    ## Параметры:
    - **cpm**: Цена за 1000 показов (CPM)
    - **channel**: Название Telegram канала
    - **date**: Дата публикации рекламы (YYYY-MM-DD)
    
    ## Возвращает:
    - Предсказанное количество просмотров
    - Информацию о канале
    - Версию модели
    
    ## Пример:
    ```json
    {
      "cpm": 250.5,
      "channel": "@tech_news",
      "date": "2025-01-20"
    }
    ```
    """
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Please check server logs."
        )
    
    try:
        # Подготовка признаков
        X = prepare_single_prediction(request.cpm, request.channel, request.date)
        
        # Предсказание
        pred_log = model.predict(X)[0]
        pred_views = int(max(0, round(np.expm1(pred_log))))
        
        # Информация о канале
        channel_info = get_channel_info(request.channel)
        
        return PredictionResponse(
            predicted_views=pred_views,
            channel_info=channel_info,
            model_version=model_info.get('filename', 'unknown')
        )
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )

@app.post("/predict/batch", tags=["Predictions"])
async def predict_batch(request: BatchPredictionRequest):
    """
    Batch-предсказания для нескольких реклам сразу.
    
    Максимум 100 запросов за раз.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    results = []
    
    for idx, pred_request in enumerate(request.predictions):
        try:
            X = prepare_single_prediction(
                pred_request.cpm,
                pred_request.channel,
                pred_request.date
            )
            
            pred_log = model.predict(X)[0]
            pred_views = int(max(0, round(np.expm1(pred_log))))
            
            results.append({
                "index": idx,
                "predicted_views": pred_views,
                "channel": pred_request.channel
            })
            
        except Exception as e:
            results.append({
                "index": idx,
                "error": str(e),
                "channel": pred_request.channel
            })
    
    return {"predictions": results, "total": len(results)}

@app.get("/stats/summary", tags=["Statistics"])
async def get_stats_summary():
    """
    Общая статистика модели и данных.
    """
    if global_stats is None:
        raise HTTPException(status_code=503, detail="Statistics not loaded")
    
    return {
        "global_statistics": {
            "mean_views": round(global_stats.get('global_views_mean', 0)),
            "median_views": round(global_stats.get('global_views_median', 0)),
            "mean_cpm": round(global_stats.get('global_cpm_mean', 0), 2)
        },
        "channels": {
            "total_known": len(global_stats.get('channel_views_mean', {})),
            "with_frequent_data": sum(
                1 for freq in global_stats.get('channel_frequency', {}).values() 
                if freq > 10
            )
        },
        "model": model_info
    }

# ============== ERROR HANDLERS ==============

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Глобальный обработчик ошибок."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "type": type(exc).__name__
        }
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "ad_app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )