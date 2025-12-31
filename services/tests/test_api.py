# services/tests/test_api.py

import pytest
from fastapi.testclient import TestClient
import sys
import os
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))

from services.app.ad_app import app, load_artifacts

# Фикстура для клиента
@pytest.fixture
def client():
    # Перед тестами принудительно вызываем загрузку, если она не произошла
    # (FastAPI делает это при старте сервера, но TestClient может пропустить этот шаг)
    load_artifacts()
    with TestClient(app) as c:
        yield c

def test_health_check(client):
    """Проверка эндпоинта здоровья."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    # Предупреждение, если модель не найдена (тесты могут идти в CI/CD без папки models)
    if not data["model_loaded"]:
        pytest.skip("Model file not found, skipping prediction tests")

def test_predict_existing_channel(client):
    """Проверка предсказания для существующего (или похожего) канала."""
    payload = {
        "cpm": 150.0,
        "channel": "top_news_feed", # Предполагаем, что такой канал может быть
        "date": "2025-11-01"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert "predicted_views" in response.json()
    assert response.json()["predicted_views"] >= 0

def test_predict_new_unknown_channel(client):
    """Проверка обработки абсолютно нового канала (Cold Start)."""
    payload = {
        "cpm": 500.0,
        "channel": "completely_random_string_xyz_123",
        "date": "2025-12-31"
    }
    response = client.post("/predict", json=payload)
    
    assert response.status_code == 200
    prediction = response.json()["predicted_views"]
    # Модель должна вернуть какое-то число (на основе глобальной медианы), не ошибку
    assert isinstance(prediction, int)
    assert prediction >= 0

def test_invalid_date_validation(client):
    """Проверка валидации формата даты."""
    payload = {
        "cpm": 100.0,
        "channel": "test",
        "date": "01-11-2025" # Неверный формат (нужно YYYY-MM-DD)
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422 # Ошибка валидации Pydantic

def test_negative_cpm_validation(client):
    """Проверка валидации отрицательного CPM."""
    payload = {
        "cpm": -50.0,
        "channel": "test",
        "date": "2025-11-01"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422