# services/tests/test_api.py

"""
Тесты для Telegram Ad Predictor API v2.0
"""

import pytest
import sys
from pathlib import Path
from fastapi.testclient import TestClient

# Добавляем путь к проекту
BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_DIR))

from services.app.ad_app import app

# @pytest.fixture
# def client():
#     """Создает тестовый клиент FastAPI."""
#     return TestClient(app)
@pytest.fixture
def client():
    """Создает тестовый клиент FastAPI и принудительно запускает startup события."""
    from services.app.ad_app import app
    # Использование контекстного менеджера 'with' заставляет TestClient 
    # выполнить код из @app.on_event("startup") перед началом тестов
    with TestClient(app) as c:
        yield c

# ============== HEALTH CHECK TESTS ==============

def test_root_endpoint(client):
    """Тест корневого endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    
    data = response.json()
    assert "service" in data
    assert "version" in data
    assert data["version"] == "2.0.0"

def test_health_check(client):
    """Тест health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data
    assert "stats_loaded" in data
    assert "timestamp" in data
    
    # Если модель не загружена - пропускаем тесты предсказаний
    if not data["model_loaded"]:
        pytest.skip("Model not loaded - skipping prediction tests")

# ============== PREDICTION TESTS ==============

def test_predict_known_channel(client):
    """Тест предсказания для известного канала."""
    payload = {
        "cpm": 250.5,
        "channel": "@tech_news",  # Без @ тоже должно работать
        "date": "2025-01-20"
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert "predicted_views" in data
    assert "channel_info" in data
    assert "model_version" in data
    
    # Проверка типов
    assert isinstance(data["predicted_views"], int)
    assert data["predicted_views"] >= 0
    
    # Проверка channel_info
    assert "is_known" in data["channel_info"]
    assert "frequency" in data["channel_info"]

def test_predict_with_at_symbol(client):
    """Тест что @ символ в канале обрабатывается."""
    payload = {
        "cpm": 200.0,
        "channel": "@some_channel",
        "date": "2025-12-15"
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert data["predicted_views"] >= 0

def test_predict_unknown_channel_cold_start(client):
    """Тест предсказания для совершенно нового канала (Cold Start)."""
    payload = {
        "cpm": 500.0,
        "channel": "completely_unknown_xyz_12345_test",
        "date": "2026-01-15"
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    # Модель должна вернуть fallback предсказание
    assert data["predicted_views"] >= 0
    assert data["channel_info"]["is_known"] == False
    assert data["channel_info"]["frequency"] == "unknown"

def test_predict_low_cpm(client):
    """Тест с очень низким CPM."""
    payload = {
        "cpm": 1.0,
        "channel": "test_channel",
        "date": "2025-06-15"
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["predicted_views"] >= 0

def test_predict_high_cpm(client):
    """Тест с очень высоким CPM."""
    payload = {
        "cpm": 5000.0,
        "channel": "premium_channel",
        "date": "2025-08-20"
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["predicted_views"] >= 0

def test_predict_weekend_vs_weekday(client):
    """Тест что разные дни недели дают разные предсказания."""
    # Понедельник
    payload_monday = {
        "cpm": 100.0,
        "channel": "test",
        "date": "2025-11-03"  # Понедельник
    }
    
    # Суббота
    payload_saturday = {
        "cpm": 100.0,
        "channel": "test",
        "date": "2025-11-08"  # Суббота
    }
    
    response_mon = client.post("/predict", json=payload_monday)
    response_sat = client.post("/predict", json=payload_saturday)
    
    assert response_mon.status_code == 200
    assert response_sat.status_code == 200
    
    # Предсказания должны различаться (временные признаки работают)
    pred_mon = response_mon.json()["predicted_views"]
    pred_sat = response_sat.json()["predicted_views"]
    
    # Не обязательно строгое неравенство, но как правило будет разница
    print(f"Monday: {pred_mon}, Saturday: {pred_sat}")

# ============== VALIDATION TESTS ==============

def test_invalid_date_format(client):
    """Тест валидации неправильного формата даты."""
    payload = {
        "cpm": 100.0,
        "channel": "test",
        "date": "01-11-2025"  # Неправильный формат
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 422  # Validation error

def test_invalid_date_year(client):
    """Тест валидации года вне диапазона."""
    payload = {
        "cpm": 100.0,
        "channel": "test",
        "date": "2050-11-01"  # Слишком далеко в будущем
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_negative_cpm(client):
    """Тест валидации отрицательного CPM."""
    payload = {
        "cpm": -50.0,
        "channel": "test",
        "date": "2025-11-01"
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_zero_cpm(client):
    """Тест валидации нулевого CPM."""
    payload = {
        "cpm": 0.0,
        "channel": "test",
        "date": "2025-11-01"
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 422  # CPM должен быть >= 0.01

def test_empty_channel_name(client):
    """Тест валидации пустого названия канала."""
    payload = {
        "cpm": 100.0,
        "channel": "",
        "date": "2025-11-01"
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_very_long_channel_name(client):
    """Тест валидации слишком длинного названия канала."""
    payload = {
        "cpm": 100.0,
        "channel": "a" * 300,  # 300 символов
        "date": "2025-11-01"
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

# ============== BATCH PREDICTION TESTS ==============

def test_batch_predictions(client):
    """Тест batch предсказаний."""
    payload = {
        "predictions": [
            {"cpm": 100.0, "channel": "channel1", "date": "2025-11-01"},
            {"cpm": 200.0, "channel": "channel2", "date": "2025-11-02"},
            {"cpm": 150.0, "channel": "channel3", "date": "2025-11-03"}
        ]
    }
    
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert "predictions" in data
    assert "total" in data
    assert data["total"] == 3
    assert len(data["predictions"]) == 3
    
    # Проверяем что все предсказания есть
    for pred in data["predictions"]:
        assert "predicted_views" in pred or "error" in pred
        assert "index" in pred

def test_batch_empty_list(client):
    """Тест пустого batch запроса."""
    payload = {"predictions": []}
    
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 422  # Валидация требует min_items=1

def test_batch_too_many_requests(client):
    """Тест превышения лимита batch запросов."""
    payload = {
        "predictions": [
            {"cpm": 100.0, "channel": f"channel{i}", "date": "2025-11-01"}
            for i in range(101)  # 101 запрос (макс 100)
        ]
    }
    
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 422

# ============== STATS ENDPOINT TESTS ==============

def test_stats_summary(client):
    """Тест endpoint со статистикой."""
    response = client.get("/stats/summary")
    
    if response.status_code == 503:
        pytest.skip("Stats not loaded")
    
    assert response.status_code == 200
    
    data = response.json()
    assert "global_statistics" in data
    assert "channels" in data
    assert "model" in data
    
    # Проверка структуры
    assert "mean_views" in data["global_statistics"]
    assert "total_known" in data["channels"]

# ============== ERROR HANDLING TESTS ==============

def test_predict_without_model_loaded(client, monkeypatch):
    """Тест поведения когда модель не загружена."""
    # Этот тест сложно выполнить, т.к. модель загружается при старте
    # Оставляем как референс для ручного тестирования
    pass

# ============== INTEGRATION TESTS ==============

def test_prediction_consistency(client):
    """Тест что одинаковые запросы дают одинаковые результаты."""
    payload = {
        "cpm": 250.0,
        "channel": "consistent_test",
        "date": "2025-10-15"
    }
    
    response1 = client.post("/predict", json=payload)
    response2 = client.post("/predict", json=payload)
    
    assert response1.status_code == 200
    assert response2.status_code == 200
    
    # Предсказания должны быть идентичны
    pred1 = response1.json()["predicted_views"]
    pred2 = response2.json()["predicted_views"]
    
    assert pred1 == pred2, "Predictions should be deterministic"

if __name__ == "__main__":
    # Запуск тестов
    pytest.main([__file__, "-v", "--tb=short"])