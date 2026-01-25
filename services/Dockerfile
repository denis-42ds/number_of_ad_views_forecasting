# services/Dockerfile

# Multi-stage build для оптимизации размера образа

# Stage 1: Builder
FROM python:3.10-slim AS builder

WORKDIR /build

# Установка зависимостей для сборки
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Копируем requirements и устанавливаем зависимости
COPY services/requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# Stage 2: Runtime
FROM python:3.10-slim

LABEL maintainer="zaiczeff.denis@yandex.com"
LABEL description="Telegram Ad Reach Prediction API"
LABEL version="2.0.0"

WORKDIR /app

# Копируем установленные пакеты из builder stage
COPY --from=builder /install /usr/local

# Добавляем путь к локальным пакетам
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Создаем непривилегированного пользователя
RUN useradd -m -u 1000 apiuser

# Копируем необходимые файлы
COPY --chown=apiuser:apiuser services/app/ ./services/app/

# Копируем модель и статистики
COPY --chown=apiuser:apiuser models/temporal_aware_*.cbm ./models/
COPY --chown=apiuser:apiuser assets/global_stats.pkl ./assets/
COPY --chown=apiuser:apiuser assets/global_stats.json ./assets/ 

USER apiuser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

EXPOSE 8000

# Запуск
CMD ["python", "-m", "uvicorn", "services.app.ad_app:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1"]