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
# RUN pip install --no-cache-dir --user -r requirements.txt
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# Stage 2: Runtime
FROM python:3.10-slim

LABEL maintainer="zaiczeff.denis@yandex.com"
LABEL description="Telegram Ad Reach Prediction API"
LABEL version="2.0.0"

WORKDIR /app

# Копируем установленные пакеты из builder stage
# COPY --from=builder /root/.local /root/.local
COPY --from=builder /install /usr/local

# Добавляем путь к локальным пакетам
# ENV PATH=/root/.local/bin:$PATH
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Создаем непривилегированного пользователя ПЕРЕД копированием файлов
RUN useradd -m -u 1000 apiuser

# Копируем только необходимые файлы
COPY --chown=apiuser:apiuser services/app/ ./services/app/

# Копируем только необходимые файлы и директории
# COPY services/app/ ./services/app/

# Копируем ТОЛЬКО последнюю модель (не всю директорию models)
# Это нужно делать при сборке образа - скопировать вручную нужную модель
# Например: docker build --build-arg MODEL_FILE=temporal_aware_20260114_1249.cbm
# ARG MODEL_FILE
# COPY models/${MODEL_FILE:-temporal_aware_*.cbm} ./models/

# Копируем ТОЛЬКО файл со статистиками (не всю директорию assets)
# COPY assets/global_stats.pkl ./assets/
# Опционально JSON как fallback
# COPY assets/global_stats.json ./assets/ 

# Создаем непривилегированного пользователя для безопасности
# RUN useradd -m -u 1000 apiuser && \
#     chown -R apiuser:apiuser /app
# Копируем модель и статистики
COPY --chown=apiuser:apiuser models/temporal_aware_*.cbm ./models/
COPY --chown=apiuser:apiuser assets/global_stats.pkl ./assets/
COPY --chown=apiuser:apiuser assets/global_stats.json ./assets/ 

USER apiuser

# Health check
# HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
#     CMD python -c "import requests; requests.get('http://localhost:8000/health')" || exit 1
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

EXPOSE 8000

# Запуск с правильными параметрами для production
# CMD ["uvicorn", "services.app.ad_app:app", \
#      "--host", "0.0.0.0", \
#      "--port", "8000", \
#      "--workers", "1", \
#      "--log-level", "info"]
CMD ["python", "-m", "uvicorn", "services.app.ad_app:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1"]