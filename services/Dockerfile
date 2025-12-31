FROM python:3.10-slim

WORKDIR /app

# Копируем зависимости и устанавливаем их
COPY services/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем необходимые модули и данные, соблюдая структуру
COPY src/ ./src/
COPY models/ ./models/
COPY assets/ ./assets/
COPY services/app/ ./services/app/

# Добавляем корень в PYTHONPATH, чтобы Python видел модуль src
ENV PYTHONPATH="/"

EXPOSE 8000

CMD ["uvicorn", "services.app.ad_app:app", "--host", "0.0.0.0", "--port", "8000"]