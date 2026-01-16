.PHONY: build up down restart logs test clean help

# Переменные
APP_NAME = tg-ad-predictor
CONTAINER_NAME = tg_predictor_container

help: ## Показать список доступных команд
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

build: ## Собрать Docker образ
	docker compose build

up: ## Запустить приложение в фоновом режиме
	docker compose up -d --build
	@echo "🚀 Service is running at http://localhost:8000"
	@echo "📄 Docs available at http://localhost:8000/docs"

down: ## Остановить и удалить контейнеры
	docker compose down

restart: down up ## Перезапустить приложение

logs: ## Показать логи контейнера
	docker compose logs -f

test: ## Запустить тесты внутри контейнера
	@echo "🧪 Running tests inside the container..."
	docker compose run --rm predictor-api pytest -p no:cacheprovider services/tests/test_api.py -v

clean: ## Очистить неиспользуемые docker образы и контейнеры
	docker system prune -f

bash: ## Зайти в консоль контейнера (для отладки)
	docker exec -it $(CONTAINER_NAME) /bin/bash
