# Telegram Ad Reach Prediction Model 🚀

[cite_start]This project was developed for the **[СХАКАТОН]** (Track 2)[cite: 1, 4]. [cite_start]It provides an ML-based solution to predict the number of views (reach) for Telegram advertisements based on historical data[cite: 6, 16].

## 📌 Project Overview
[cite_start]Planning ad budgets in Telegram often lacks precision[cite: 9]. [cite_start]Our goal is to create a tool that allows marketers to estimate potential reach (VIEWS) before launching a campaign, optimizing budget allocation and media planning[cite: 12, 13].

### Key Features
* [cite_start]**Predictive ML Model:** Regressor trained on historical Telegram ad data[cite: 18, 34].
* [cite_start]**REST API:** A high-performance web service built with FastAPI for instant predictions[cite: 37, 100].
* [cite_start]**Data Enrichment:** Capability to integrate external statistics (e.g., via TgStat API) to improve accuracy[cite: 35, 56, 81].

## 🛠 Tech Stack
* [cite_start]**Language:** Python 3.10+ [cite: 97]
* [cite_start]**ML Framework:** CatBoost (handles categorical features like `CHANNEL_NAME` natively) [cite: 86, 98]
* [cite_start]**Data Analysis:** Pandas, NumPy, Scikit-learn [cite: 86, 98]
* [cite_start]**API Framework:** FastAPI, Uvicorn [cite: 100]
* [cite_start]**Deployment:** Docker [cite: 87]

## 📊 Data Dictionary
* [cite_start]The model uses the following parameters for prediction[cite: 18, 29]:
* [cite_start]`CPM`: Cost Per Mille (price for 1000 views)[cite: 20, 30, 43].
* [cite_start]`CHANNEL_NAME`: The Telegram channel identifier[cite: 27, 33, 48].
* [cite_start]`DATE`: Placement date to account for seasonality and trends[cite: 28, 31, 57].
* [cite_start]**Target variable:** `VIEWS` (number of ad views)[cite: 21, 22].

## Project scheme

```text
number_of_ad_views_forecasting/
├── data/               # Исторические данные (CSV) [cite: 15]
├── models/             # Сохраненные обученные модели (.cbm)
├── notebooks/          # Исследовательский анализ (EDA) [cite: 34, 76]
│   └── exploration.ipynb
├── src/                # Исходный код
│   ├── __init__.py
│   ├── data_preprocessor.py # Очистка и обогащение данных [cite: 76, 81]
│   └── model_trainer.py     # Скрипт обучения
├── services/                # Код приложения
│   ├── app
│   │   └── main.py             # FastAPI сервер (API endpoint) [cite: 37, 87]
│   ├── Dockerfile          # Инструкция для контейнеризации [cite: 87]
│   └── requirements.txt    # Список зависимостей [cite: 92]
└── README.md           # Документация проекта [cite: 91]
```

## 🚀 Getting Started

### Using Docker (Recommended)
1. **Build the image:**
    ```bash
    docker build -t tg-reach-api .
    ```
2. **Run the container:**
    ```bash
    docker run -p 8000:8000 tg-reach-api
    ```

### Local Development
1. **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
2. **Start the FastAPI server:**
    ```bash
    uvicorn main:app --host 0.0.0.0 --port 8000
    ```

## 📡 API Usage
Once the server is running, you can access the interactive Swagger documentation at `http://localhost:8000/docs`.

**Example Request** (POST `/predict`):
    ```json
    {
      "cpm": 250.5,
      "channel": "@tech_news",
      "date": "2025-01-20"
    }
    ```

**Example Response:**
    ```json
    {
      "predicted_views": 12500
    }
    ```

## 🧠 Implementation Details

- **Preprocessing:** The model extracts temporal features (month, day of week) from the `DATE` field to capture weekly cycles.
- **Model:** We utilize a Gradient Boosting approach (CatBoost) which is highly effective for tabular data with categorical variables.
- **Validation:** Performance is measured by comparing real vs. predicted views on a hold-out test set.


