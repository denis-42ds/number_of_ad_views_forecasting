# 📊 Telegram Ad Reach Predictor - Demo

## 1. Project Overview
Planning ad budgets in Telegram is hard due to the lack of transparent metrics. 
We built an ML-powered API to predict ad views **before** the money is spent.

**Core Tech:** FastAPI + CatBoost + Docker.

---

## 2. Interactive API Documentation (Swagger UI)
We provide a user-friendly interface for manual testing and integration.

![Swagger UI Overview](./assets/screenshots/swagger_ui.png)
*(Screenshot of http://localhost:8000/docs)*

---

## 3. Real-time Prediction
The model handles complex temporal patterns (seasonality, day of week) and channel specifics.

### Single Prediction
Inputting `CPM`, `Channel Name`, and `Date`:

![Single Prediction Example](./assets/screenshots/prediction_example.png)
*(Screenshot of a successful POST /predict request)*

### Cold Start Support
Even for completely new channels, the model estimates reach based on global trends and CPM:

![Cold Start Example](./assets/screenshots/cold_start.png)
*(Screenshot of predicting for a made-up channel name)*

---

## 4. Robust Validation & Error Handling
Strict Pydantic validation ensures data quality.

![Validation Error](./assets/screenshots/validation_error.png)
*(Screenshot of error when CPM is negative)*

---

## 5. System Health & Monitoring
The `/health` endpoint provides real-time status of the model and statistics loading.

![Health Check](./assets/screenshots/health_check.png)
*(Screenshot of the JSON response from /health)*

---

## 6. Batch Processing
Optimized for high-load scenarios, allowing up to 100 predictions in a single request.

![Batch Processing](./assets/screenshots/batch_request.png)
*(Screenshot of /predict/batch response)*