# 🚀 Quick Start Guide

## Prerequisites
- Docker & Docker Compose
- Make (optional, but recommended)

## ⚡️ One-Minute Start

1. **Clone the repository:**
   ```bash
   git clone <your-repo-link>
   cd number_of_ad_views_forecasting
   ```

2. **Run the service:**
   ```bash
   make up
   # OR: docker-compose up -d --build
   ```
   The API will be available at [http://localhost:8000](http://localhost:8000).

3. **Check Documentation:** Open [http://localhost:8000/docs](http://localhost:8000/docs) to see the interactive Swagger UI.

4. **Run Tests:**
   ```bash
   make test
   ```

## 🎯 Example Request
You can test the prediction immediately via curl:
   ```bash
   curl -X 'POST' \
     'http://localhost:8000/predict' \
     -H 'Content-Type: application/json' \
     -d '{
     "cpm": 150.0,
     "channel": "@tech_news",
     "date": "2025-06-15"
   }'
   ```
Expected output:
   ```JSON
   {
     "predicted_views": 12450,
     "confidence_interval": null,
     "channel_info": {
       "is_known": true,
       "frequency": "frequent",
       "historical_median": 12000
     },
     "model_version": "temporal_aware_20260114.cbm"
   }
   ```