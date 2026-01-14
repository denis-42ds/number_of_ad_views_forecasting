# Telegram Ad Reach Prediction Model 🚀

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109.0-green.svg)](https://fastapi.tiangolo.com/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2.2-orange.svg)](https://catboost.ai/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

This project provides an ML-based solution to predict the number of views (reach) for Telegram advertisements based on historical data. Developed for the **[Master of Telegram Ads: Development Edition](https://hackathon.clickise.org/?utm_source=codenrock&utm_medium=banner&utm_campaign=promofree&roistat_visit=2443882)** (Track 2).

## 📊 Project Overview

Planning ad budgets in Telegram often lacks precision. Our goal is to create a tool that allows marketers to estimate potential reach (VIEWS) before launching a campaign, optimizing budget allocation and media planning.

### ✨ Key Features

* **Predictive ML Model:** CatBoost regressor optimized for temporal data
* **Cross-Validation MAE:** ~736 views
* **REST API:** High-performance FastAPI service with comprehensive documentation
* **Temporal-Aware:** Handles data from different time periods
* **Cold Start Support:** Robust predictions for unknown channels
* **Bayesian Target Encoding:** Prevents overfitting on rare channels

## 🛠️ Tech Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| **Language** | Python | 3.10+ |
| **ML Framework** | CatBoost | 1.2.2 |
| **Data Analysis** | Pandas, NumPy, Scikit-learn | Latest |
| **API Framework** | FastAPI | 0.109.0 |
| **ASGI Server** | Uvicorn | 0.27.0 |
| **Containerization** | Docker | 20.10+ |

## 📁 Project Structure

```text
number_of_ad_views_forecasting/
├── assets/                        # Visualizations and statistics
│   ├── global_stats.pkl           # Pre-computed statistics for API
│   └── global_stats.json          # Fallback JSON statistics
├── data/                          # Historical data (CSV)
│   ├── doc-1766653704.csv         # Training data
│   └── doc-1767096780.csv         # Test data
├── models/                        # Trained models
│   └── temporal_aware_*.cbm       # Latest CatBoost model
├── notebooks/                     # Exploratory data analysis
│   └── exploration.ipynb
├── src/                           # Source code
│   ├── config.py                  # Configuration
│   ├── temporal_aware_pipeline.py # Main training pipeline
│   ├── features_robust.py         # Feature engineering
│   └── save_global_stats.py       # Export statistics for API
├── services/                      # Application code
│   ├── app/
│   │   └── ad_app.py              # FastAPI application
│   ├── tests/
│   │   └── test_api_v2.py         # API tests
│   ├── Dockerfile                 # Container configuration
│   └── requirements.txt           # Python dependencies
├── submissions/                   # Competition submissions
├── LICENSE                        # Apache License 2.0
├── DEPLOY.md                      # Complete guide for deploying the Telegram Ad Predictor API
└── README.md                      # This file
```

## 🚀 Getting Started

### Prerequisites

**System Requirements:**

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **CPU** | 2 cores | 4+ cores |
| **RAM** | 4 GB | 8 GB |
| **Storage** | 1 GB free | 2 GB free (SSD preferred) |
| **GPU** | Not required | Not required |
| **OS** | Linux/macOS/Windows | Linux (Ubuntu 20.04+) |

**Software Requirements:**
- Python 3.10 or higher
- pip 21.0+
- Docker 20.10+ (optional, for containerized deployment)
- Git

### Installation

#### Option 1: Local Development

```bash
# Clone the repository
git clone https://github.com/denis-42ds/number_of_ad_views_forecasting.git
cd number_of_ad_views_forecasting

# Create virtual environment
python3.10 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r services/requirements.txt

# Install development dependencies (optional)
pip install pytest pytest-cov black flake8
```

#### Option 2: Docker (Recommended for Production)

```bash
# Build the image
docker build -t telegram-ad-predictor -f services/Dockerfile .

# Run the container
docker run -d -p 8000:8000 --name ad-api telegram-ad-predictor

# Check logs
docker logs -f ad-api
```

### Training the Model

```bash
# 1. Train the model
python src/temporal_aware_pipeline.py

# 2. Save statistics for API
python src/save_global_stats.py

# Model will be saved to: models/temporal_aware_YYYYMMDD_HHMM.cbm
# Statistics will be saved to: assets/global_stats.pkl
```

**Training Performance:**
- Training time: ~40-50 minutes (5-fold CV)
- Final model training: ~10 minutes
- Memory usage: ~3-4 GB peak

### Running the API

#### Local Development

```bash
# Start the API server
uvicorn services.app.ad_app:app --host 0.0.0.0 --port 8000 --reload

# API will be available at: http://localhost:8000
# Interactive docs: http://localhost:8000/docs
# Alternative docs: http://localhost:8000/redoc
```

#### Production Deployment

```bash
# Using Docker
docker run -d \
  -p 8000:8000 \
  --name telegram-ad-api \
  --restart unless-stopped \
  telegram-ad-predictor

# Using systemd (Linux)
# Create /etc/systemd/system/telegram-ad-api.service
```

## 📖 API Usage

### Interactive Documentation

Once the server is running, access:
- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc

### Example Requests

#### Single Prediction

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "cpm": 250.5,
    "channel": "@tech_news",
    "date": "2025-01-20"
  }'
```

**Response:**
```json
{
  "predicted_views": 14500,
  "channel_info": {
    "is_known": true,
    "frequency": "frequent",
    "sample_count": 127,
    "historical_median": 15200
  },
  "model_version": "temporal_aware_20260114_1249.cbm"
}
```

#### Batch Predictions

```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "predictions": [
      {"cpm": 100, "channel": "channel1", "date": "2025-02-01"},
      {"cpm": 200, "channel": "channel2", "date": "2025-02-02"}
    ]
  }'
```

#### Health Check

```bash
curl "http://localhost:8000/health"
```

### Python Client Example

```python
import requests

# Configuration
API_URL = "http://localhost:8000"

# Single prediction
response = requests.post(
    f"{API_URL}/predict",
    json={
        "cpm": 250.5,
        "channel": "@tech_news",
        "date": "2025-01-20"
    }
)

result = response.json()
print(f"Predicted views: {result['predicted_views']}")
print(f"Channel frequency: {result['channel_info']['frequency']}")
```

## 🧪 Testing

```bash
# Run all tests
pytest services/tests/test_api.py -v

# Run with coverage
pytest services/tests/test_api.py --cov=services.app --cov-report=html

# Run specific test
pytest services/tests/test_api.py::test_predict_known_channel -v
```

**Test Coverage:**
- ✅ Health checks
- ✅ Single predictions (known/unknown channels)
- ✅ Batch predictions
- ✅ Input validation
- ✅ Error handling
- ✅ Cold start scenarios

## 📊 Model Performance

### Cross-Validation Results (5-Fold)

| Metric | Value | Description |
|--------|-------|-------------|
| **MAE** | 736.05 ± 23.94 | Mean Absolute Error |
| **RMSE** | 6889.74 ± 1860.00 | Root Mean Squared Error |
| **CV Method** | K-Fold (shuffled) | Temporal-aware splitting |

### Feature Importance (Top 10)

1. `expected_views` (7.20) - Expected views based on channel history
2. `CHANNEL_NAME` (6.81) - Channel identifier
3. `channel_views_median` (6.11) - Historical median views
4. `log_channel_views_median` (5.65) - Log-transformed median
5. `month` (4.91) - Month of publication
6. `cpm_bin` (4.90) - CPM category
7. `channel_cv` (4.86) - Channel stability coefficient
8. `channel_views_std` (3.97) - Views standard deviation
9. `week_cos` (3.75) - Weekly cyclical pattern
10. `cpm_ratio_channel` (3.66) - CPM vs channel average

### Data Characteristics

- **Training samples:** 142,609
- **Test samples:** 318,722
- **Unique channels (train):** 35,957
- **Temporal overlap:** Test contains data from 2023-2025 (train: 2024-2025)
- **Rare channels in test:** 16.7% (≤5 training observations)

## 🔧 Implementation Details

### Preprocessing Pipeline

1. **Temporal Features:**
   - Cyclical encoding (month, day of week, week of year)
   - Binary indicators (weekend, month start/end, seasons)
   - Year, quarter features

2. **CPM Features:**
   - Log and square root transformations
   - Quantile-based normalization
   - 20 bins for categorical encoding

3. **Target Encoding:**
   - Bayesian smoothing (alpha=15)
   - K-Fold encoding to prevent leakage
   - Separate handling for rare channels (<5 observations)

4. **Interaction Features:**
   - CPM vs channel average
   - Expected views estimation
   - Weighted predictions for rare channels

### Model Architecture

- **Algorithm:** CatBoost Gradient Boosting
- **Iterations:** ~3000
- **Learning rate:** 0.02
- **Tree depth:** 7
- **L2 regularization:** 5.0
- **Loss function:** MAE
- **Categorical features:** Channel name, CPM bins, temporal categories

## 🐳 Docker Deployment

### Building the Image

```bash
# Standard build
docker build -t telegram-ad-predictor -f services/Dockerfile .

# Build with specific model
docker build \
  --build-arg MODEL_FILE=temporal_aware_20260114_1249.cbm \
  -t telegram-ad-predictor:v2 \
  -f services/Dockerfile .
```

### Running in Production

```bash
# Run with resource limits
docker run -d \
  -p 8000:8000 \
  --name telegram-ad-api \
  --memory=2g \
  --cpus=2 \
  --restart unless-stopped \
  telegram-ad-predictor

# With custom configuration
docker run -d \
  -p 8000:8000 \
  -e WORKERS=4 \
  -e LOG_LEVEL=info \
  --name telegram-ad-api \
  telegram-ad-predictor
```

### Docker Compose (Optional)

```yaml
version: '3.8'

services:
  api:
    image: telegram-ad-predictor:latest
    ports:
      - "8000:8000"
    environment:
      - WORKERS=2
      - LOG_LEVEL=info
    deploy:
      resources:
        limits:
          cpus: '2'
          memory: 2G
        reservations:
          cpus: '1'
          memory: 1G
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 40s
```

## 🔍 Troubleshooting

### Common Issues

**1. Model file not found**
```bash
# Check if model exists
ls models/temporal_aware_*.cbm

# If missing, train the model first
python src/temporal_aware_pipeline.py
```

**2. Statistics not loaded**
```bash
# Generate statistics
python src/save_global_stats.py

# Verify files exist
ls assets/global_stats.*
```

**3. High memory usage**
```bash
# Reduce batch size in predictions
# Use single-worker mode
uvicorn services.app.ad_app:app --workers 1
```

**4. Slow predictions**
- Use Docker with proper resource allocation
- Consider caching frequently requested channels
- Enable connection pooling if using as a library

## 📝 License

Apache License 2.0

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## 📧 Contact

For questions or support, please open an issue on GitHub or contact the maintainers.

## 🙏 Acknowledgments

- Competition organizers: [Master of Telegram Ads](https://hackathon.clickise.org/)
- [CatBoost](https://catboost.ai/) team for the excellent ML framework
- [FastAPI](https://fastapi.tiangolo.com/) team for the modern API framework