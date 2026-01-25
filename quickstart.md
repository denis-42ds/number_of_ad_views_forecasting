# 🚀 Quick Start Guide

## Prerequisites
- Docker & Docker Compose
- Python 3.10+ (for local development)
- Make (optional, but recommended)
- `gdown` for downloading from Google Drive (installed automatically)

## ⚡️ One-Minute Start

### 1. Clone the Repository

```bash
git clone https://github.com/hackathonsrus/TelegramAds_forecaster_69.git
cd TelegramAds_forecaster_69
```

### 2. Download Pre-trained Model

The trained model (~700 MB) is hosted on Google Drive. Download and extract it:

#### Option A: Automated Download (Linux/macOS)

```bash
# Install gdown if not already installed
pip install gdown

# Download model
gdown https://drive.google.com/uc?id=1bQYBqKGkiC1Eg5DDGT3TNhn6_aVgIa9M -O models.zip

# Extract to project root
unzip models.zip
```

#### Option B: Manual Download

1. Go to [Google Drive Link](https://drive.google.com/file/d/1bQYBqKGkiC1Eg5DDGT3TNhn6_aVgIa9M/view?usp=sharing)
2. Download `models.zip`
3. Extract to project root:
   ```bash
   unzip models.zip
   ```

After extraction, you should have:
```
number_of_ad_views_forecasting/
├── models/
│   ├── temporal_aware_*.cbm
│   └── ...
└── assets/
    ├── global_stats.pkl
    └── global_stats.json
```

### 3. Run the Service

#### Using Docker (Recommended)

```bash
# Build and run
make up
# OR:
# docker build -t telegram-ad-predictor -f services/Dockerfile .
# docker run -d -p 8000:8000 --name ad-api telegram-ad-predictor

# Check logs
make logs
# OR:
# docker logs -f ad-api
```

#### Using Local Python

```bash
# Create virtual environment
python3.10 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r services/requirements.txt

# Start API
uvicorn services.app.ad_app:app --host 0.0.0.0 --port 8000
```

The API will be available at [http://localhost:8000](http://localhost:8000).

### 4. Check Documentation

Open [http://localhost:8000/docs](http://localhost:8000/docs) to see the interactive Swagger UI.

## 🎯 Example Request

Test the prediction immediately via curl:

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
```json
{
  "predicted_views": 12450,
  "confidence_interval": null,
  "channel_info": {
    "is_known": true,
    "frequency": "frequent",
    "sample_count": 127,
    "historical_median": 12000
  },
  "model_version": "temporal_aware_20260114.cbm"
}
```

## 🧪 Run Tests

```bash
make test

# Or using pytest
pytest services/tests/test_api.py -v

# Or with coverage
pytest services/tests/test_api.py --cov=services.app
```

## 📊 Making Predictions

### Python Example

```python
import requests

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
print(f"Channel info: {result['channel_info']}")
```

### Batch Predictions

```python
response = requests.post(
    f"{API_URL}/predict/batch",
    json={
        "predictions": [
            {"cpm": 100, "channel": "channel1", "date": "2025-02-01"},
            {"cpm": 200, "channel": "channel2", "date": "2025-02-02"},
            {"cpm": 150, "channel": "channel3", "date": "2025-02-03"}
        ]
    }
)

results = response.json()
print(f"Total predictions: {results['total']}")
```

## 🔧 Training Your Own Model (Optional)

If you want to retrain the model:

```bash
# 1. Train model (takes ~40-50 minutes)
python src/temporal_aware_pipeline.py

# 2. Export statistics for API
python src/save_global_stats.py

# 3. Restart API to use new model
docker restart ad-api
```

## 📚 Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Check [DEPLOY.md](DEPLOY.md) for production deployment
- Explore the [competition repository](https://github.com/hackathonsrus/TelegramAds_forecaster_69.git)

## ❓ Troubleshooting

### Model not found error

```bash
# Check if model exists
ls models/

# If empty, re-download using instructions in step 2
```

### Port 8000 already in use

```bash
# Use different port
docker run -d -p 8080:8000 --name ad-api telegram-ad-predictor

# Or stop conflicting service
sudo lsof -ti:8000 | xargs kill
```

### Permission denied (Docker)

```bash
# Add user to docker group
sudo usermod -aG docker $USER
newgrp docker
```

## 🎥 Video Tutorial

Watch our screencast for a complete walkthrough: [Link to screencast](https://drive.google.com/file/d/1Zj28jyMdX_RO8f147WuFxq8vixKhV_Ba/view?usp=sharing)

---

**Need help?** Open an issue on [GitHub](https://github.com/hackathonsrus/TelegramAds_forecaster_69/issues)