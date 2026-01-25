# Telegram Ad Reach Prediction Model 🚀

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109.0-green.svg)](https://fastapi.tiangolo.com/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2.2-orange.svg)](https://catboost.ai/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

This project provides an ML-based solution to predict the number of views (reach) for Telegram advertisements based on historical data. Developed for the **[Master of Telegram Ads: Development Edition](https://hackathon.clickise.org/?utm_source=codenrock&utm_medium=banner&utm_campaign=promofree&roistat_visit=2443882)** (Track 2).

> 🏆 **Competition Repository:** [TelegramAds_forecaster_69](https://github.com/hackathonsrus/TelegramAds_forecaster_69)

## 📊 Project Overview

Planning ad budgets in Telegram often lacks precision. Our goal is to create a tool that allows marketers to estimate potential reach (VIEWS) before launching a campaign, optimizing budget allocation and media planning.

### ✨ Key Features

* **Predictive ML Model:** CatBoost regressor optimized for temporal data
* **Cross-Validation MAE:** ~736 views
* **REST API:** High-performance FastAPI service with comprehensive documentation
* **Temporal-Aware:** Handles data from different time periods
* **Cold Start Support:** Robust predictions for unknown channels
* **Bayesian Target Encoding:** Prevents overfitting on rare channels

## 📦 Pre-trained Model & Resources

Due to file size limitations, the trained model and demo video are hosted externally:

- 📥 **Trained Model** (~700 MB): [Download from Google Drive](https://drive.google.com/file/d/1bQYBqKGkiC1Eg5DDGT3TNhn6_aVgIa9M/view?usp=sharing)
- 🎥 **Demo Screencast**: [Watch on Drive](https://drive.google.com/file/d/1Zj28jyMdX_RO8f147WuFxq8vixKhV_Ba/view?usp=sharing)

See [Quick Start Guide](quickstart.md) for automated download instructions.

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
│   ├── global_stats.json          # Fallback JSON statistics
│   └── *.png                      # EDA visualizations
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
│   │   └── test_api.py            # API tests
│   ├── Dockerfile                 # Container configuration
│   └── requirements.txt           # Python dependencies
├── submissions/                   # Competition submissions
├── LICENSE                        # Apache License 2.0
├── DEPLOY.md                      # Deployment guide
├── quickstart.md                  # Quick start instructions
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
git clone https://github.com/hackathonsrus/TelegramAds_forecaster_69.git
cd TelegramAds_forecaster_69

# Create virtual environment
python3.10 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r services/requirements.txt
```

#### Option 2: Docker (Recommended for Production)

```bash
# Build the image and run the container
make up
# OR:
docker build -t telegram-ad-predictor -f services/Dockerfile .

docker run -d -p 8000:8000 --name ad-api telegram-ad-predictor
```

See [Quick Start Guide](quickstart.md) for detailed setup instructions.

## 📊 Exploratory Data Analysis

### VIEWS Distribution

![VIEWS Distribution](assets/VIEWS%20distribution.png)

The distribution of advertisement views shows a **strong right skew** with most ads receiving fewer than 10,000 views. After log transformation (right), the distribution becomes approximately normal, which justifies our use of `log1p` transformation for model training.

### CPM vs VIEWS Relationship

![CPM vs VIEWS](assets/The%20relationship%20between%20CPM%20and%20VIEWS.png)

Surprisingly, **CPM shows almost no linear correlation** with VIEWS (Spearman correlation ≈ 0.04). This suggests that ad pricing is not directly tied to reach, but rather to channel characteristics and audience quality.

### Temporal Patterns

![Median VIEWS by Time](assets/distribution%20of%20median%20views.png)

**Seasonal patterns** are evident:
- **Peak months:** July-August (summer vacation period)
- **Low months:** January-February, May-June
- **Day of week:** Mondays and Saturdays show slightly higher engagement

### Channel Analysis

![Top 20 Channels](assets/VIEWS%20distribution%20in%20the%20Top%2020%20channels.png)

The **Top 20 channels** show significant variance in reach, with outliers reaching up to 100K+ views. This heterogeneity motivated our Bayesian target encoding approach to handle channels of different sizes robustly.

### Feature Correlations

![Correlation Matrix](assets/Correlation%20Phik.png)

**Phik correlation** analysis reveals:
- Strong correlation (0.86) between `CHANNEL_NAME` and `month` - indicating seasonal posting patterns
- High correlation (0.81) between `CHANNEL_NAME` and `CPM` - channels have consistent pricing
- Very weak correlation between `VIEWS` and other features - prediction is challenging!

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

#### Python Client Example

```python
import requests

API_URL = "http://localhost:8000"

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
```

## 🧪 Testing

```bash
# Run all tests
pytest services/tests/test_api.py -v

# Run with coverage
pytest services/tests/test_api.py --cov=services.app --cov-report=html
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

See [DEPLOY.md](DEPLOY.md) for complete deployment instructions.

### Quick Start

```bash
# Build
docker build -t telegram-ad-predictor -f services/Dockerfile .

# Run
docker run -d -p 8000:8000 --name telegram-ad-api telegram-ad-predictor
```

## 🔍 Troubleshooting

### Common Issues

**1. Model file not found**
```bash
# Download model from Google Drive (see link above)
# Extract to models/ directory
unzip models.zip -d ./
```

**2. Statistics not loaded**
```bash
# Generate statistics
python src/save_global_stats.py
```

**3. High memory usage**
```bash
# Use single-worker mode
uvicorn services.app.ad_app:app --workers 1
```

## 📝 License

Apache License 2.0

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## 📧 Contact

For questions or support, please open an issue on GitHub.

## 🙏 Acknowledgments

- Competition organizers: [Master of Telegram Ads](https://hackathon.clickise.org/)
- Competition repository: [TelegramAds_forecaster_69](https://github.com/hackathonsrus/TelegramAds_forecaster_69)
- [CatBoost](https://catboost.ai/) team for the excellent ML framework
- [FastAPI](https://fastapi.tiangolo.com/) team for the modern API framework
