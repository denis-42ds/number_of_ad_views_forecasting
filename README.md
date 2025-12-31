# Telegram Ad Reach Prediction Model 🚀

This project was developed for the **[Master of Telegram Ads: Development Edition](https://hackathon.clickise.org/?utm_source=codenrock&utm_medium=banner&utm_campaign=promofree&roistat_visit=2443882)** (Track 2). It provides an ML-based solution to predict the number of views (reach) for Telegram advertisements based on historical data.

## Project Overview
Planning ad budgets in Telegram often lacks precision. Our goal is to create a tool that allows marketers to estimate potential reach (VIEWS) before launching a campaign, optimizing budget allocation and media planning.

### Key Features
* **Predictive ML Model:** Regressor trained on historical Telegram ad data.
* **REST API:** A high-performance web service built with FastAPI for instant predictions.
* **Data Enrichment:** Capability to integrate external statistics (e.g., via TgStat API) to improve accuracy.

## Tech Stack
* **Language:** Python 3.10+
* **ML Framework:** CatBoost (handles categorical features like `CHANNEL_NAME` natively)
* **Data Analysis:** Pandas, NumPy, Scikit-learn
* **API Framework:** FastAPI, Uvicorn
* **Deployment:** Docker

## Data Dictionary
* The model uses the following parameters for prediction:
* `CPM`: Cost Per Mille (price for 1000 views).
* `CHANNEL_NAME`: The Telegram channel identifier.
* `DATE`: Placement date to account for seasonality and trends.
* **Target variable:** `VIEWS` (number of ad views).

## Project scheme

```text
number_of_ad_views_forecasting/
├── assets/                        # Charts, graphs (PNG)
├── data/                          # Historical data (CSV)
├── models/                        # Saved trained models
├── notebooks/                     # Exploratory data analysis (EDA)
│   └── exploration.ipynb
├── src/                           # Source code
│   ├── __init__.py
│   ├── baseline.py                # Training the base model
│   ├── config.py                  # Configurations and variables
│   ├── features.py                # Preprocessing and feature engineering
│   ├── hyperparam_optimization.py # Selection of model hyperparameters
│   └── train_final.py             # Train on the full dataset and save the result file
├── services/                      # Application code
│   ├── app
│   │   └── ad_app.py              # FastAPI server (API endpoint)
│   ├── tests
│   │   └── test_api.py            # Automated tests to verify the API and model integration
│   ├── Dockerfile                 # Instructions for containerization
│   └── requirements.txt           # List of dependencies
├── LICENSE                        # Apache License 2.0
└── README.md                      # Project documentation
```

## Getting Started

### Using Docker (Recommended)
1. **Build the image:**
    ```bash
    docker build -t tg-predictor -f services/Dockerfile .
    ```
2. **Run the container:**
    ```bash
    docker run -p 8000:8000 tg-predictor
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

## API Usage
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
    "predicted_views": 14500,
    "model_version": "v1"
    }
    ```

## Testing
Run automated tests to verify the API and model integration:

    ```Bash
    pytest services/tests/test_api.py
    ```

## Implementation Details

- **Preprocessing:** The model extracts temporal features (month, day of week) from the `DATE` field to capture weekly cycles.
- **Model:** We utilize a Gradient Boosting approach (CatBoost) which is highly effective for tabular data with categorical variables.
- **Validation:** Performance is measured by comparing real vs. predicted views on a hold-out test set.

## License
Apache License 2.0

## Exploratory Data Analysis Details

![VIEWS Distribution](https://github.com/denis-42ds/number_of_ad_views_forecasting/blob/main/assets/VIEWS%20distribution.png)
![VIEWS VS CPM](https://github.com/denis-42ds/number_of_ad_views_forecasting/blob/main/assets/The%20relationship%20between%20CPM%20and%20VIEWS.png)
![Median VIEWS by month/day of week](https://github.com/denis-42ds/number_of_ad_views_forecasting/blob/main/assets/distribution%20of%20median%20views.png)
![VIEWS distribution in the Top20channels](https://github.com/denis-42ds/number_of_ad_views_forecasting/blob/main/assets/VIEWS%20distribution%20in%20the%20Top%2020%20channels.png)
![Correlation Phik](https://github.com/denis-42ds/number_of_ad_views_forecasting/blob/main/assets/Correlation%20Phik.png)
