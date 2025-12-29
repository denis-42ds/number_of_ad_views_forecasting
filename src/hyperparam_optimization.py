# src/hyperparam_optimization.py

import optuna
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error
import joblib
from config import RANDOM_STATE, MODELS_DIR

def run_optuna_search(X_train, y_train_log, X_val, y_val_log, n_trials=30):
    def objective(trial):
        params = {
            "iterations": 2000,
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "depth": trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-2, 10.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 1e-2, 10.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "loss_function": "RMSE",
            "eval_metric": "MAE",
            "random_state": RANDOM_STATE,
            "verbose": False
        }

        model = CatBoostRegressor(**params)
        model.fit(
            X_train, y_train_log,
            eval_set=(X_val, y_val_log),
            early_stopping_rounds=100,
            cat_features=['CHANNEL_NAME']
        )

        preds = model.predict(X_val)
        return mean_absolute_error(y_val_log, preds)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    
    # Сохраняем лучшие параметры
    joblib.dump(study.best_params, MODELS_DIR / "best_params.pkl")
    return study