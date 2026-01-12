# src/hyperparam_optimization.py

import optuna
import joblib
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error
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

def run_optuna_search_imp(X_train, y_train_log, X_val, y_val_log, n_trials=50):
    def objective(trial):
        params = {
            "iterations": trial.suggest_int("iterations", 1500, 3000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "depth": trial.suggest_int("depth", 6, 11),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.1, 20.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 1e-3, 10.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "border_count": trial.suggest_int("border_count", 128, 255),
            # Важно для стабильности на выбросах:
            "bootstrap_type": trial.suggest_categorical("bootstrap_type", ["Bayesian", "MVS"]),
            "loss_function": "MAE", # Обучаемся минимизировать MAE напрямую
            "eval_metric": "MAE",
            "random_state": RANDOM_STATE,
            "verbose": False,
            "allow_writing_files": False
        }
        
        if params["bootstrap_type"] == "MVS":
            params["subsample"] = trial.suggest_float("subsample", 0.5, 1.0)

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
    
    joblib.dump(study.best_params, MODELS_DIR / "best_params.pkl")
    return study