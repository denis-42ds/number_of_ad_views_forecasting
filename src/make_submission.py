# src/make_submission.py

"""
Создаёт submission файл используя уже обученную модель.
Быстрый способ сделать предсказания для нового теста.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

# Добавляем src в путь
BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))
sys.path.append(str(Path(__file__).parent / 'src'))

from config import TEST_DATA_PATH, SUBMISSIONS_DIR, MODELS_DIR
from temporal_aware_pipeline import compute_global_stats, prepare_features_temporal_robust
from catboost import CatBoostRegressor

def load_latest_model():
    """Загружает последнюю обученную модель."""
    model_files = list(MODELS_DIR.glob("temporal_aware_*.cbm"))
    
    if not model_files:
        raise FileNotFoundError(f"No model files found in {MODELS_DIR}")
    
    # Берём последнюю по времени создания
    latest_model = max(model_files, key=lambda p: p.stat().st_mtime)
    
    print(f"📦 Loading model: {latest_model.name}")
    model = CatBoostRegressor()
    model.load_model(str(latest_model))
    
    return model, latest_model.name

def run_make_submission():
    print("="*80)
    print("🎯 CREATING NEW SUBMISSION")
    print("="*80 + "\n")
    
    # 1. Загрузка данных
    print("📥 Loading data...")
    
    # Проверяем что TEST_DATA_PATH указывает на новый файл
    print(f"   Test file: {TEST_DATA_PATH}")
    
    if not TEST_DATA_PATH.exists():
        raise FileNotFoundError(f"Test file not found: {TEST_DATA_PATH}")
    
    test = pd.read_csv(TEST_DATA_PATH)
    test.columns = test.columns.str.strip()
    
    print(f"   Test shape: {test.shape}")
    print(f"   Columns: {list(test.columns)}")
    
    # 2. Загрузка модели
    print("\n📦 Loading model...")
    model, model_name = load_latest_model()
    print(f"   ✅ Model loaded: {model_name}")
    
    # 3. Загрузка train для статистик
    print("\n📊 Loading train data for statistics...")
    from config import TRAIN_DATA_PATH
    
    if not TRAIN_DATA_PATH.exists():
        raise FileNotFoundError(f"Train file not found: {TRAIN_DATA_PATH}")
    
    train = pd.read_csv(TRAIN_DATA_PATH)
    train.columns = train.columns.str.strip()
    print(f"   Train shape: {train.shape}")
    
    # 4. Вычисление статистик
    print("\n🔧 Computing global statistics from train...")
    global_stats = compute_global_stats(train)
    print(f"   Channels in train: {len(global_stats['channel_views_mean'])}")
    
    # 5. Подготовка признаков для теста
    print("\n🔧 Preparing test features...")
    X_test, _ = prepare_features_temporal_robust(
        test,
        global_stats=global_stats,
        is_train=False
    )
    print(f"   Features: {X_test.shape[1]}")
    
    # 6. Предсказания
    print("\n🔮 Making predictions...")
    preds_log = model.predict(X_test)
    preds = np.expm1(preds_log)
    preds = np.maximum(0, preds)  # Обрезаем отрицательные
    
    print(f"   Predictions range: [{preds.min():.0f}, {preds.max():.0f}]")
    print(f"   Predictions median: {np.median(preds):.0f}")
    print(f"   Predictions mean: {np.mean(preds):.0f}")
    
    # 7. Создание submission
    print("\n💾 Creating submission file...")
    submission = test.copy()
    submission['VIEWS'] = np.round(preds).astype(int)
    
    # Сохранение
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    model_short_name = model_name.replace('temporal_aware_', '').replace('.cbm', '')
    sub_path = SUBMISSIONS_DIR / f"sub_new_test_{model_short_name}_{timestamp}.csv"
    
    submission.to_csv(sub_path, index=False)
    
    print(f"   ✅ Saved: {sub_path.name}")
    
    # 8. Показываем preview
    print("\n📊 Submission preview:")
    print(submission.head(10))
    
    print("\n" + "="*80)
    print("✅ SUBMISSION CREATED SUCCESSFULLY")
    print("="*80)
    print(f"\n📁 File: {sub_path}")
    print(f"📈 Total predictions: {len(submission)}")
    print(f"🎯 Ready to submit!")
    
    return submission

if __name__ == "__main__":
    try:
        submission = run_make_submission()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)