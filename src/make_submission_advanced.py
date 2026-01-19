# make_submission_advanced.py

"""
Создаёт несколько вариантов submission с разной постобработкой.
Используй этот скрипт если базовый сабмит даёт плохой Public Score.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

from src.config import TEST_DATA_PATH, TRAIN_DATA_PATH, SUBMISSIONS_DIR, MODELS_DIR
from src.temporal_aware_pipeline import compute_global_stats, prepare_features_temporal_robust
from catboost import CatBoostRegressor

def load_latest_model():
    """Загружает последнюю модель."""
    model_files = list(MODELS_DIR.glob("temporal_aware_*.cbm"))
    if not model_files:
        raise FileNotFoundError(f"No model files in {MODELS_DIR}")
    
    latest_model = max(model_files, key=lambda p: p.stat().st_mtime)
    print(f"📦 Model: {latest_model.name}")
    
    model = CatBoostRegressor()
    model.load_model(str(latest_model))
    return model, latest_model.name

def postprocess_clipping(preds, train_views, lower_q=0.005, upper_q=0.995):
    """Метод 1: Обрезка по квантилям."""
    lower = train_views.quantile(lower_q)
    upper = train_views.quantile(upper_q)
    return np.clip(preds, lower, upper)

def postprocess_smoothing(preds, train_views, alpha=0.2):
    """Метод 2: Сглаживание к глобальной медиане."""
    global_median = train_views.median()
    return alpha * global_median + (1 - alpha) * preds

def postprocess_log_rounding(preds):
    """Метод 3: Округление в log-пространстве."""
    log_preds = np.log1p(preds)
    log_preds_rounded = np.round(log_preds, decimals=2)
    return np.expm1(log_preds_rounded)

def postprocess_channel_aware(preds, test_df, train_df):
    """Метод 4: Channel-aware сглаживание."""
    result = preds.copy()
    
    # Для редких каналов - больше сглаживания
    train_freq = train_df.groupby('CHANNEL_NAME').size()
    
    for idx, row in test_df.iterrows():
        channel = row['CHANNEL_NAME']
        freq = train_freq.get(channel, 0)
        
        if freq <= 5:  # Редкий канал
            # Берём медиану похожих каналов по CPM
            similar_cpm = train_df[
                (train_df['CPM'] >= row['CPM'] * 0.8) & 
                (train_df['CPM'] <= row['CPM'] * 1.2)
            ]
            
            if len(similar_cpm) > 0:
                similar_median = similar_cpm['VIEWS'].median()
                # Взвешенное среднее
                weight = min(freq / 5, 0.5)
                result[idx] = weight * preds[idx] + (1 - weight) * similar_median
    
    return result

def run_make_submission_advanced():
    print("="*80)
    print("🎯 ADVANCED SUBMISSION CREATION")
    print("="*80 + "\n")
    
    # Загрузка данных
    print("📥 Loading data...")
    test = pd.read_csv(TEST_DATA_PATH)
    train = pd.read_csv(TRAIN_DATA_PATH)
    
    test.columns = test.columns.str.strip()
    train.columns = train.columns.str.strip()
    
    print(f"   Train: {train.shape}")
    print(f"   Test:  {test.shape}")
    
    # Загрузка модели
    print("\n📦 Loading model...")
    model, model_name = load_latest_model()
    
    # Статистики
    print("\n🔧 Computing statistics...")
    global_stats = compute_global_stats(train)
    
    # Признаки
    print("\n🔧 Preparing features...")
    X_test, _ = prepare_features_temporal_robust(
        test,
        global_stats=global_stats,
        is_train=False
    )
    
    # Базовые предсказания
    print("\n🔮 Making base predictions...")
    preds_log = model.predict(X_test)
    preds_base = np.expm1(preds_log)
    preds_base = np.maximum(0, preds_base)
    
    print(f"   Base predictions: [{preds_base.min():.0f}, {preds_base.max():.0f}]")
    print(f"   Median: {np.median(preds_base):.0f}")
    
    # Создаём разные варианты
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    model_short = model_name.replace('temporal_aware_', '').replace('.cbm', '')
    
    variants = {}
    
    # 1. Базовый (без постобработки)
    print("\n📊 Creating variant 1: Base (no postprocessing)")
    variants['base'] = preds_base.copy()
    
    # 2. Clipping
    print("📊 Creating variant 2: Clipping")
    variants['clipped'] = postprocess_clipping(preds_base, train['VIEWS'])
    
    # 3. Smoothing
    print("📊 Creating variant 3: Smoothing")
    variants['smoothed'] = postprocess_smoothing(preds_base, train['VIEWS'], alpha=0.15)
    
    # 4. Log rounding
    print("📊 Creating variant 4: Log rounding")
    variants['log_rounded'] = postprocess_log_rounding(preds_base)
    
    # 5. Channel-aware (только если не слишком долго)
    print("📊 Creating variant 5: Channel-aware")
    try:
        variants['channel_aware'] = postprocess_channel_aware(preds_base, test, train)
    except Exception as e:
        print(f"   ⚠️  Skipped (error): {e}")
        variants['channel_aware'] = preds_base.copy()
    
    # Сохранение всех вариантов
    print("\n💾 Saving submissions...")
    saved_files = []
    
    for variant_name, preds in variants.items():
        submission = test.copy()
        submission['VIEWS'] = np.round(preds).astype(int)
        
        sub_path = SUBMISSIONS_DIR / f"sub_{variant_name}_{model_short}_{timestamp}.csv"
        submission.to_csv(sub_path, index=False)
        
        saved_files.append((variant_name, sub_path, preds))
        print(f"   ✅ {variant_name}: {sub_path.name}")
    
    # Сравнительная таблица
    print("\n" + "="*80)
    print("📊 VARIANTS COMPARISON")
    print("="*80)
    print(f"{'Variant':<20} {'Min':>10} {'Max':>10} {'Median':>10} {'Mean':>10}")
    print("-"*80)
    
    for variant_name, _, preds in saved_files:
        print(f"{variant_name:<20} {preds.min():>10.0f} {preds.max():>10.0f} "
              f"{np.median(preds):>10.0f} {np.mean(preds):>10.0f}")
    
    print("\n" + "="*80)
    print("✅ ALL SUBMISSIONS CREATED")
    print("="*80)
    print(f"\n💡 RECOMMENDATION:")
    print(f"   1. Submit 'base' first (no postprocessing)")
    print(f"   2. If Public Score is bad, try 'clipped' or 'smoothed'")
    print(f"   3. 'channel_aware' is good for datasets with many rare channels")
    print(f"\n📁 All files saved to: {SUBMISSIONS_DIR}/")
    
    return variants

if __name__ == "__main__":
    try:
        variants = run_make_submission_advanced()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)