# src/save_global_stats.py

"""
Сохраняет глобальные статистики для API.
Запуск после обучения модели.
"""

import sys
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from config import TRAIN_DATA_PATH, ASSETS_DIR
from temporal_aware_pipeline import compute_global_stats

def run_save_global_stats():
    print("="*80)
    print("💾 SAVING GLOBAL STATISTICS FOR API")
    print("="*80 + "\n")
    
    # Загрузка трейна
    print("📥 Loading train data...")
    train = pd.read_csv(TRAIN_DATA_PATH)
    train.columns = train.columns.str.strip()
    print(f"   Train shape: {train.shape}")
    
    # Вычисление статистик
    print("\n📊 Computing global statistics...")
    global_stats = compute_global_stats(train)
    
    print(f"   Channels: {len(global_stats['channel_views_mean'])}")
    print(f"   Global mean VIEWS: {global_stats['global_views_mean']:.0f}")
    print(f"   Global median VIEWS: {global_stats['global_views_median']:.0f}")
    
    # Сохранение в pickle (бинарный формат, быстрый)
    print("\n💾 Saving to pickle...")
    pkl_path = ASSETS_DIR / "global_stats.pkl"
    with open(pkl_path, 'wb') as f:
        pickle.dump(global_stats, f)
    print(f"   ✅ Saved: {pkl_path}")
    print(f"   Size: {pkl_path.stat().st_size / (1024**2):.2f} MB")
    
    # Сохранение в JSON (для читаемости, fallback)
    print("\n💾 Saving to JSON...")
    
    # Конвертируем numpy типы в python типы для JSON
    # json_stats = {}
    # for key, value in global_stats.items():
    #     if isinstance(value, dict):
    #         json_stats[key] = {str(k): float(v) if not isinstance(v, str) else v 
    #                           for k, v in value.items()}
    #     elif isinstance(value, (list, tuple)):
    #         json_stats[key] = [float(x) for x in value]
    #     else:
    #         json_stats[key] = float(value) if not isinstance(value, str) else value
    def sanitize_for_json(obj):
        """Рекурсивно конвертирует типы NumPy в Python-типы."""
        if isinstance(obj, dict):
            return {str(k): sanitize_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple, np.ndarray)):
            return [sanitize_for_json(i) for i in obj]
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()  # Конвертирует numpy-скаляр в стандартный python type
        elif isinstance(obj, (float, int, str)) or obj is None:
            return obj
        else:
            return str(obj) # На крайний случай

    json_stats = sanitize_for_json(global_stats)
    
    json_path = ASSETS_DIR / "global_stats.json"
    # with open(json_path, 'w') as f:
    #     json.dump(json_stats, f, indent=2)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_stats, f, indent=2, ensure_ascii=False)

    print(f"   ✅ Saved: {json_path}")
    print(f"   Size: {json_path.stat().st_size / (1024**2):.2f} MB")
    
    print("\n" + "="*80)
    print("✅ STATISTICS SAVED SUCCESSFULLY")
    print("="*80)
    print("\n💡 Now you can:")
    print("   1. Copy these files to services/assets/ for Docker")
    print("   2. Start the API with: uvicorn services.app.ad_app:app")

if __name__ == "__main__":
    run_save_global_stats()

