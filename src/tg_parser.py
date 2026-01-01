# src/tg_parser.py

import os
import time
import logging
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from telethon.sync import TelegramClient
from telethon.errors import FloodWaitError
from telethon.tl.functions.channels import GetFullChannelRequest

from config import DATA_DIR

logging.basicConfig(format='%(asctime)s - %(levelname)s - %(message)s', level=logging.INFO)
load_dotenv()

def get_channel_subscribers(dfs_list, output_path=DATA_DIR / 'channel_subscribers.csv'):
    """
    dfs_list: список из [train_df, test_df]
    output_path: путь к кеш-файлу
    """
    api_id = os.getenv("API_TG_APP_ID")
    api_hash = os.getenv("API_TG_APP_HASH")
    
    if not api_id or not api_hash:
        raise ValueError("API_TG_APP_ID или API_TG_APP_HASH не найдены в .env")

    # 1. Собираем все уникальные каналы из всех датасетов
    all_unique_channels = pd.concat([df['CHANNEL_NAME'] for df in dfs_list]).unique()
    logging.info(f"Найдено уникальных каналов в данных: {len(all_unique_channels)}")

    # 2. Загружаем существующий прогресс, чтобы не парсить дважды
    if Path(output_path).exists():
        existing_stats = pd.read_csv(output_path)
        # Оставляем только те, где subscribers не NaN
        existing_stats = existing_stats.dropna(subset=['subscribers'])
        channel_stats = dict(zip(existing_stats['CHANNEL_NAME'], existing_stats['subscribers']))
        logging.info(f"Загружено из кеша: {len(channel_stats)} каналов")
    else:
        channel_stats = {}

    # Определяем, какие каналы еще нужно спарсить
    channels_to_parse = [c for c in all_unique_channels if c not in channel_stats]
    
    if not channels_to_parse:
        logging.info("Все каналы уже есть в базе.")
        return pd.DataFrame(list(channel_stats.items()), columns=['CHANNEL_NAME', 'subscribers'])

    logging.info(f"Нужно спарсить: {len(channels_to_parse)} каналов")

    # 3. Работа с Telegram API
    # session_name создаст файл .session в корне — не удаляй его, чтобы не логиниться каждый раз
    with TelegramClient('hackathon_session', api_id, api_hash) as client:
        for i, channel in enumerate(channels_to_parse):
            try:
                # Очистка юзернейма (на случай если в данных есть https://t.me/...)
                clean_name = channel.replace('https://t.me/', '').replace('@', '').strip()
                
                full_channel = client(GetFullChannelRequest(clean_name))
                subs = full_channel.full_chat.participants_count
                channel_stats[channel] = subs
                
                logging.info(f"[{i+1}/{len(channels_to_parse)}] {channel}: {subs} subs")
                
                # Сохраняем промежуточный результат каждые 10 каналов (на случай вылета)
                if i % 10 == 0:
                    pd.DataFrame(list(channel_stats.items()), 
                                columns=['CHANNEL_NAME', 'subscribers']).to_csv(output_path, index=False)
                
                time.sleep(2) # Увеличил задержку для безопасности

            except FloodWaitError as e:
                logging.warning(f"Заснули на {e.seconds} секунд (FloodWait)")
                time.sleep(e.seconds)
            except Exception as e:
                logging.error(f"Не удалось спарсить {channel}: {e}")
                channel_stats[channel] = None # Чтобы не пытаться снова в этом запуске

    # Финальное сохранение
    stats_df = pd.DataFrame(list(channel_stats.items()), columns=['CHANNEL_NAME', 'subscribers'])
    stats_df.to_csv(output_path, index=False)
    return stats_df